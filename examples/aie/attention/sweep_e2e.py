# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure end-to-end attention latency with one persistent XRT context."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ml_dtypes import bfloat16

from attention import scaled_dot_product_attention
from baseline import build_baseline
from sweep import ATTENTION_ENV, DEVICE, SIZES, build_fused, inputs, run_case

PATHS = ("fused", "unfused")
TIMINGS = ["kernel_us", "copy_us", "sync_us", "other_us", "total_us"]


def package_shared(projects):
    """Package the four existing device images as kernels in one XCLBIN."""
    projects = [p.resolve() / "top.mlir.prj" for p in projects]
    kernels, images = [], []
    for i, project in enumerate(projects):
        spec = json.loads((project / "kernels.json").read_text(encoding="utf-8"))
        partition = json.loads(
            (project / "aie_partition.json").read_text(encoding="utf-8")
        )["aie_partition"]
        if i == 0:
            shared = partition
        elif partition["partition"] != shared["partition"]:
            raise ValueError("Shared kernels require the same AIE partition")
        (kernel,) = spec["ps-kernels"]["kernels"]
        (image,) = partition["PDIs"]
        # Match each kernel ID to its own PDI, as in aiecc --xclbin-input.
        kernel["name"] = f"ATTN{i}"
        kernel["instances"][0]["name"] = f"ATTN{i}INST"
        kernel_id = hex(0x901 + i)
        kernel["extended-data"]["dpu_kernel_id"] = kernel_id
        image["cdo_groups"][0]["dpu_kernel_ids"] = [kernel_id]
        image["file_name"] = str(project / image["file_name"])
        kernels.append(kernel)
        images.append(image)
    shared["PDIs"] = images
    Path("kernels.json").write_text(
        json.dumps({"ps-kernels": {"kernels": kernels}}), encoding="utf-8"
    )
    Path("partition.json").write_text(
        json.dumps({"aie_partition": shared}), encoding="utf-8"
    )
    subprocess.run(
        [
            "xclbinutil",
            "--quiet",
            "--add-replace-section",
            f"MEM_TOPOLOGY:JSON:{projects[0]}/mem_topology.json",
            "--add-kernel",
            "kernels.json",
            "--add-replace-section",
            "AIE_PARTITION:JSON:partition.json",
            "--output",
            "shared.xclbin",
        ],
        check=True,
    )


def run_host(n, modules, verify):
    projects = [Path(mod.project_dir) for mod in modules]
    # test.cpp follows the argument order of the generated BF16 hosts.
    gemm, unary = [[0], [2], [1]], [[0], [1]]
    expected = [[[0, 2], [3], [1]]] if len(modules) == 1 else [gemm, unary, unary, gemm]
    for mod, layout in zip(modules, expected, strict=True):
        buffers = [
            a.global_tensors for a in mod.module_runtime_args if a.global_tensors
        ]
        if buffers != layout:
            raise ValueError(f"Unexpected buffer order in {mod.project_dir}: {buffers}")

    if len(projects) == 4:
        package_shared(projects)

    # Reuse the first generated project's XRT build configuration.
    shutil.copyfile(Path(__file__).with_name("test.cpp"), projects[0] / "test.cpp")
    build = projects[0] / "build"
    subprocess.run(["cmake", "--build", build], check=True)
    q, k, v = inputs(n)
    q.tofile("Q.data")
    k.T.tofile("K.data")
    v.tofile("V.data")
    cmd = [build / "top"]
    if verify:
        cmd.append("--verify")
    subprocess.run([*cmd, str(n), *projects], check=True, timeout=120)
    if verify:
        tensors = [torch.from_numpy(x.astype(np.float32)).bfloat16() for x in (q, k, v)]
        ref = scaled_dot_product_attention(*tensors).float().numpy()
        out = np.fromfile("O.data", dtype=bfloat16).reshape(n, 64)
        np.testing.assert_allclose(
            out.astype(np.float32), ref, atol=0.05 if len(modules) == 1 else 0.1
        )


def summarize(trials):
    if len(trials) != 1000:
        return None
    times = np.array([[float(row[key]) for key in TIMINGS] for row in trials])
    if not np.isfinite(times).all() or np.any(times < 0) or np.any(times[:, 4] == 0):
        return None
    if not np.allclose(times[:, :4].sum(axis=1), times[:, 4], rtol=0, atol=0.003):
        return None
    return [*times.mean(axis=0), *np.percentile(times[:, 4], [50, 95])]


def measure(n, verify):
    for path in PATHS:
        modules = [build_fused(n)] if path == "fused" else build_baseline(n)
        if not modules:
            continue
        run_host(n, modules, verify)
        if not verify:
            Path("trials.csv").rename(f"{path}.csv")


def sweep():
    failed = False
    with open(f"e2e_{DEVICE}.csv", "x", encoding="utf-8", newline="") as summary, open(
        f"e2e_{DEVICE}_raw.csv", "x", encoding="utf-8", newline=""
    ) as raw:
        writer, rows = csv.writer(summary), csv.writer(raw)
        keys = ["device", "seq_len", "path"]
        writer.writerow([*keys, *TIMINGS, "median_us", "p95_us", "status"])
        rows.writerow([*keys, "trial", *TIMINGS])
        for n in SIZES:
            with TemporaryDirectory() as workdir:
                run_case(n, workdir)
                for path in PATHS:
                    file = Path(workdir) / f"{path}.csv"
                    trials = []
                    if file.exists():
                        with file.open(encoding="utf-8") as f:
                            trials = list(csv.DictReader(f))
                    stats = summarize(trials)
                    prefix = [DEVICE, n, path]
                    if stats is None:
                        failed = True
                        writer.writerow(
                            [*prefix, *([None] * (len(TIMINGS) + 2)), "failed"]
                        )
                    else:
                        writer.writerow([*prefix, *stats, "ok"])
                        rows.writerows(
                            [*prefix, row["trial"], *(row[k] for k in TIMINGS)]
                            for row in trials
                        )
                    print(*prefix, stats or "failed", flush=True)
                summary.flush()
                raw.flush()
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--verify", action="store_true", help="Check both paths at N=1024"
    )
    args = parser.parse_args()
    os.environ.update(ATTENTION_ENV)
    if args.case:
        measure(args.case, args.verify)
    elif args.verify:
        with TemporaryDirectory() as directory:
            if run_case(1024, directory, verify=True) is None:
                sys.exit(1)
        print(DEVICE, "e2e N=1024 PASSED")
    else:
        sys.exit(sweep())
