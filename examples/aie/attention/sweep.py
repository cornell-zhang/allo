# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile fused attention with Allo's generated host."""

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ml_dtypes import bfloat16

import allo.dataflow as df
from allo.library.aie.modules.flash_attn import FA

SIZES = (128, 256, 512, 1024, 2048)
DEVICE = "xdna2" if os.getenv("NPU2") == "1" else "xdna1"
ATTENTION_ENV = {
    "ALLO_EXTERNAL_KERNEL_DIR": str(
        Path(__file__).resolve().parents[3] / "allo/library/aie/kernels"
    ),
    "ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH": "1",
    "COALESCE_MORE": "1",
    "FORCE_UNROLL_INDEX": "0",
}


def build_fused(n, profile=False):
    device = df.get_default_aie_device()
    top, mapping = FA(n, 64, n, 32, 32, device_type=device)
    return df.build(
        top,
        project=f"fa_{n}.prj",
        target="aie",
        device_type=device,
        mapping_primitives=mapping,
        profile=profile,
        warmup=200,
        num_iters=1000,
    )


def inputs(n):
    rng = np.random.default_rng(42)
    return rng.standard_normal((3, n, 64)).astype(bfloat16)


def run_case(n, workdir, verify=False):
    # Run the invoking sweep in isolation so project files stay local to a case.
    cmd = [sys.executable, Path(sys.argv[0]).resolve(), "--case", str(n)]
    if verify:
        cmd.append("--verify")
    result = subprocess.run(
        cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        return None
    return result.stdout


def sweep():
    failed = False
    with open(f"attention_{DEVICE}.csv", "x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "seq_len", "avg_us", "min_us", "status"])
        for n in SIZES:
            with TemporaryDirectory() as workdir:
                log = run_case(n, workdir)
            times = dict(
                re.findall(r"(Avg|Min) NPU execution time: ([\d.e+\-]+)us", log or "")
            )
            ok = len(times) == 2 and all(float(t) > 0 for t in times.values())
            status = "ok" if ok else "failed"
            failed |= not ok
            writer.writerow([DEVICE, n, times.get("Avg"), times.get("Min"), status])
            f.flush()
            print(DEVICE, n, status, times, flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(ATTENTION_ENV)
    if args.case:
        N = args.case
        mod = build_fused(N, profile=True)
        q, k, v = inputs(N)
        mod(q, k.T, v, np.empty_like(q))
    else:
        sys.exit(sweep())
