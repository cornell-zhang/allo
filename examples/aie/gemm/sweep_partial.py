# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import re
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import gemm
from allo.backend.aie import is_available
from sweep import DEVICE, K_TILE, M_TILE, SIZES, TYPES

if DEVICE == "xdna2":
    NPU, FULL_DEVICE, WIDTHS = "npu2", "npu2", (1, 2, 4)
else:
    NPU, FULL_DEVICE, WIDTHS = "npu1", "npu1_4col", (1, 2)


def measure(dtype, M, N, K, device_type, row_num, col_num):
    # Isolate top.prj and capture the AIE host's timing output.
    script = Path(__file__).resolve()
    case = (dtype, M, N, K, device_type, row_num, col_num)
    cmd = [sys.executable, script, "--case", *map(str, case)]
    with TemporaryDirectory() as workdir:
        result = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, text=True)
    match = re.search(
        r"Avg NPU execution time: (\d+(?:\.\d+)?(?:e[+-]?\d+)?)us", result.stdout
    )
    if result.returncode == 0 and match:
        return float(match[1]) or None
    print(result.stdout, file=sys.stderr)
    return None


def sweep(output):
    configs = product(("partitioned", "compute_only"), WIDTHS)
    failed = False
    with open(output, "x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "device dtype M N K m n k rows cols arithmetic_intensity_ops_per_byte "
            "avg_us gops baseline_supported status mode device_type row_num col_num".split()
        )
        for (mode, cols), dtype, M, N, K in product(
            configs, TYPES, SIZES, SIZES, SIZES
        ):
            device_type = f"{NPU}_{cols}col" if mode == "partitioned" else FULL_DEVICE
            # Map one column's four compute tiles as a logical 2 x 2 grid.
            row_num, col_num = (2, 2) if cols == 1 else (4, cols)
            _, n, size = TYPES[dtype]
            ops = 2 * M * N * K
            intensity = ops / (size * (M * K + K * N + M * N))
            supported = mode == "partitioned" and N % (n * cols) == 0
            avg = measure(dtype, M, N, K, device_type, row_num, col_num)
            if avg is None:
                failed = True
                status, gops = "failed", None
            else:
                status, gops = "ok", ops / (1000 * avg)
            row = (DEVICE, dtype, M, N, K, M_TILE, n, K_TILE, 4, cols, intensity)
            extra = (mode, device_type, row_num, col_num)
            writer.writerow((*row, avg, gops, supported, status, *extra))
            f.flush()
            print(*extra, dtype, M, N, K, status, flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the partial-array GEMM sweep.")
    parser.add_argument("--output", default=f"gemm_{DEVICE}_partial.csv")
    parser.add_argument("--case", nargs=7, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not is_available():
        parser.error("Set MLIR_AIE_INSTALL_DIR before running the sweep.")
    if args.case:
        dtype, *dims, device_type, row_num, col_num = args.case
        M, N, K = map(int, dims)
        ty, n, _ = TYPES[dtype]
        gemm.test_pingpong_gemm(
            M,
            N,
            K,
            M // M_TILE,
            N // n,
            K // K_TILE,
            ty,
            ty,
            col_num=int(col_num),
            row_num=int(row_num),
            device_type=device_type,
            verify=False,
        )
    else:
        sys.exit(sweep(args.output))
