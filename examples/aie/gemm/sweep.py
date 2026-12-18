# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import os
import re
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import gemm
from allo.backend.aie import is_available
from allo.ir.types import bfloat16, int8, int16

SIZES = (256, 512, 1024, 2048)
M_TILE = K_TILE = 64
# Allo type, tile width n, bytes per element
TYPES = {"i16": (int16, 64, 2), "i8": (int8, 128, 1), "bf16": (bfloat16, 64, 2)}
DEVICE, COLS = ("xdna2", 8) if os.getenv("NPU2") == "1" else ("xdna1", 4)


def measure(dtype, M, N, K):
    # Isolate top.prj and capture the AIE host's timing output.
    script = Path(__file__).resolve()
    cmd = [sys.executable, script, "--case", dtype, str(M), str(N), str(K)]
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
    failed = False
    with open(output, "x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "device dtype M N K m n k rows cols arithmetic_intensity_ops_per_byte "
            "avg_us gops baseline_supported status".split()
        )
        for dtype, M, N, K in product(TYPES, SIZES, SIZES, SIZES):
            _, n, size = TYPES[dtype]
            ops = 2 * M * N * K
            intensity = ops / (size * (M * K + K * N + M * N))
            supported = N % (n * COLS) == 0
            avg = measure(dtype, M, N, K)
            if avg is None:
                failed = True
                status, gops = "failed", None
            else:
                status, gops = "ok", ops / (1000 * avg)
            row = (DEVICE, dtype, M, N, K, M_TILE, n, K_TILE, 4, COLS, intensity)
            writer.writerow((*row, avg, gops, supported, status))
            f.flush()
            print(dtype, M, N, K, status, flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the whole-array GEMM sweep.")
    parser.add_argument("--output", default=f"gemm_{DEVICE}.csv")
    parser.add_argument("--case", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not is_available():
        parser.error("Set MLIR_AIE_INSTALL_DIR before running the sweep.")
    if DEVICE == "xdna2":
        os.environ["FACTOR"] = "4"
    if args.case:
        dtype, *dims = args.case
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
            col_num=COLS,
            verify=False,
        )
    else:
        sys.exit(sweep(args.output))
