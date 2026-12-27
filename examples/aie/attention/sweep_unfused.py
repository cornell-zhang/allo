# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile the four unfused attention kernels independently with Allo."""

import argparse
import csv
import os
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

from baseline import build_baseline
from sweep import ATTENTION_ENV, DEVICE, SIZES, inputs, run_case

STAGES = ("score", "scaling", "softmax", "pv")
FIELDS = [f"{name}_{stat}_us" for name in STAGES for stat in ("avg", "min")]


def profile(n):
    modules = build_baseline(n, profile=True)
    if not modules:
        return
    score, scaling, softmax, pv = modules
    q, k, v = inputs(n)
    scores = np.empty((n, n), dtype=q.dtype)
    weights = np.empty_like(scores)
    score(q, k.T, scores)
    scaling(scores, scores)
    softmax(scores, weights)
    pv(weights, v, np.empty_like(q))


def parse_profile(log):
    values = re.findall(r"(Avg|Min) NPU execution time: (\S+)us", log or "")
    if [label for label, _ in values] != ["Avg", "Min"] * len(STAGES):
        return None
    try:
        times = [float(t) for _, t in values]
    except ValueError:
        return None
    if not np.isfinite(times).all() or any(
        not 0 < low <= avg for avg, low in zip(times[::2], times[1::2])
    ):
        return None
    stats = dict(zip(FIELDS, times))
    stats["unfused_avg_us"] = sum(times[::2])
    return stats


def sweep():
    failed = False
    fields = ["device", "seq_len", *FIELDS, "unfused_avg_us", "status"]
    with open(f"unfused_{DEVICE}.csv", "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for n in SIZES:
            with TemporaryDirectory() as workdir:
                stats = parse_profile(run_case(n, workdir))
            status = "ok" if stats else "failed"
            failed |= stats is None
            writer.writerow(
                dict(device=DEVICE, seq_len=n, status=status, **(stats or {}))
            )
            f.flush()
            print(DEVICE, n, stats or "failed", flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(ATTENTION_ENV)
    if args.case:
        profile(args.case)
    else:
        sys.exit(sweep())
