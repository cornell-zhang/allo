<!-- Copyright Allo authors. All Rights Reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GEMM

[Allo GEMM implementation](gemm.py)

## Experimental Setup

The [whole-array sweep](sweep.py) computes $C = AB$ for $A$ of shape $M \times K$ and $B$ of shape $K \times N$. Each of $M$, $N$ and $K$ independently takes values in $\{256, 512, 1024, 2048\}$. This gives 64 shapes per data type and 192 cases per device.

| Input and output type | m | n | k |
| --- | ---: | ---: | ---: |
| i16 | 64 | 64 | 64 |
| i8 | 64 | 128 | 64 |
| bf16 | 64 | 64 | 64 |

Use 200 warmup iterations and 1000 timed iterations for both implementations. The average time $t$ in microseconds covers kernel launch through completion.
- Throughput in GOP/s is $2MNK / (1000t)$.
- Theoretical arithmetic intensity in operations per byte is $2MNK / [s(MK + KN + MN)]$, where $s$ is 1 byte for i8 and 2 bytes for i16 and bf16. This counts one read of each input and one write of the output. **It excludes repeated tile transfers and on-chip traffic.**

## Baseline

Run the [MLIR-AIE v1.0 manual whole-array template](https://github.com/Xilinx/mlir-aie/tree/v1.0/programming_examples/basic/matrix_multiplication/whole_array) separately with the same shapes, types, tiles and timing settings.

## Whole Array

Allo makes the full array available for all 192 cases. Small shapes may use fewer compute tiles. After [setting up the AIE backend](https://cornell-zhang.github.io/allo/backends/aie/env.html), run the command for your device from the repository root.

```bash
NPU2=0 python3 examples/aie/gemm/sweep.py  # XDNA1
NPU2=1 python3 examples/aie/gemm/sweep.py  # XDNA2
```

The sweep writes `gemm_xdna1.csv` or `gemm_xdna2.csv` in the working directory. Use `--output PATH` to choose a different file.

Each row records the device, data type, matrix and tile dimensions, available grid, `arithmetic_intensity_ops_per_byte`, `avg_us`, `gops`, `baseline_supported` and `status`. Use rows with `status=ok` and `baseline_supported=True` for baseline comparisons. Failed cases retain their arithmetic intensity and leave both performance fields blank. The sweep continues and exits nonzero if any case fails.

### XDNA1

<!-- Add figures/whole_array_xdna1.png and explain the results relative to the baseline. -->

### XDNA2

<!-- Add figures/whole_array_xdna2.png and explain the results relative to the baseline. -->

## Partial Array

<!-- Describe the subset of the array used on each device. -->

### XDNA1

<!-- Add figures/partial_array_xdna1.png and explain the results relative to the baseline. -->

### XDNA2

<!-- Add figures/partial_array_xdna2.png and explain the results relative to the baseline. -->
