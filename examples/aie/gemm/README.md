<!-- Copyright Allo authors. All Rights Reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GEMM

[Allo GEMM implementation](gemm.py)

## Experimental Setup

The [whole-array sweep](sweep.py) and [partial-array sweep](sweep_partial.py) compute $C = AB$ for $A$ of shape $M \times K$ and $B$ of shape $K \times N$. Each of $M$, $N$ and $K$ independently takes values in $\{256, 512, 1024, 2048\}$. This gives 64 shapes per data type and 192 cases per array configuration.

| Input and output type | m | n | k |
| --- | ---: | ---: | ---: |
| i16 | 64 | 64 | 64 |
| i8 | 64 | 128 | 64 |
| bf16 | 64 | 64 | 64 |

Use 200 warmup iterations and 1000 timed iterations for both implementations. The average time $t$ in microseconds covers kernel launch through completion.
- Throughput in GOP/s is $2MNK / (1000t)$.
- Theoretical arithmetic intensity in operations per byte is $2MNK / [s(MK + KN + MN)]$, where $s$ is 1 byte for i8 and 2 bytes for i16 and bf16. This counts one read of each input and one write of the output. **It excludes repeated tile transfers and on-chip traffic.**

## Running the Sweeps

After [setting up the AIE backend](https://cornell-zhang.github.io/allo/backends/aie/env.html), run the command for your device and sweep from the repository root.

| Device | Sweep | Command | Default output |
| --- | --- | --- | --- |
| XDNA1 | [Whole array](#whole-array) | `NPU2=0 python3 examples/aie/gemm/sweep.py` | `gemm_xdna1.csv` |
| XDNA2 | [Whole array](#whole-array) | `NPU2=1 python3 examples/aie/gemm/sweep.py` | `gemm_xdna2.csv` |
| XDNA1 | [Partial array](#partial-array) | `NPU2=0 python3 examples/aie/gemm/sweep_partial.py` | `gemm_xdna1_partial.csv` |
| XDNA2 | [Partial array](#partial-array) | `NPU2=1 python3 examples/aie/gemm/sweep_partial.py` | `gemm_xdna2_partial.csv` |

Both scripts write to the working directory and refuse to overwrite an existing file. Use `--output PATH` to choose a new file. 

XDNA2 whole-array sweep sets `FACTOR=4`. All other runs use the backend default unless you set `FACTOR` in your environment.

Each CSV row records the device, data type, matrix and tile dimensions, compute grid, `arithmetic_intensity_ops_per_byte`, `avg_us`, `gops`, `baseline_supported` and `status`.
`rows` and `cols` describe the physical compute grid. In the partial sweep, `row_num` and `col_num` specify the requested logical grid. For example, Allo maps one physical column of four tiles to a logical $2 \times 2$ grid.

Both sweeps collect timings only. `status=ok` means the case exited successfully and reported a positive average time.
Failed cases retain their arithmetic intensity and leave both performance fields blank. The sweep continues and exits nonzero if any case fails.

## Baseline

Run the [MLIR-AIE v1.0 manual whole-array template](https://github.com/Xilinx/mlir-aie/tree/v1.0/programming_examples/basic/matrix_multiplication/whole_array) separately only for rows with `baseline_supported=True`. Use `cols` for the physical column count and match the shapes, types, tiles and timing settings.

## Whole Array

Allo makes the full array available for all 192 cases, with 4 × 4 compute tiles on XDNA1 and 4 × 8 on XDNA2. Small shapes may use fewer compute tiles.

### Measuring Peak Performance

For each data type, compute the theoretical **array peak** by multiplying the AIE clock frequency by the number of available compute tiles and the maximum number of operations each compute tile can perform per cycle. 
To estimate the **kernel peak**, multiply the array peak by the ratio of ideal to measured cycles for one GEMM kernel.

#### AIE Clock

On Linux x86-64, query the AMD XDNA driver in the same power mode as the benchmark. 

For example:

```bash
python3 - <<'PY'
import ctypes
import fcntl
import struct

DRM_IOCTL_AMDXDNA_GET_INFO = 0xC0106447
DRM_AMDXDNA_QUERY_CLOCK_METADATA = 3
clock = struct.Struct("16sI4x")  # name, frequency in MHz, padding
buf = ctypes.create_string_buffer(2 * clock.size)
args = struct.pack("IIQ", DRM_AMDXDNA_QUERY_CLOCK_METADATA, len(buf), ctypes.addressof(buf))
with open("/dev/accel/accel0", "rb") as npu:
    fcntl.ioctl(npu, DRM_IOCTL_AMDXDNA_GET_INFO, args)
for name, mhz in clock.iter_unpack(buf):
    print(name.rstrip(b"\0").decode(), mhz, "MHz")
PY
```

#### Array Peak

Let $q$ be the number of multiply-accumulates (MACs) one compute tile can issue per cycle. For one native `aie::mmul<r, s, t>` per cycle, $q = rst$. Each MAC counts as two operations. The NPU has $\mathrm{rows} \times \mathrm{cols}$ available compute tiles.

$$
P_{\mathrm{array}} = \frac{2q \times \mathrm{rows} \times \mathrm{cols} \times f_{\mathrm{MHz}}}{10^6} \quad \text{TOP/s}.
$$

#### Kernel Peak

A kernel tile of shape $(m,n,k)$ requires $mnk$ MACs. 

To measure $C_{\mathrm{measured}}$, trace the external kernel on one compute tile using the sweep's tile dimensions. Take the shortest complete interval between `event0()` and `event1()` for a matrix multiply.

$$
C_{\mathrm{ideal}} = \frac{mnk}{q}, \qquad
P_{\mathrm{kernel}} = P_{\mathrm{array}} \times \frac{C_{\mathrm{ideal}}}{C_{\mathrm{measured}}}.
$$

### XDNA1

The driver reported  an AIE H clock of 1028 MHz. 
For INT16, $q = 4 \times 4 \times 4 = 64$ MACs per cycle, giving an array peak of $2 \times 64 \times 16 \times 1028 / 10^6 = 2.105344$ TOP/s. A $64 \times 64 \times 64$ tile ideally takes $64^3 / 64 = 4096$ cycles. The fastest call took 5,337 cycles, so the kernel peak is $2.105344 \times 4096 / 5337 \approx 1.62$ TOP/s. 
Peaks for other data types can be computed in the same way.

| Type | Intrinsic $r \times s \times t$ | Ideal cycles | Measured cycles | Array peak (TOP/s) | Kernel peak (TOP/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| INT16 | 4 × 4 × 4 | 4,096 | 5,337 | 2.11 | 1.62 |
| INT8 | 4 × 8 × 8 | 2,048 | 2,861 | 8.42 | 6.03 |
| BF16 | 4 × 8 × 4 | 2,048 | 2,777 | 4.21 | 3.11 |

![Whole-array GEMM throughput by arithmetic intensity for INT16, INT8 and BF16 on XDNA1](figures/whole_array_xdna1.png)

The dashed line shows the theoretical peak of the available compute grid ($4 \times 4 = 16$ compute tiles).
The dotted line shows the theoretical peak based on the kernel used for computation.

### XDNA2

The driver reported  1,800 MHz.
For INT16, $q = 4 \times 4 \times 8 = 128$ MACs per cycle, giving an array peak of $2 \times 128 \times 32 \times 1800 / 10^6 = 14.7456$ TOP/s. A $64 \times 64 \times 64$ tile ideally takes $64^3 / 128 = 2048$ cycles. The fastest call took 6,809 cycles, so the kernel peak is $14.7456 \times 2048 / 6809 \approx 4.44$ TOP/s.
Peaks for other data types can be computed in the same way.

| Type | Intrinsic $r \times s \times t$ | Ideal cycles | Measured cycles | Array peak (TOP/s) | Kernel peak (TOP/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| INT16 | 4 × 4 × 8 | 2,048 | 6,809 | 14.75 | 4.44 |
| INT8 | 8 × 8 × 8 | 1,024 | 3,649 | 58.98 | 16.55 |
| BF16 via BFP16 | 8 × 8 × 8 | 512 | 4,357 | 58.98 | 6.93 |

![Whole-array GEMM throughput by arithmetic intensity for INT16, INT8 and BF16 on XDNA2](figures/whole_array_xdna2.png)

The dashed line shows the theoretical peak of the available compute grid ($4 \times 8 = 32$ compute tiles).
The dotted line shows the peak estimated from the fastest measured kernel call.

In the BF16 panel, the dashed line shows the BFP16 array peak of 58.98 TOP/s. The measured kernel includes the time to transpose B and convert both inputs to BFP16. Its peak is 6.93 TOP/s, or 11.75% of the array peak.

## Partial Array

The [partial-array sweep](sweep_partial.py) runs the same 192 GEMM cases for different compute tile count and I/O configuration. The two Allo configurations differ in which memory and shim tiles they can use.

- **Allo** (`partitioned`) uses only the compute, memory and shim tiles in the selected columns.
- **Allo (Full I/O)** (`compute_only`) uses the same number of compute tiles and can access all memory and shim tiles on the NPU. Full I/O can improve performance when the available memory and shim tiles on partition cannot supply data fast enough to keep the compute tiles busy.
- **MLIR-AIE Template** uses the same column partition as **Allo**.

### XDNA1

On XDNA1, one column provides 4 compute tiles and two columns provide 8. 
Allo uses a logical $2 \times 2$ grid for 4 tiles and a logical $4 \times 2$ grid for 8 tiles.
With full I/O, Allo can use the memory and shim tiles in all four columns for either compute grid.

The table shows measured throughput in TOP/s for $M = N = K = 2048$, the rightmost point on each curve.

| Type | Compute tiles | MLIR-AIE Template | Allo | Allo (Full I/O) |
| --- | ---: | ---: | ---: | ---: |
| INT16 | 4 | 0.25 | 0.39 | 0.39 |
| INT16 | 8 | 0.77 | 0.77 | 0.77 |
| INT8 | 4 | 0.93 | 1.01 | 1.38 |
| INT8 | 8 | 2.55 | 2.56 | 2.62 |
| BF16 | 4 | 0.25 | 0.46 | 0.70 |
| BF16 | 8 | 0.86 | 0.88 | 1.18 |

For this shape, full I/O increases Allo's BF16 throughput by 52% on 4 compute tiles and 34% on 8. The corresponding gains for INT8 are 36% and 2%.

<p align="center">
  <img src="figures/partial_array_xdna1_i16.png" width="70%" alt="INT16 GEMM throughput by arithmetic intensity for 4 and 8 compute tiles on XDNA1">
</p>

<p align="center">
  <img src="figures/partial_array_xdna1_i8.png" width="70%" alt="INT8 GEMM throughput by arithmetic intensity for 4 and 8 compute tiles on XDNA1">
</p>

<p align="center">
  <img src="figures/partial_array_xdna1_bf16.png" width="70%" alt="BF16 GEMM throughput by arithmetic intensity for 4 and 8 compute tiles on XDNA1">
</p>


<details>
<summary>Why does Allo outperform the template on 4 compute tiles for INT16 and BF16?</summary>

The template's $4 \times 1$ grid uses one channel for four distinct partitions of one input matrix. The channel transfers these partitions in sequence, so a delay in one transfer can stall other compute tiles.

In Allo's logical $2 \times 2$ grid, each DMA channel delivers only two distinct partitions, each shared by two compute tiles. Data transfer remains a bottleneck, but fewer serialized transfers mean fewer pipeline bubbles.

</details>

### XDNA2

On XDNA2, one, two and four columns provide 4, 8 and 16 compute tiles, respectively.
Allo uses logical grids of $2 \times 2$, $4 \times 2$ and $4 \times 4$ for these configurations.
With full I/O, Allo can use the memory and shim tiles in all eight columns for each compute grid.

The plots omit the full I/O curves for 4 tiles because the sweep lacks successful measurements at some arithmetic intensities (due to [timeouts with 4 compute tiles and full I/O](#known-bug-to-fix)).

<p align="center">
  <img src="figures/partial_array_xdna2_i16.png" width="100%" alt="INT16 GEMM throughput by arithmetic intensity for 4, 8 and 16 compute tiles on XDNA2">
</p>

<p align="center">
  <img src="figures/partial_array_xdna2_i8.png" width="100%" alt="INT8 GEMM throughput by arithmetic intensity for 4, 8 and 16 compute tiles on XDNA2">
</p>

<p align="center">
  <img src="figures/partial_array_xdna2_bf16.png" width="100%" alt="BF16 GEMM throughput by arithmetic intensity for 4, 8 and 16 compute tiles on XDNA2">
</p>

#### Known bug to fix
1. **GEMM timeouts with four compute tiles and full I/O**: In the XDNA2 partial-array sweep, mapping GEMM on 4 compute tiles as a 2 × 2 grid (`row_num=2`, `col_num=2`) on the full `npu2` device may hang on some configurations.
