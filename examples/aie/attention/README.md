<!-- Copyright Allo authors. All Rights Reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention

[Allo attention implementation](attention.py)

In this example, [Allo's fused kernel](../../../allo/library/aie/modules/flash_attn.py) distributes 32-row query tiles across columns. Different columns process different query and output tiles, while all columns share the same key and value tiles.
Each column's four compute tiles pipeline score computation, online softmax, multiplication by $V$ and rescaled accumulation, streaming $32 \times 32$ tiles on-chip.

<p align="center">
  <img src="figures/flash_attn.png" width="70%" alt="Fused attention dataflow across four AIE columns">
</p>

## Experimental Setup

The sweeps compute $O = softmax(QK^T / \sqrt{d})V$ for one unmasked attention head. The BF16 inputs $Q$, $K$ and $V$ have shape $N \times d$, where $d = 64$ and $N \in \{128, 256, 512, 1024, 2048\}$.

Both experiments use the same inputs (seed 42), 200 warmup iterations and 1,000 timed iterations.

- **Kernel profiling** measures the [fused kernel](sweep.py) and each of the [four unfused kernels](sweep_unfused.py) independently. Each timing covers one kernel launch through completion.
- **[End-to-end latency](sweep_e2e.py)** measures a complete fused or unfused call from input packing through the final output synchronization. The [C++ host](test.cpp) reuses one XRT context and buffers per implementation (using one context for 4 kernels in the unfused version). Timing excludes XRT context setup and file I/O.

## Running the Sweeps

After [setting up the AIE backend](https://cornell-zhang.github.io/allo/backends/aie/env.html), run the command for your device and sweep from the repository root.

| Device | Sweep | Command | Default output |
| --- | --- | --- | --- |
| XDNA1 | Fused kernel | `NPU2=0 python3 examples/aie/attention/sweep.py` | `attention_xdna1.csv` |
| XDNA2 | Fused kernel | `NPU2=1 python3 examples/aie/attention/sweep.py` | `attention_xdna2.csv` |
| XDNA1 | Unfused kernels | `NPU2=0 python3 examples/aie/attention/sweep_unfused.py` | `unfused_xdna1.csv` |
| XDNA2 | Unfused kernels | `NPU2=1 python3 examples/aie/attention/sweep_unfused.py` | `unfused_xdna2.csv` |
| XDNA1 | End-to-end | `NPU2=0 python3 examples/aie/attention/sweep_e2e.py` | `e2e_xdna1.csv`, `e2e_xdna1_raw.csv` |
| XDNA2 | End-to-end | `NPU2=1 python3 examples/aie/attention/sweep_e2e.py` | `e2e_xdna2.csv`, `e2e_xdna2_raw.csv` |

To check both implementations against the PyTorch reference at $N = 1024$, append `--verify` to the end-to-end command. This runs only the correctness check and writes no CSVs.

The sweeps write CSVs to the working directory and refuse to overwrite existing files. All times are in microseconds.
- The **fused sweep** reports the mean (`avg_us`) and minimum (`min_us`) kernel latency for each sequence length.
- The **unfused sweep** reports the mean and minimum for each of the four kernels. Compare the sum of their means (`unfused_avg_us`) with the fused `avg_us` at the same sequence length.
- The **end-to-end sweep** reports the mean (`total_us`), median (`median_us`) and 95th percentile (`p95_us`) for each implementation and sequence length. End-to-end CSVs break down latency into kernel launches and waits (`kernel_us`), intermediate host copies (`copy_us`), buffer synchronization (`sync_us`) and remaining host work, including input packing (`other_us`).

## Baseline

The [unfused baseline](baseline.py) uses four kernels to compute $QK^T$, scale by $1/8$, apply row-wise softmax and multiply by $V$. In the end-to-end sweep, the host launches the four kernels sequentially from one XCLBIN and copies each intermediate matrix into the next kernel's input buffer.

**The unfused baseline does not support $N = 2048$** because a softmax row exceeds the DMA transfer limit. Both `sweep_unfused.py` and `sweep_e2e.py` skip the unfused build at this length, record `status=failed` with blank timings for that row and exit with status 1 after writing the CSVs. The end-to-end sweep still runs the fused kernel at this length.

## Results

Note: The four stages of the fused attention pipeline are unbalanced. **Online softmax is the bottleneck.** Further optimizing the external kernels, starting with `online_softmax` on [XDNA1](../../../allo/library/aie/kernels/softmax_bf16.cc#L638) and [XDNA2](../../../allo/library/aie/kernels/softmax_bf16_aie2p.cc#L96), could reduce stalls and improve kernel performance.

### XDNA1

<p align="center">
  <img src="figures/attention_xdna1.png" width="100%" alt="Mean kernel and end-to-end latency for fused and unfused BF16 attention by sequence length on XDNA1">
</p>

At $N = 1024$, the fused kernel takes ~6.916 ms in isolation, while the four unfused kernels sum to ~1.375 ms. End to end, **fused attention is 1.41× faster**. The red crosses mark the [unsupported unfused case](#baseline) at $N = 2048$.

<details>
<summary>Why is the unfused launch and wait time so much higher in the right panel?</summary>

In the left panel, each unfused bar sums the four kernels' mean latencies. The [kernel sweep](sweep_unfused.py) warms up each kernel with 200 consecutive launches, then times 1,000 more launches of that same kernel. In the right panel, the [host](test.cpp) runs all four unfused kernels in sequence on every call, including the 200 warmup calls.

The four kernels share one XRT context and use [distinct device images](sweep_e2e.py) on the same AIE partition. Switching between these images on every call likely adds hardware reconfiguration overhead.

</details>

### XDNA2

<p align="center">
  <img src="figures/attention_xdna2.png" width="100%" alt="Mean kernel and end-to-end latency for fused and unfused BF16 attention by sequence length on XDNA2">
</p>

At $N = 1024$, the fused kernel takes ~2.706 ms in isolation, while the four unfused kernels sum to ~0.957 ms. End to end, **fused attention is 3.70× faster**. The red crosses mark the [unsupported unfused case](#baseline) at $N = 2048$.

