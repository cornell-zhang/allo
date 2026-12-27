<!-- Copyright Allo authors. All Rights Reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention

[Allo attention implementation](attention.py)

## Experimental Setup

The sweeps compute $O = \operatorname{softmax}(QK^T / \sqrt{dim})V$ for one unmasked attention head. The BF16 inputs $Q$, $K$ and $V$ have shape $N \times dim$, where $dim = 64$ and $N \in \{128, 256, 512, 1024, 2048\}$.

Both experiments use the same inputs (seed 42), 200 warmup iterations and 1,000 timed iterations.

