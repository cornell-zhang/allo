# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the four unfused BF16 kernels for the attention sweeps."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import allo
import allo.dataflow as df
from allo.backend.aie.external_kernel import ExternalModule
from allo.backend.aie.utils import device_config_map
from allo.ir.types import bfloat16
from allo.library.aie.modules.gemm import GEMM
from allo.memory import Layout


def _softmax(n, device_type, cores, directory):
    blocks = n // 4
    layout = [Layout.Shard(0), Layout.Replicate]
    kernel_dir = Path(os.environ["ALLO_EXTERNAL_KERNEL_DIR"])
    source = (
        "softmax_bf16_aie2p.cc" if device_type.startswith("npu2") else "softmax_bf16.cc"
    )
    # ExternalModule needs literal array dimensions in the C entry point.
    wrapper = Path(directory) / "row_softmax.cc"
    wrapper.write_text(
        f"""#include "{kernel_dir / source}"
extern "C" {{
void row_softmax(bfloat16 in[4][{n}], bfloat16 out[4][{n}]) {{
  for (int i = 0; i < 4; ++i)
    softmax_simple_bf16<{n}>(in[i], out[i]);
}}
}}
""",
        encoding="utf-8",
    )
    softmax = ExternalModule("row_softmax", str(wrapper), [0], [1])

    @df.region()
    def top(x: bfloat16[n, n], y: bfloat16[n, n]):
        @df.kernel(mapping=[blocks], args=[x, y])
        def core(a: bfloat16[n, n] @ layout, b: bfloat16[n, n] @ layout):
            softmax(a, b)  # pylint: disable=not-callable

    groups = []
    for i in range(cores):
        nodes = [f"core_{j}" for j in range(i, blocks, cores)]
        if len(nodes) > 1:
            groups.append(("bundle", nodes))
    return top, groups


def _scaling(n, row_groups, col_groups):
    tiles = n // 64
    layout = [Layout.Shard(0), Layout.Shard(1)]

    @df.region()
    def top(x: bfloat16[n, n], y: bfloat16[n, n]):
        @df.kernel(mapping=[tiles, tiles], args=[x, y])
        def core(a: bfloat16[n, n] @ layout, b: bfloat16[n, n] @ layout):
            b[:, :] = allo.mul(a, 0.125)

    groups = []
    for row in range(row_groups):
        for col in range(col_groups):
            nodes = [
                f"core_{i}_{j}"
                for i in range(row, tiles, row_groups)
                for j in range(col, tiles, col_groups)
            ]
            if len(nodes) > 1:
                groups.append(("bundle", nodes))
    return top, groups


def build_baseline(n, profile=False):
    """Return the four BF16 kernels, or no kernels if the softmax row cannot fit."""
    # A row must fit one DMA inner dimension (1023 words, two BF16s per word).
    if n > 2 * 1023:
        return []
    device_type = df.get_default_aie_device()
    rows, cols = device_config_map[device_type]["mesh"]
    cores = rows * cols
    tiles = n // 64

    def build(name, kernel):
        top, mapping = kernel
        return df.build(
            top,
            target="aie",
            device_type=device_type,
            project=f"{name}.prj",
            mapping_primitives=mapping,
            profile=profile,
            warmup=200,
            num_iters=1000,
        )

    # As in the whole-array GEMM sweep, split the score DMA four ways.
    # Eight-way splitting overloads the XDNA2 routing channels.
    with patch.dict(os.environ, FACTOR="4"):
        score = build(
            "attn_score",
            GEMM(n, n, 64, tiles, tiles, 1, bfloat16, bfloat16, cols, rows),
        )
    with TemporaryDirectory() as directory, patch.dict(os.environ, FACTOR=str(cols)):
        return [
            score,
            # Distribute the leading dimension across the available DMA ports.
            build("scaling", _scaling(n, cols, rows)),
            build("softmax", _softmax(n, device_type, cores, directory)),
            build(
                "gemm", GEMM(n, 64, n, tiles, 1, tiles, bfloat16, bfloat16, cores, 1)
            ),
        ]
