# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
from ml_dtypes import bfloat16 as np_bfloat16

import allo.dataflow as df
from allo.backend.aie import is_available
from allo.backend.aie.external_kernel import ExternalModule
from allo.ir.types import bfloat16

KERNEL_DIR = Path(__file__).resolve().parents[3] / "allo/library/aie/kernels"
pytestmark = pytest.mark.skipif(not is_available(), reason="MLIR_AIE_INSTALL_DIR unset")


@pytest.mark.skipif(
    df.get_default_aie_device() != "npu2", reason="Vector exp2 requires XDNA2"
)
def test_exp(tmp_path):
    exp_ = ExternalModule(
        top="exp_bf16",
        impl_path=str(KERNEL_DIR / "softmax_bf16_aie2p.cc"),
        input_idx=[0],
        output_idx=[1],
    )

    Ty = bfloat16
    LEN = 1024

    @df.region()
    def top(A: Ty[LEN], B: Ty[LEN]):
        @df.kernel(mapping=[1], args=[A, B])
        def core(local_A: Ty[LEN], local_B: Ty[LEN]):
            exp_(local_A, local_B)

    A = np.linspace(-3, 3, LEN).astype(np_bfloat16)
    ref = np.exp(A.astype(np.float32)).astype(np_bfloat16)

    mod = df.build(top, target="aie", project=str(tmp_path / "exp.prj"))
    B = np.full_like(A, np.nan)
    mod(A, B)
    np.testing.assert_allclose(B.astype(np.float32), ref.astype(np.float32), rtol=8e-2)


def test_softmax(tmp_path):
    kernel = (
        "softmax_bf16_aie2p.cc"
        if df.get_default_aie_device() == "npu2"
        else "softmax_bf16.cc"
    )
    softmax_ = ExternalModule(
        top="vector_softmax_bf16",
        impl_path=str(KERNEL_DIR / kernel),
        input_idx=[0],
        output_idx=[1],
    )

    Ty = bfloat16
    LEN = 1024

    @df.region()
    def top(A: Ty[LEN], B: Ty[LEN]):
        @df.kernel(mapping=[1], args=[A, B])
        def core(local_A: Ty[LEN], local_B: Ty[LEN]):
            softmax_(local_A, local_B)

    mod = df.build(top, target="aie", project=str(tmp_path / "softmax.prj"))
    for A in (
        np.linspace(-2, 2, LEN).astype(np_bfloat16),
        np.repeat(np.array([128, -128], dtype=np_bfloat16), LEN // 2),
        np.full(LEN, -65536, dtype=np_bfloat16),
        np.full(LEN, 66048, dtype=np_bfloat16),
    ):
        A_f32 = A.astype(np.float32)
        shifted = np.exp(A_f32 - A_f32.max())
        ref = (shifted / shifted.sum()).astype(np_bfloat16)
        B = np.full_like(A, np.nan)
        mod(A, B)
        np.testing.assert_allclose(
            B.astype(np.float32), ref.astype(np.float32), rtol=8e-2, atol=1e-4
        )


@pytest.mark.skipif(
    not df.get_default_aie_device().startswith("npu1"), reason="Requires XDNA1"
)
def test_online_softmax(tmp_path):
    kernel = str(KERNEL_DIR / "softmax_bf16.cc")
    init_softmax = ExternalModule("init_softmax", kernel, [], [0, 1])
    online_softmax = ExternalModule("online_softmax", kernel, [0, 1, 2], [3, 4, 5, 6])
    Ty = bfloat16

    @df.region()
    def top(A: Ty[32, 32], B: Ty[32, 32], Weights: Ty[64, 32], Stats: Ty[6, 32]):
        @df.kernel(mapping=[1], args=[A, B, Weights, Stats])
        def core(a: Ty[32, 32], b: Ty[32, 32], weights: Ty[64, 32], stats: Ty[6, 32]):
            maximum: Ty[32]
            total: Ty[32]
            init_softmax(maximum, total)
            online_softmax(
                a, maximum, total, weights[:32, :], stats[0, :], maximum, total
            )
            stats[1, :] = maximum
            stats[2, :] = total
            online_softmax(
                b, maximum, total, weights[32:, :], stats[3, :], maximum, total
            )
            stats[4, :] = maximum
            stats[5, :] = total

    scores = np.random.default_rng(0).integers(-24, 25, (2, 32, 32)).astype(np_bfloat16)
    scores[:, 0, :] = -8  # Uniform across both chunks.
    scores[:, 1, 0] = 32  # Tied maxima.
    scores[1, 2, -1] = 32  # Late maximum with nonzero correction.
    scores[1, 3, -1] = 2048  # Shift exceeds the signed Q8.8 lookup range.
    scores[0, 4, 0] = 32  # Keep the first maximum.
    weights = np.full_like(scores, np.nan)
    stats = np.full((6, 32), np.nan, dtype=np_bfloat16)
    mod = df.build(top, target="aie", project=str(tmp_path / "online_softmax.prj"))
    mod(scores[0], scores[1], weights.reshape(64, 32), stats)

    maximum = np.full(32, -np.inf, dtype=np.float32)
    total = np.zeros(32, dtype=np.float32)
    for i, logits in enumerate(scores.astype(np.float32) / 8):
        new_max = np.maximum(maximum, logits.max(axis=1))
        scale = np.exp(maximum - new_max)
        weight = np.exp(logits - new_max[:, None])
        total = total * scale + weight.sum(axis=1)
        maximum = new_max
        got_scale, got_max, got_sum = stats[3 * i : 3 * i + 3].astype(np.float32)
        np.testing.assert_array_equal(got_max, maximum)
        np.testing.assert_allclose(got_scale, scale, rtol=2e-2)
        np.testing.assert_allclose(got_sum, total, rtol=2e-2)
        np.testing.assert_allclose(weights[i].astype(np.float32), weight, rtol=2e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
