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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
