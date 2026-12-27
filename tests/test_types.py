# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import ml_dtypes
import numpy as np
import allo
from allo.ir.types import (
    Int,
    UInt,
    Float,
    Fixed,
    UFixed,
    bool,
    uint1,
    int32,
    float16,
    float32,
    float64,
    bfloat16,
    index,
)
import allo.ir.types as T


def test_int32_float32():
    def kernel(a: int32) -> float32:
        b: float32 = float(int(float(1)))
        c: float32 = float(int(float(a)))
        return b + c

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    assert mod(1) == kernel(1)


def test_int32_float32_casting():
    def kernel(a: int32) -> float32:
        b: int32 = int(float(1))
        c: float32 = float(a)
        return b + c

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    assert mod(1) == kernel(1)


def test_uint():
    def casting():
        buf1: UInt(17)[16, 16] = 0
        buf2: float32[16, 16]

        for i, j in allo.grid(16, 16):
            buf2[i, j] = float(buf1[i, j] + buf1[j, i])

    s = allo.customize(casting)
    mod = s.build(target="vhls")
    code = mod.hls_code
    assert "ap_uint<17>" in code and "ap_uint<18>" in code
    assert "ap_int<" not in code


def test_index_fixed_casting():
    def test_one_cast(fixed):
        def kernel(a: index) -> float32:
            sum_val: fixed = a  # casting
            ret_val: float32 = 0.0
            for step in range(10):
                sum_val += step  # casting
            ret_val = sum_val
            return ret_val

        s = allo.customize(kernel)
        mod = s.build()
        assert mod(1) == kernel(1)

    for i in range(1, 20):
        test_one_cast(Fixed(32, i))
        test_one_cast(UFixed(32, i))


def test_fixed_index_casting():

    def test_one_cast(fixed):
        def kernel(a: float32) -> int32:
            a_fix: fixed = a
            a_idx: index = a_fix
            b: index = 2
            ret: int32 = a_idx + b
            return ret

        s = allo.customize(kernel)
        mod = s.build()
        assert mod(2.0) == kernel(2.0)

    for i in range(1, 20):
        test_one_cast(Fixed(32, i))
        test_one_cast(UFixed(32, i))


def test_index_float_casting():
    def kernel(a: index) -> float32:
        sum_val: float32 = a  # casting
        for step in range(10):
            sum_val += step  # casting
        return sum_val

    s = allo.customize(kernel)
    mod = s.build()
    assert mod(1) == kernel(1)


def test_float_index_casting():
    def kernel(a: float32) -> int32:
        a_idx: index = a  # casting
        b: index = 2
        ret: int32 = a_idx + b
        return ret

    s = allo.customize(kernel)
    mod = s.build()
    assert mod(2.0) == kernel(2.0)


def test_large_bitwidth():
    def kernel(a: Int(65536)[1], b: Int(345)[1], c: Int(65536)[1]):
        c[0] = a[0] + b[0]

    s = allo.customize(kernel)
    print(s.module)
    # Note: Not supported by NumPy
    # mod = s.build()
    # a = np.array([0x3F3F3F3F], dtype=np.int64)
    # b = np.array([501], dtype=np.int64)
    # c = np.array([0], dtype=np.int64)
    # mod(a, b, c)
    # assert c[0] == a[0] + b[0]
    # print("Passed!")


def test_load_type():
    def kernel(A: allo.ir.types.float32[32, 32]) -> Int(32)[32, 32]:
        B: int32[32, 32] = 0
        v: T.Int(32) = 1
        for i, j in allo.grid(32, 32):
            B[i, j] = int(A[i, j]) + v
        return B

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    np_A = np.random.rand(32, 32).astype(np.float32)
    np_B = mod(np_A)
    np.testing.assert_allclose(np_B, np_A.astype(np.int32) + 1, rtol=1e-5, atol=1e-5)


def test_arbitrary_bitwidth_gemm():
    M, N, K = 4, 4, 4

    # This test is to make sure the whole flow works properly.
    def gemm(A: Int(5)[M, K], B: Int(5)[K, N], C: Int(14)[M, N]):
        # Use grid_for with name annotation
        for i, j, k in allo.grid(M, N, K, name="C"):
            C[i, j] += A[i, k] * B[k, j]

    # 1. Create customization
    s = allo.customize(gemm)
    print(s.module)

    # 3. Build and run
    mod = s.build()
    np_A = np.random.randint(-10, 10, size=(M, K)).astype(np.int32)
    np_B = np.random.randint(-10, 10, size=(K, N)).astype(np.int32)
    np_C = np.matmul(np_A, np_B)
    np_C_allo = np.zeros((M, N), dtype=np.int32)
    mod(np_A, np_B, np_C_allo)
    np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-5)


def test_arbitrary_bitwidth_gemm_alloc_output():
    M, N, K = 4, 4, 4
    T_IN, T_OUT = Int(4), Int(16)

    def gemm(A: T_IN[M, K], B: T_IN[K, N]) -> T_OUT[M, N]:
        C: T_OUT[M, N] = 0
        for i, j, k in allo.grid(M, N, K, name="C"):
            C[i, j] += A[i, k] * B[k, j]
        return C

    M, N, K = 2, 2, 2
    for T_IN, T_OUT in [
        (Int(3), Int(7)),
        (Int(4), Int(8)),
        (Int(5), Int(9)),
        (Int(7), Int(16)),
        (Int(8), Int(16)),
    ]:
        s = allo.customize(gemm)
        mod = s.build()
        np_A = np.random.randint(-4, 4, size=(M, K)).astype(np.int32)
        np_B = np.random.randint(-4, 4, size=(K, N)).astype(np.int32)
        np_C = np.matmul(np_A, np_B)
        np_C_allo = mod(np_A, np_B)
        np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-5)
        print(f"Passed {T_IN}, {T_OUT}!")

    # Note: UInt is still not supported
    M, N, K = 2, 2, 2
    for T_IN, T_OUT in [
        (UInt(3), UInt(7)),
        (UInt(4), UInt(8)),
        (UInt(5), UInt(9)),
        (UInt(7), UInt(16)),
        (UInt(8), UInt(16)),
    ]:
        s = allo.customize(gemm)
        mod = s.build()
        np_A = np.random.randint(0, 8, size=(M, K)).astype(np.int32)
        np_B = np.random.randint(0, 8, size=(K, N)).astype(np.int32)
        np_C = np.matmul(np_A, np_B)
        np_C_allo = mod(np_A, np_B)
        np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-5)
        print(f"Passed {T_IN}, {T_OUT}!")

    M, N, K = 4, 4, 4
    for T_IN, T_OUT in [
        (Int(4), Int(15)),
        (Int(5), Int(16)),
        (Int(6), Int(17)),
        (Int(9), Int(31)),
        (Int(8), Int(32)),
        (Int(7), Int(33)),
        (Int(15), Int(34)),
        (Int(16), Int(32)),
        (Int(17), Int(31)),
    ]:
        s = allo.customize(gemm)
        mod = s.build()
        np_A = np.random.randint(-8, 8, size=(M, K)).astype(np.int32)
        np_B = np.random.randint(-8, 8, size=(K, N)).astype(np.int32)
        np_C = np.matmul(np_A, np_B)
        np_C_allo = mod(np_A, np_B)
        np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-5)
        print(f"Passed {T_IN}, {T_OUT}!")


def test_load_type_scalar():
    def kernel(a: allo.ir.types.float32) -> Int(32):
        b: float32 = float(int(1))
        c: float32 = int(a)
        return int(b + c)

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    assert mod(1.0) == kernel(1.0)


def test_compare_int_float():
    Ty = Int(5)

    def kernel(A: Ty) -> Ty:
        B: Ty = 0
        if A > B or A + 1 < 0.0:
            B = A
        return B

    s = allo.customize(kernel)
    mod = s.build()
    assert mod(2) == kernel(2)
    assert mod(-3) == kernel(-3)

    Ty = UInt(4)
    s = allo.customize(kernel)
    mod = s.build()
    assert mod(2) == kernel(2)

    Ty = float32
    s = allo.customize(kernel)
    mod = s.build()
    assert abs(mod(-1.3) - kernel(-1.3)) < 1e-6
    print("Passed")


def test_fixed_compare():
    Ty = Fixed(8, 3)

    def kernel(A: Ty) -> int32:
        B: Ty = 0
        if A > B and A > 0:
            B = A
        return B

    s = allo.customize(kernel)
    print(s.module)
    # FIXME: FixedType kernels cannot be lowered


def test_signed_fixed_compare():
    def kernel(A: float32[4], B: float32[4]) -> int32[4, 4]:
        C: int32[4, 4] = 0
        for i in range(4):
            a: Fixed(8, 2) = A[i]
            b: Fixed(8, 2) = B[i]
            C[i, 0] = a < b
            C[i, 1] = a <= b
            C[i, 2] = a > b
            C[i, 3] = a >= b
        return C

    s = allo.customize(kernel)
    for predicate in ("slt", "sle", "sgt", "sge"):
        assert f"allo.cmp_fixed {predicate}" in str(s.module)
    mod = s.build(target="llvm")
    A = np.array([-2, 3, -2, 0], dtype=np.float32)
    B = np.array([3, -2, -2, 0], dtype=np.float32)
    expected = np.stack([A < B, A <= B, A > B, A >= B], axis=1)
    np.testing.assert_array_equal(mod(A, B), expected)


def test_fixed_shift():
    # Example from https://docs.amd.com/r/en-US/ug1399-vitis-hls/Class-Methods-Operators-and-Data-Members
    def kernel(A: Fixed(8, 3)[2]) -> float32[2]:
        shl: Fixed(25, 10) = A[0] << 2
        shr: Fixed(25, 10) = A[1] >> 2
        res: float32[2] = 0.0
        res[0] = float(shl)
        res[1] = float(shr)
        return res

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    A = np.array([5.375, 5.375], dtype=np.float32)
    np.testing.assert_allclose(mod(A), [-10.5, 1.25], rtol=1e-5)


def test_dynamic_type():
    def kernel[Ty]() -> int32:
        A: int32 = Ty.bits
        B: UInt(Ty.bits + 2) = 0
        C: UInt(Ty.fracs + 3) = 1
        return A + B + C

    s = allo.customize(kernel, instantiate=[Int(7)], verbose=True)
    print(s.module)


def test_fp16():
    def kernel(a: float16) -> float16:
        return a + 1

    s = allo.customize(kernel)
    assert "f16" in str(s.module)
    mod = s.build()
    assert mod(1.0) == kernel(1.0)


def test_fp16_array():
    def kernel(A: float16[10]) -> float16[10]:
        B: float16[10]
        for i in range(10):
            B[i] = A[i] + 1
        return B

    s = allo.customize(kernel)
    assert "f16" in str(s.module)
    mod = s.build()
    A = np.random.rand(10).astype(np.float16)
    B = mod(A)
    np.testing.assert_allclose(B, A + 1, rtol=1e-5)


def test_bf16_array():
    def kernel(A: bfloat16[10]) -> bfloat16[10]:
        B: bfloat16[10]
        for i in range(10):
            B[i] = A[i] + 1
        return B

    s = allo.customize(kernel)
    assert "bf16" in str(s.module)
    print(s.module)
    mod = s.build()
    A = np.random.rand(10).astype(ml_dtypes.bfloat16)
    B = mod(A)
    np.testing.assert_allclose(
        B.astype(np.float32), (A + 1).astype(np.float32), rtol=1e-2
    )


def test_fp16_array_inplace():
    def kernel(A: float16[10]):
        for i in range(10):
            A[i] += 1

    s = allo.customize(kernel)
    assert "f16" in str(s.module)
    mod = s.build()
    A = np.random.rand(10).astype(np.float16)
    res = A + 1
    mod(A)
    np.testing.assert_allclose(A, res, rtol=1e-5)


def test_select_typing():
    def kernel(flt: float32, itg: int32) -> float32:
        # if correctly typed, the select should have float32 result
        # resulting in a sitofp for itg.

        # if not correctly typed, the select should have int32 result
        # there would be no sitofp
        res: int32 = flt if flt > 0.0 else itg
        return res

    s = allo.customize(kernel)
    ir = str(s.module)
    assert "sitofp" in ir


def test_bconv2D_nchw():
    bs = 4
    ic, oc = 6, 16
    ih, iw = 8, 8
    kh, kw = 3, 3
    oh, ow = ih - kh + 1, iw - kw + 1
    L = ic * kh * kw

    def bconv(
        A: uint1[bs, ic, ih, iw], F: uint1[oc, ic, kh, kw]
    ) -> int32[bs, oc, oh, ow]:
        B: int32[bs, oc, oh, ow] = 0
        for n, c, h, w in allo.grid(bs, oc, oh, ow):
            # popcount
            v: int32 = 0
            for rc, rh, rw in allo.reduction(ic, kh, kw):
                v += A[n, rc, h + rh, w + rw] ^ F[c, rc, rh, rw]
            B[n, c, h, w] = L - (v << 1)
        return B

    s = allo.customize(bconv)
    print(s.module)
    mod = s.build()
    np_A = np.random.randint(0, 2, size=(bs, ic, ih, iw))
    np_B = np.random.randint(0, 2, size=(oc, ic, kh, kw))
    np_C = np.zeros((bs, oc, oh, ow), np.int32)

    for n in range(0, bs):
        for c in range(0, oc):
            for y in range(0, oh):
                for x in range(0, ow):
                    for rc in range(0, ic):
                        for rh in range(0, kh):
                            for rw in range(0, kw):
                                np_C[n][c][y][x] += 1 - 2 * (
                                    np_A[n][rc][y + rh][x + rw] ^ np_B[c][rc][rh][rw]
                                )

    allo_C = mod(np_A, np_B)
    assert np.array_equal(np_C, allo_C)
    print("Passed!")


def test_avgpool_nchw():
    bs = 4
    ic, oc = 16, 16
    ih, iw = 8, 8
    kh, kw = 2, 2
    stride = 2
    oh, ow = (ih - kh) // stride + 1, (iw - kw) // stride + 1

    def avgpool_nchw(A: float32[bs, ic, ih, iw], B: float32[bs, oc, oh, ow]):
        for n, c, h, w in allo.grid(bs, oc, oh, ow):
            v: float32 = 0.0
            for rh, rw in allo.reduction(kh, kw):
                v += A[n, c, h * stride + rh, w * stride + rw]
            B[n, c, h, w] = v / (kh * kw)

    s = allo.customize(avgpool_nchw)
    print(s.module)
    mod = s.build()
    np_A = np.random.rand(bs, ic, ih, iw).astype(np.float32)
    np_B = np.zeros((bs, oc, oh, ow), dtype=np.float32)
    mod(np_A, np_B)
    np_C = np.zeros((bs, oc, oh, ow), dtype=np.float32)
    avgpool_nchw(np_A, np_C)
    np.testing.assert_allclose(np_B, np_C, rtol=1e-5, atol=1e-5)


def test_fixed_gemm():
    M, N, K = 4, 4, 4
    T_IN, T_OUT = Fixed(26, 23), Fixed(30, 23)

    def gemm(A: T_IN[M, K], B: T_IN[K, N]) -> T_OUT[M, N]:
        C: T_OUT[M, N] = 0
        for i, j, k in allo.grid(M, N, K, name="C"):
            C[i, j] += A[i, k] * B[k, j]
        return C

    for T_IN, T_OUT in [
        (Fixed(26, 23), Fixed(30, 23)),
        (UFixed(25, 22), UFixed(29, 21)),
    ]:
        s = allo.customize(gemm)
        mod = s.build()
        np_A = np.random.random((M, K)).astype(np.float32)
        np_B = np.random.random((K, N)).astype(np.float32)
        np_C = np.matmul(np_A, np_B)
        np_C_allo = mod(np_A, np_B)
        np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-4, atol=1e-4)

    for T_IN, T_OUT in [
        (Fixed(8, 3), Fixed(16, 2)),
        (Fixed(7, 1), Fixed(15, 4)),
    ]:
        s = allo.customize(gemm)
        mod = s.build()
        np_A = np.random.randint(-8, 8, (M, K)).astype(np.float32)
        np_B = np.random.randint(-8, 8, (K, N)).astype(np.float32)
        np_C = np.matmul(np_A, np_B)
        np_C_allo = mod(np_A, np_B)
        np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-4, atol=1e-4)


def test_anywidth_int_constant():
    np_A = np.random.randint(-8, 8, size=(4, 4)).astype(np.int8)
    np_B = np.random.randint(-8, 8, size=(4, 4)).astype(np.int8)

    def kernel() -> Int(8)[4, 4]:
        A: Int(5)[4, 4] = np_A
        B: Int(5)[4, 4] = np_B
        C = A + B
        return C

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    np_C = mod()
    np.testing.assert_allclose(np_C, np_A + np_B, rtol=1e-5)


def test_polymorphism():
    def gemm[
        T: (
            float32,
            int32,
        ),
        M: int32,
        N: int32,
        K: int32,
    ](
        A: "T[M, K]", B: "T[K, N]"
    ) -> "T[M, N]":
        C: T[M, N] = 0
        for i, j, k in allo.grid(M, N, K):
            C[i, j] += A[i, k] * B[k, j]
        return C

    s = allo.customize(gemm, instantiate=[float32, 4, 4, 4])
    print(s.module)
    mod = s.build()
    np_A = np.random.random((4, 4)).astype(np.float32)
    np_B = np.random.random((4, 4)).astype(np.float32)
    allo_C = mod(np_A, np_B)
    np.testing.assert_allclose(np_A @ np_B, allo_C, rtol=1e-5)

    s1 = allo.customize(gemm, instantiate=[int32, 16, 16, 16])
    print(s1.module)
    mod1 = s1.build()
    np_A = np.random.randint(0, 10, size=(16, 16)).astype(np.int32)
    np_B = np.random.randint(0, 10, size=(16, 16)).astype(np.int32)
    allo_C = mod1(np_A, np_B)
    np.testing.assert_allclose(np_A @ np_B, allo_C, rtol=1e-5)


def test_multiple_poly_types():
    def vadd[
        T0,
        T1: Int,
        T2: (
            Float,
            Int,
        ),
        M: int32,
        N: int32,
    ](
        A: "T0[M, N]", B: "T1[M, N]"
    ) -> "T2[M, N]":
        C: T2[M, N] = 0
        for i in range(M):
            for j in range(N):
                C[i, j] = A[i, j] + B[i, j]
        return C

    s = allo.customize(vadd, instantiate=[float32, int32, float32, 32, 32])
    print(s.module)
    mod = s.build()
    np_A = np.random.random((32, 32)).astype(np.float32)
    np_B = np.random.randint(0, 10, (32, 32)).astype(np.int32)
    allo_C = mod(np_A, np_B)
    np.testing.assert_allclose(np_A + np_B, allo_C, rtol=1e-5)


def test_boolean():
    def kernel(A: bool[16]) -> bool[16]:
        B: bool[16] = 0
        for i in range(16):
            if A[i]:
                B[i] = 1
            else:
                B[i] = 0
        return B

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    np_A = np.random.randint(0, 2, size=(16)).astype(np.bool_)
    np_B = mod(np_A)
    np.testing.assert_array_equal(np_A, np_B)


def test_struct_simple():
    struct_type = T.Struct({"x": int32, "y": float32})

    def kernel(x: int32[16], y: float32[16]) -> int32:
        sum_val: int32 = 0
        for i in range(16):
            # Create struct inside function
            point: struct_type = {"x": x[i], "y": y[i]}
            sum_val += point["x"]
            sum_val += int(point["y"])
        return sum_val

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()

    # Create separate arrays for x and y
    np_x = np.zeros(16, dtype=np.int32)
    np_y = np.zeros(16, dtype=np.float32)

    # Fill with test data
    for i in range(16):
        np_x[i] = i
        np_y[i] = float(i)

    allo_result = mod(np_x, np_y)

    # Calculate expected result
    expected = sum(x + int(y) for x, y in zip(np_x, np_y))

    assert allo_result == expected


def test_sin_float32():
    def kernel(A: float32[10]) -> float32[10]:
        B: float32[10]
        for i in range(10):
            B[i] = allo.sin(A[i])
        return B

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    A = np.random.rand(10).astype(np.float32)
    B = mod(A)
    np.testing.assert_allclose(B, np.sin(A), rtol=1e-5)


def test_sin_float64():
    def kernel(A: float64[10]) -> float64[10]:
        B: float64[10]
        for i in range(10):
            B[i] = allo.sin(A[i])
        return B

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    A = np.random.rand(10).astype(np.float64)
    B = mod(A)
    assert B.dtype == np.float64
    np.testing.assert_allclose(B, np.sin(A), rtol=1e-5)


def test_float64_math_ops():
    def kernel(A: float64[10]) -> float64[10]:
        B: float64[10]
        for i in range(10):
            B[i] = allo.exp(A[i]) + allo.log(A[i]) + allo.sqrt(A[i])
        return B

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    A = np.random.uniform(0.1, 2.0, size=10).astype(np.float64)
    B = mod(A)
    assert B.dtype == np.float64
    expected = np.exp(A) + np.log(A) + np.sqrt(A)
    np.testing.assert_allclose(B, expected, rtol=1e-5)


def test_float64_trig_ops():
    def kernel(A: float64[10]) -> float64[10]:
        B: float64[10]
        for i in range(10):
            B[i] = allo.sin(A[i]) + allo.cos(A[i]) + allo.tan(A[i])
        return B

    s = allo.customize(kernel)
    print(s.module)
    mod = s.build()
    A = np.random.uniform(-1.0, 1.0, size=10).astype(np.float64)
    B = mod(A)
    assert B.dtype == np.float64
    expected = np.sin(A) + np.cos(A) + np.tan(A)
    np.testing.assert_allclose(B, expected, rtol=1e-5)


######################################################################
# Legacy tests
######################################################################


def test_type_comparison():
    # float type attributes
    assert float32.fracs == 23
    assert float32.exponent == 8
    assert float32.bits == 32
    assert float64.fracs == 52
    assert float64.exponent == 11
    assert float64.bits == 64
    # type comparision
    list_of_types = [float32, float64]
    list_of_types += [Int(i) for i in range(2, 66, 4)]
    list_of_types += [UInt(i) for i in range(2, 66, 4)]
    list_of_types += [Fixed(i, i - 2) for i in range(2, 66, 4)]
    list_of_types += [UFixed(i, i - 2) for i in range(2, 66, 4)]
    for i in range(len(list_of_types)):
        for j in range(len(list_of_types)):
            if i == j:
                assert list_of_types[i] == list_of_types[j]
            else:
                assert list_of_types[i] != list_of_types[j]


if __name__ == "__main__":
    pytest.main([__file__])
