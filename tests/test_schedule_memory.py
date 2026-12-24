# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import allo
import numpy as np
import pytest
from allo._mlir.dialects import func as func_d
from allo.ir.transform import find_func_in_module
from allo.ir.types import int32, uint32, float32


def test_reuse_blur_x():
    def reuse_blur_x(A: int32[10, 10]) -> int32[10, 8]:
        B: int32[10, 8] = 0
        for y, x in allo.grid(10, 8):
            B[y, x] = A[y, x] + A[y, x + 1] + A[y, x + 2]
        return B

    s = allo.customize(reuse_blur_x)
    RB = s.reuse_at(s.A, "x")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_C = np.zeros((10, 8), dtype="int")

    for y in range(0, 10):
        for x in range(0, 8):
            np_C[y][x] = np_A[y][x] + np_A[y][x + 1] + np_A[y][x + 2]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


@pytest.mark.parametrize("Ty", [int32, uint32])
def test_reuse_blur_x_index_cast(Ty):
    def kernel(A: int32[2, 10], factor: Ty[1]) -> int32[2, 8]:
        B: int32[2, 8] = 0
        for y, x in allo.grid(2, 8):
            B[y, x] = A[y, x] + A[y, x + 1] + A[y, x + 2] + x * factor[0]
        return B

    s = allo.customize(kernel)
    A = np.arange(20, dtype=np.int32).reshape(2, 10)
    factor = np.ones(1, dtype=np.int32 if Ty == int32 else np.uint32)
    expected = A[:, :-2] + A[:, 1:-1] + A[:, 2:] + np.arange(8, dtype=np.int32)
    baseline = s.build(target="llvm")(A, factor)
    np.testing.assert_array_equal(baseline, expected)

    s.reuse_at(s.A, "x")
    result = s.build(target="llvm")(A, factor)
    np.testing.assert_array_equal(result, baseline)


def test_reuse_and_partition():
    def reuse_and_partition(A: int32[10, 10], F: int32[3, 3]) -> int32[8, 8]:
        B: int32[8, 8] = 0
        for y, x in allo.grid(8, 8):
            v: int32 = 0
            for r, c in allo.reduction(3, 3):
                # B[y, x] += A[y + r, x + c] * F[r, c]
                v += A[y + r, x + c] * F[r, c]
            B[y, x] = v
        return B

    s = allo.customize(reuse_and_partition)
    LB = s.reuse_at(s.A, "y")
    WB = s.reuse_at(LB, "x")
    s.partition(LB, dim=1)
    s.partition(WB)
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_F = np.random.randint(0, 10, size=(3, 3)).astype(np.int32)
    np_C = np.zeros((8, 8), dtype="int")

    for y in range(0, 8):
        for x in range(0, 8):
            for r in range(0, 3):
                for c in range(0, 3):
                    np_C[y][x] += np_A[y + r][x + c] * np_F[r][c]

    np_B = mod(np_A, np_F)
    assert np.array_equal(np_B, np_C)


def test_reuse_blur_x_tensor():
    def reuse_blur_x_tensor(A: int32[10, 10]) -> int32[10, 8]:
        X: int32[10, 10] = 0
        for y, x in allo.grid(10, 10):
            X[y, x] = A[y, x]

        B: int32[10, 8] = 0
        for yy, xx in allo.grid(10, 8):
            B[yy, xx] = X[yy, xx] + X[yy, xx + 1] + X[yy, xx + 2]
        return B

    s = allo.customize(reuse_blur_x_tensor)
    RB = s.reuse_at(s.X, "xx")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_C = np.zeros((10, 8), dtype="int")

    for y in range(0, 10):
        for x in range(0, 8):
            np_C[y][x] = np_A[y][x] + np_A[y][x + 1] + np_A[y][x + 2]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_reuse_blur_y():
    def reuse_blur_y(A: int32[10, 10]) -> int32[8, 10]:
        B: int32[8, 10] = 0
        for y, x in allo.grid(8, 10):
            B[y, x] = A[y, x] + A[y + 1, x] + A[y + 2, x]
        return B

    s = allo.customize(reuse_blur_y)
    RB = s.reuse_at(s.A, "y")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_C = np.zeros((8, 10), dtype="int")

    for y in range(0, 8):
        for x in range(0, 10):
            np_C[y][x] = np_A[y][x] + np_A[y + 1][x] + np_A[y + 2][x]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_reuse_blur_x_y():
    def reuse_blur_x_y(A: int32[10, 10]) -> int32[8, 8]:
        B: int32[8, 8] = 0
        for y, x in allo.grid(8, 8):
            B[y, x] = A[y, x] + A[y + 1, x + 1] + A[y + 2, x + 2]
        return B

    s = allo.customize(reuse_blur_x_y)
    RB_y = s.reuse_at(s.A, "y")
    RB_x = s.reuse_at(RB_y, "x")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_C = np.zeros((8, 8), dtype="int")

    for y in range(0, 8):
        for x in range(0, 8):
            np_C[y][x] = np_A[y][x] + np_A[y + 1][x + 1] + np_A[y + 2][x + 2]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_reuse_blur_x_3D():
    def reuse_blur_x_3D(A: int32[10, 10, 2]) -> int32[10, 8, 2]:
        B: int32[10, 8, 2] = 0
        for y, x, c in allo.grid(10, 8, 2):
            B[y, x, c] = A[y, x, c] + A[y, x + 1, c] + A[y, x + 2, c]
        return B

    s = allo.customize(reuse_blur_x_3D)
    RB = s.reuse_at(s.A, "x")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10, 2)).astype(np.int32)
    np_C = np.zeros((10, 8, 2), dtype="int")

    for y in range(0, 10):
        for x in range(0, 8):
            for c in range(0, 2):
                np_C[y][x][c] = np_A[y][x][c] + np_A[y][x + 1][c] + np_A[y][x + 2][c]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_reuse_blur_y_3D():
    def reuse_blur_y_3D(A: int32[10, 10, 2]) -> int32[8, 10, 2]:
        B: int32[8, 10, 2] = 0
        for y, x, c in allo.grid(8, 10, 2):
            B[y, x, c] = A[y, x, c] + A[y + 1, x, c] + A[y + 2, x, c]
        return B

    s = allo.customize(reuse_blur_y_3D)
    RB = s.reuse_at(s.A, "y")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10, 2)).astype(np.int32)
    np_C = np.zeros((8, 10, 2), dtype="int")

    for y in range(0, 8):
        for x in range(0, 10):
            for c in range(0, 2):
                np_C[y][x][c] = np_A[y][x][c] + np_A[y + 1][x][c] + np_A[y + 2][x][c]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_reuse_blur_x_y_3D():
    def reuse_blur_x_y_3D(A: int32[10, 10, 2]) -> int32[8, 8, 2]:
        B: int32[8, 8, 2] = 0
        for y, x, c in allo.grid(8, 8, 2):
            B[y, x, c] = A[y, x, c] + A[y + 1, x + 1, c] + A[y + 2, x + 2, c]
        return B

    s = allo.customize(reuse_blur_x_y_3D)
    RB_y = s.reuse_at(s.A, "y")
    RB_x = s.reuse_at(RB_y, "x")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10, 2)).astype(np.int32)
    np_C = np.zeros((8, 8, 2), dtype="int")

    for y in range(0, 8):
        for x in range(0, 8):
            for c in range(0, 2):
                np_C[y][x][c] = (
                    np_A[y][x][c] + np_A[y + 1][x + 1][c] + np_A[y + 2][x + 2][c]
                )

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_reuse_blur_x_y_z_3D():
    def reuse_blur_x_y_z_3D(A: int32[10, 8, 6]) -> int32[8, 6, 4]:
        B: int32[8, 6, 4] = 0
        for y, x, z in allo.grid(8, 6, 4):
            B[y, x, z] = A[y, x, z] + A[y + 1, x + 1, z + 1] + A[y + 2, x + 2, z + 2]
        return B

    s = allo.customize(reuse_blur_x_y_z_3D)
    RB_y = s.reuse_at(s.A, "y")
    RB_x = s.reuse_at(RB_y, "x")
    RB_z = s.reuse_at(RB_x, "z")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 8, 6)).astype(np.int32)
    np_C = np.zeros((8, 6, 4), dtype="int")

    for y in range(0, 8):
        for x in range(0, 6):
            for z in range(0, 4):
                np_C[y][x][z] = (
                    np_A[y][x][z]
                    + np_A[y + 1][x + 1][z + 1]
                    + np_A[y + 2][x + 2][z + 2]
                )

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_conv2D_lb():
    def conv2D_lb(A: int32[10, 10]) -> int32[8, 8]:
        B: int32[8, 8] = 0
        for y, x in allo.grid(8, 8):
            v: int32 = 0
            for r, c in allo.reduction(3, 3):
                v += A[y + r, x + c]
            B[y, x] = v
        return B

    s = allo.customize(conv2D_lb)
    LB = s.reuse_at(s.A, "y")
    print(s.module)
    mod = s.build()


def test_interleaving_acc():
    # https://github.com/cornell-zhang/allo-dialect/blob/v0.1/test/Transforms/memory/buffer_gemm.mlir#L86
    M, N, K = 1024, 1024, 1024

    def gemm(A: float32[M, K], B: float32[K, N]) -> float32[M, N]:
        C: float32[M, N] = 0.0
        for i, j in allo.grid(M, N):
            for k in allo.reduction(K):
                C[i, j] += A[i, k] * B[k, j]
        return C

    s = allo.customize(gemm)
    print(s.module)
    s.reorder("k", "j")
    s.buffer_at(s.C, axis="i")
    s.pipeline("j")
    print(s.module)

    # CPU simulation
    mod = s.build()
    np_A = np.random.random((M, K)).astype(np.float32)
    np_B = np.random.random((K, N)).astype(np.float32)
    np_C = np.matmul(np_A, np_B)
    np_C_allo = mod(np_A, np_B)
    np.testing.assert_allclose(np_C, np_C_allo, rtol=1e-5)
    print(s.build(target="vhls"))


def test_buffer_at():
    M, N = 1024, 1024

    def gemm(A: float32[M, N]) -> float32[M, N]:
        B: float32[M, N] = 0.0
        for i, j in allo.grid(M, N):
            B[i, j] = A[i, j] + 1.0
        return B

    s = allo.customize(gemm)
    s.buffer_at(s.B, axis="i")
    print(s.module)


def test_partition_basic():
    def partition_basic(A: int32[10, 10]) -> int32[10, 10]:
        B: int32[10, 10] = 0
        for x, y in allo.grid(10, 10):
            B[x, y] = A[x, y]
        return B

    s = allo.customize(partition_basic)
    s.partition(s.A)
    print(s.module)
    ir = str(s.module)
    assert "affine_map<(d0, d1) -> (d0, d1, 0, 0)>" in ir


def test_partition_type():
    def partition_type(A: int32[10, 10]) -> int32[10, 10]:
        B: int32[10, 10] = 0
        for x, y in allo.grid(10, 10):
            B[x, y] = A[x, y]
        return B

    def test_1():
        s0 = allo.customize(partition_type)
        s0.partition(s0.A)
        print(s0.module)
        ir = str(s0.module)
        assert "affine_map<(d0, d1) -> (d0, d1, 0, 0)>" in ir

    def test_2():
        s1 = allo.customize(partition_type)
        s1.partition(s1.A, partition_type=1, dim=0, factor=2)
        print(s1.module)
        ir = str(s1.module)
        assert (
            "affine_map<(d0, d1) -> (d0 floordiv 5, d1 floordiv 5, d0 mod 5, d1 mod 5)>"
            in ir
        )

    def test_3():
        s2 = allo.customize(partition_type)
        s2.partition(s2.A, partition_type=2)
        print(s2.module)
        ir = str(s2.module)
        assert (
            "affine_map<(d0, d1) -> (d0 mod 0, d1 mod 0, d0 floordiv 0, d1 floordiv 0)>"
            in ir
        )

    test_1()
    test_2()
    test_3()


def test_partition_dim_factor():
    def partition_dim_factor(A: int32[10, 10]) -> int32[10, 10]:
        B: int32[10, 10] = 0
        for x, y in allo.grid(10, 10):
            B[x, y] = A[x, y]
        return B

    s = allo.customize(partition_dim_factor)
    s.partition(s.A, dim=1, factor=2)
    print(s.module)
    ir = str(s.module)
    assert "affine_map<(d0, d1) -> (d0, 0, 0, d1)>" in ir


def test_partition_multi_dim():
    def multi_dim_partition(A: int32[8, 8, 8]) -> int32[8, 8, 8]:
        B: int32[8, 8, 8] = 0
        for x, y, z in allo.grid(8, 8, 8):
            B[x, y, z] = A[x, y, z]
        return B

    # Test 1: Complete partition on two different dimensions
    s1 = allo.customize(multi_dim_partition)
    s1.partition(s1.A, dim=1)
    s1.partition(s1.A, dim=2)
    ir1 = str(s1.module)
    assert "affine_map" in ir1
    # Verify HLS code emits two separate array_partition pragmas
    mod1 = s1.build(target="vhls")
    hls1 = mod1.hls_code
    assert "#pragma HLS array_partition variable=v0 complete dim=1" in hls1
    assert "#pragma HLS array_partition variable=v0 complete dim=2" in hls1

    # Test 2: Block partition on two different dimensions with factors
    s2 = allo.customize(multi_dim_partition)
    s2.partition(s2.A, partition_type=1, dim=1, factor=4)
    s2.partition(s2.A, partition_type=1, dim=2, factor=4)
    ir2 = str(s2.module)
    assert "affine_map" in ir2
    # Verify HLS code emits two separate block partition pragmas
    mod2 = s2.build(target="vhls")
    hls2 = mod2.hls_code
    assert "#pragma HLS array_partition variable=v0 block dim=1 factor=4" in hls2
    assert "#pragma HLS array_partition variable=v0 block dim=2 factor=4" in hls2

    # Test 3: Mixed partition types on different dimensions
    # Complete on dim=1 + Block on dim=2
    s3a = allo.customize(multi_dim_partition)
    s3a.partition(s3a.A, partition_type=0, dim=1)  # Complete
    s3a.partition(s3a.A, partition_type=1, dim=2, factor=4)  # Block
    mod3a = s3a.build(target="vhls")
    hls3a = mod3a.hls_code
    assert "#pragma HLS array_partition variable=v0 complete dim=1" in hls3a
    assert "#pragma HLS array_partition variable=v0 block dim=2 factor=4" in hls3a

    # Cyclic on dim=1 + Complete on dim=2
    s3b = allo.customize(multi_dim_partition)
    s3b.partition(s3b.A, partition_type=2, dim=1, factor=2)  # Cyclic
    s3b.partition(s3b.A, partition_type=0, dim=2)  # Complete
    mod3b = s3b.build(target="vhls")
    hls3b = mod3b.hls_code
    assert "#pragma HLS array_partition variable=v0 cyclic dim=1 factor=2" in hls3b
    assert "#pragma HLS array_partition variable=v0 complete dim=2" in hls3b

    # Test 4: Partitioning the same dimension twice should raise an error
    s4 = allo.customize(multi_dim_partition)
    s4.partition(s4.A, dim=1)
    with pytest.raises(
        Exception, match="Cannot partition the same array on dimension 1 twice"
    ):
        s4.partition(s4.A, dim=1)

    # Test 5: Mixing all-dim (dim=0) with per-dim should raise an error
    s5 = allo.customize(multi_dim_partition)
    s5.partition(s5.A, dim=1)
    with pytest.raises(Exception, match="Cannot mix all-dim partitioning"):
        s5.partition(s5.A, dim=0)


def test_reshape():
    def reshape(A: int32[10, 10]) -> int32[10, 10]:
        B: int32[10, 10] = 0
        for x, y in allo.grid(10, 10):
            B[x, y] = A[x, y]
        C: int32[10, 10] = 0
        for xx, yy in allo.grid(10, 10):
            C[xx, yy] = B[xx, yy]
        return C

    s = allo.customize(reshape)
    s.reshape(s.B, (2, 5, 2, 5))
    print(s.module)
    ir = str(s.module)
    assert "memref<2x5x2x5xi32>" in ir


def test_conv2D_lb_wb_schedule():
    def conv2D_lb_wb_schedule(A: int32[10, 10]) -> int32[8, 8]:
        B: int32[8, 8] = 0
        for y, x in allo.grid(8, 8):
            v: int32 = 0
            for r, c in allo.reduction(3, 3):
                v += A[y + r, x + c]
            B[y, x] = v
        return B

    s = allo.customize(conv2D_lb_wb_schedule)
    # xo, xi = s.split("x", 4)
    s.split("x", 4)
    s.reorder("x.outer", "y", "x.inner")
    LB = s.reuse_at(s.A, "y")
    WB = s.reuse_at(LB, "x.inner")
    s.partition(LB, dim=2)
    s.partition(WB)
    s.reshape(s.B, (8, 2, 4))
    s.pipeline("y")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_C = np.zeros((8, 2, 4), dtype="int")

    for y in range(0, 8):
        for xo in range(0, 2):
            for xi in range(0, 4):
                for r in range(0, 3):
                    for c in range(0, 3):
                        np_C[y][xo][xi] += np_A[y + r][xi + xo * 4 + c]

    np_B = mod(np_A)

    assert np.array_equal(np_B, np_C)


def test_conv2D_lb_wb_stride_2():
    def conv2D_lb_wb_schedule(A: int32[10, 10]) -> int32[4, 4]:
        B: int32[4, 4] = 0
        for y, x in allo.grid(4, 4):
            v: int32 = 0
            for r, c in allo.reduction(3, 3):
                v += A[y * 2 + r, x * 2 + c]
            B[y, x] = v
        return B

    s = allo.customize(conv2D_lb_wb_schedule)
    LB = s.reuse_at(s.A, "y")
    WB = s.reuse_at(LB, "x")
    print(s.module)
    mod = s.build()

    np_A = np.random.randint(0, 10, size=(10, 10)).astype(np.int32)
    np_C = np.zeros((4, 4), dtype="int")

    for y in range(0, 4):
        for x in range(0, 4):
            for r in range(0, 3):
                for c in range(0, 3):
                    np_C[y][x] += np_A[y * 2 + r][x * 2 + c]

    np_B = mod(np_A)
    assert np.array_equal(np_B, np_C)


def test_avgpool_nchw():
    bs = 4
    ic, oc = 16, 16
    ih, iw = 8, 8
    kh, kw = 2, 2
    stride = 1
    oh, ow = (ih - kh) // stride + 1, (iw - kw) // stride + 1
    dtype = float32

    def avgpool_nchw(A: dtype[bs, ic, ih, iw]) -> dtype[bs, oc, oh, ow]:
        B: dtype[bs, oc, oh, ow] = 0.0
        for n, c, h, w in allo.grid(bs, oc, oh, ow):
            v: dtype = 0.0
            for rh, rw in allo.reduction(kh, kw):
                v += A[n, c, h * stride + rh, w * stride + rw]
            B[n, c, h, w] = v / (kh * kw)
        return B

    s = allo.customize(avgpool_nchw)
    LB = s.reuse_at(s.A, "h")
    WB = s.reuse_at(LB, "w")
    print(s.module)
    mod = s.build()

    np_A = np.random.random((bs, ic, ih, iw)).astype(np.float32)
    np_C = np.zeros((bs, oc, oh, ow), dtype="float")

    for n in range(0, bs):
        for c in range(0, oc):
            for y in range(0, oh):
                for x in range(0, ow):
                    for rh in range(0, kh):
                        for rw in range(0, kw):
                            np_C[n][c][y][x] += (
                                np_A[n][c][y * stride + rh][x * stride + rw]
                            ) / (kh * kw)

    np_B = mod(np_A)
    assert np.allclose(np_B, np_C)


def test_call_partition():
    M, N = 2, 2

    def matrix_addi(A: int32[M, N]) -> int32[M, N]:
        B: int32[M, N]
        for i, j in allo.grid(M, N):
            B[i, j] = A[i, j] + 1
        return B

    def top(inp: int32[M, N]) -> int32[M, N]:
        outp: int32[M, N]
        temp1 = matrix_addi(inp)
        temp2 = matrix_addi(inp)
        for i, j in allo.grid(M, N):
            outp[i, j] = temp1[i, j] + temp2[i, j]
        return outp

    s = allo.customize(top)
    s.partition(s.temp1)
    s.partition(s.temp2)
    print(s.module)


def test_call_partition_nested():
    M, N = 2, 2

    def matrix_addi(A: int32[M, N]) -> int32[M, N]:
        B: int32[M, N]
        for i, j in allo.grid(M, N):
            B[i, j] = A[i, j] + 1
        return B

    def matrix_add(A: int32[M, N], B: int32[M, N]) -> int32[M, N]:
        C: int32[M, N]
        for i, j in allo.grid(M, N):
            C[i, j] = A[i, j] + B[i, j]
        return C

    def top(inp: int32[M, N]) -> int32[M, N]:
        temp1 = matrix_addi(inp)
        temp2 = matrix_addi(inp)
        res = matrix_add(temp1, temp2)
        return res

    s = allo.customize(top)
    s.partition(s.temp1)
    print(s.module)

    f = s.build(target="vhls")
    print(f)


def test_partition_constant_array():
    np_A = np.zeros((32,), dtype=np.int32)

    def kernel() -> int32[32]:
        A: int32[32] = np_A
        return A

    s = allo.customize(kernel)
    s.partition(s.A)
    print(s.module)


def test_partition_single_function_call():
    """Test partitioning a single function call result"""
    N = 8

    def plus_one(data: float32[N]) -> float32[N]:
        """Adds 1 to each element of the input tensor and returns a new tensor"""
        result: float32[N] = 0.0
        for i in range(N):
            result[i] = data[i] + 1.0
        return result

    def kernel(input: float32[N]) -> float32[N, N]:
        result: float32[N, N] = 0.0
        for i in range(N):
            partial_result = plus_one(input)
            for j in range(N):
                result[i, j] = partial_result[j]
        return result

    s = allo.customize(kernel)
    s.partition("kernel:partial_result")


def test_partition_chained_function_calls():
    """Test partitioning with chained function calls where output of one function feeds into another"""
    N = 8

    def plus_one(data: float32[N]) -> float32[N]:
        """Adds 1 to each element of the input tensor and returns a new tensor"""
        result: float32[N] = 0.0
        for i in range(N):
            result[i] = data[i] + 1.0
        return result

    def plus_two(data: float32[N]) -> float32[N]:
        """Adds 2 to each element of the input tensor and returns a new tensor"""
        result: float32[N] = 0.0
        for i in range(N):
            result[i] = data[i] + 2.0
        return result

    def kernel(input: float32[N]) -> float32[N, N]:
        result: float32[N, N] = 0.0
        for i in range(N):
            partial_result_1 = plus_one(input)
            partial_result_2 = plus_two(partial_result_1)
            for j in range(N):
                result[i, j] = partial_result_2[j]
        return result

    s = allo.customize(kernel)
    s.partition("kernel:partial_result_1")


def test_partition_nested_function_calls():
    """Test partitioning with nested function calls where one function calls another internally"""
    N = 8

    def plus_one(data: float32[N]) -> float32[N]:
        """Adds 1 to each element of the input tensor and returns a new tensor"""
        result: float32[N] = 0.0
        for i in range(N):
            result[i] = data[i] + 1.0
        return result

    def plus_two_sub(data: float32[N]) -> float32[N]:
        """Adds 2 to each element of the input tensor and returns a new tensor"""
        result: float32[N] = 0.0
        for i in range(N):
            result[i] = data[i] + 2.0
        return result

    def plus_two(data: float32[N]) -> float32[N]:
        """Adds 2 to each element of the input tensor and returns a new tensor"""
        a: float32[N] = 0.0
        for i in range(N):
            a[i] = data[i] + 2.0
        result = plus_two_sub(data)
        return result

    def kernel(input: float32[N]) -> float32[N, N]:
        result: float32[N, N] = 0.0
        for i in range(N):
            partial_result_1 = plus_one(input)
            partial_result_2 = plus_two(partial_result_1)
            for j in range(N):
                result[i, j] = partial_result_2[j]
        return result

    s = allo.customize(kernel)
    s.partition("kernel:partial_result_1")


def test_partition_with_returned_parameter():
    """A function that returns its own parameter must not break partition"""

    def ident(v: int32) -> int32:
        return v

    def kernel(A: int32[4]) -> int32[4]:
        B: int32[4] = 0
        for i in range(4):
            B[i] = ident(A[i])
        return B

    s = allo.customize(kernel)
    s.partition(s.B, dim=1)
    A = np.arange(4, dtype=np.int32)
    np.testing.assert_array_equal(s.build()(A), A)


def test_partition_array_through_returned_parameter():
    """Partitioning a buffer also partitions the alias returned by a function"""

    def ident(v: int32[4]) -> int32[4]:
        return v

    def kernel(A: int32[4]) -> int32[4]:
        B: int32[4] = ident(A)
        C: int32[4] = 0
        for i in range(4):
            C[i] = B[i] + 1
        return C

    s = allo.customize(kernel)
    unpartitioned = find_func_in_module(s.module, "kernel").arguments[0].type
    s.partition(s.A, dim=1)
    ident_type = find_func_in_module(s.module, "ident").type
    kernel_func = find_func_in_module(s.module, "kernel")
    partitioned = kernel_func.arguments[0].type
    assert partitioned != unpartitioned
    # parameter and return type of `ident`, and the alias `B` in `kernel`
    assert ident_type.inputs == [partitioned]
    assert ident_type.results == [partitioned]
    calls = [op for op in kernel_func.entry_block if isinstance(op, func_d.CallOp)]
    assert [call.result.type for call in calls] == [partitioned]


if __name__ == "__main__":
    pytest.main([__file__])
