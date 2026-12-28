/*
 * Copyright Allo authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <aie_api/aie.hpp>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

#define NOCPP

// Read each group before storing because the output can alias the input.
template <int M, int N, typename T, typename Op>
static inline void transform_rows(T *out, Op op) {
  constexpr int group = 4;
  static_assert(M % group == 0);
  for (int r = 0; r < M; r += group) {
    aie::vector<T, N> result[group];
#pragma clang loop unroll(full)
    for (int i = 0; i < group; ++i)
      result[i] = op(r + i);
#pragma clang loop unroll(full)
    for (int i = 0; i < group; ++i)
      aie::store_v(out + (r + i) * N, result[i]);
  }
}

template <typename T_in, typename T_out, int M, int N>
void row_rescale(T_in *tensor_in, T_in *__restrict scale_factors,
                 T_out *tensor_out) {
  transform_rows<M, N>(tensor_out, [&](int r) {
    return aie::mul(aie::load_v<N>(tensor_in + r * N), scale_factors[r])
        .template to_vector<T_out>();
  });
}

extern "C" {
// Volatile vector stores prevent Peano from lowering the clear to memset.
void init_attn_output(bfloat16 out[32][64]) {
  constexpr int lanes = __AIE_ARCH__ == 21 ? 32 : 16;
  using Vec = aie::vector<bfloat16, lanes>::native_type;
  auto *dst = reinterpret_cast<volatile Vec *>(out);
  const Vec zeros = aie::zeros<bfloat16, lanes>();
  for (int i = 0; i < 32 * 64 / lanes; ++i)
    dst[i] = zeros;
}

void add_attn_output(bfloat16 prev[32][64], bfloat16 pv[32][64],
                     bfloat16 out[32][64]) {
  transform_rows<32, 64>(&out[0][0], [&](int r) {
    return aie::add(aie::load_v<64>(prev[r]), aie::load_v<64>(pv[r]));
  });
}

void scale_attn_output(bfloat16 tensor_in[32][64], bfloat16 sum_exp[32],
                       bfloat16 tensor_out[32][64]) {
  alignas(aie::vector_decl_align) bfloat16 inv_sum[32];
  aie::store_v(inv_sum, aie::inv(aie::load_v<32>(sum_exp)));
  row_rescale<bfloat16, bfloat16, 32, 64>(&tensor_in[0][0], inv_sum,
                                          &tensor_out[0][0]);
}

void rescale_attn_output(bfloat16 tensor_in[32][64], bfloat16 scale_exp[32],
                         bfloat16 tensor_out[32][64]) {
  row_rescale<bfloat16, bfloat16, 32, 64>(&tensor_in[0][0], scale_exp,
                                          &tensor_out[0][0]);
}
}
