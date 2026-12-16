/*
 * Copyright Allo authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <aie_api/aie.hpp>
#include <algorithm>
#include <limits>

constexpr int VEC_LEN = 32;

// As a standalone exponential, exp_vector can have large relative errors on XDNA2.
// For example, exp(64) measured 20.5% low and exp(-64) 25.6% high.
static inline aie::vector<bfloat16, VEC_LEN>
exp_vector(aie::vector<bfloat16, VEC_LEN> input) {
  // Two positive BF16 terms preserve precision and keep -inf negative.
  constexpr float log2e_hi = 1.4375f;
  constexpr float log2e_lo = 1.44269504089f - log2e_hi;
  auto exponent = aie::mul(input, bfloat16(log2e_hi));
  exponent = aie::mac(exponent, input, bfloat16(log2e_lo));
  return aie::exp2<bfloat16>(exponent.to_vector<float>());
}

template <const int N>
void exp_bf16_func(bfloat16 *restrict in, bfloat16 *restrict out) {
  static_assert(N % VEC_LEN == 0);
  for (int i = 0; i < N; i += VEC_LEN) {
    aie::store_v(out + i, exp_vector(aie::load_v<VEC_LEN>(in + i)));
  }
}

template <const int N>
void softmax_simple_bf16(bfloat16 *restrict input_vector,
                         bfloat16 *restrict output_vector) {
  event0();
  static_assert(N > 0 && N % VEC_LEN == 0);
  auto max_vec = aie::load_v<VEC_LEN>(input_vector);
  for (int i = VEC_LEN; i < N; i += VEC_LEN) {
    max_vec = aie::max(max_vec, aie::load_v<VEC_LEN>(input_vector + i));
  }
  const bfloat16 maximum = aie::reduce_max(max_vec);
  auto sum = aie::zeros<accfloat, VEC_LEN>();
  for (int i = 0; i < N; i += VEC_LEN) {
    auto input = aie::load_v<VEC_LEN>(input_vector + i);
    auto weights = exp_vector(aie::sub(input, maximum));
    sum = aie::add(sum, weights);
    aie::store_v(output_vector + i, weights);
  }

  const bfloat16 inv_sum =
      bfloat16(aie::inv(aie::reduce_add(sum.to_vector<float>())));
  for (int i = 0; i < N; i += VEC_LEN) {
    auto weights = aie::load_v<VEC_LEN>(output_vector + i);
    aie::store_v(output_vector + i,
                 aie::mul(weights, inv_sum).to_vector<bfloat16>());
  }

  event1();
}

template <int L>
void init_softmax(bfloat16 *__restrict max_logit,
                  bfloat16 *__restrict sum_exp) {
  // max_logit = np.full((L, 1), -np.inf)
  // sum_exp = np.zeros((L, 1))
  constexpr int vec_factor =
      256 / (sizeof(bfloat16) * 8); // one 256 bit store unit
  static_assert(L % vec_factor == 0);
  const bfloat16 neg_inf = bfloat16(-std::numeric_limits<float>::infinity());
  const aie::vector<bfloat16, vec_factor> neg_infs =
      aie::broadcast<bfloat16, vec_factor>(neg_inf);
  const aie::vector<bfloat16, vec_factor> zeros =
      aie::zeros<bfloat16, vec_factor>();
  for (int iter = 0; iter < L; iter += vec_factor) {
    aie::store_v(max_logit, neg_infs);
    max_logit += vec_factor;
    aie::store_v(sum_exp, zeros);
    sum_exp += vec_factor;
  }
}

extern "C" {

void exp_bf16(bfloat16 a_in[1024], bfloat16 c_out[1024]) {
  exp_bf16_func<1024>(a_in, c_out);
}

void vector_softmax_bf16(bfloat16 a_in[1024], bfloat16 c_out[1024]) {
  softmax_simple_bf16<1024>(a_in, c_out);
}

void init_softmax(bfloat16 max_logit[32], bfloat16 sum_exp[32]) {
  init_softmax<32>(max_logit, sum_exp);
}

void online_softmax(bfloat16 attention_score[32][32],
                    bfloat16 prev_max_logit[32], bfloat16 prev_sum_exp[32],
                    bfloat16 attention_weight[32][32], bfloat16 scale_exp[32],
                    bfloat16 new_max_logit[32], bfloat16 new_sum_exp[32]) {
  constexpr int ROW = 32;
  constexpr int COL = 32; // == VEC_LEN, one row per vector
  const bfloat16 scale = bfloat16(0.125f);

  alignas(aie::vector_decl_align) bfloat16 tmp_max_logit[ROW];

  // Pass 1: row max + write (scores * 0.125 - row_max) back into
  // attention_score
  for (int r = 0; r < ROW; r++) {
    bfloat16 *row_ptr = &attention_score[r][0];
    aie::vector<bfloat16, COL> scores = aie::load_v<COL>(row_ptr);
    aie::accum<accfloat, COL> scaled = aie::mul(scores, scale);
    aie::vector<bfloat16, COL> scaled_vec =
        scaled.template to_vector<bfloat16>();
    bfloat16 row_max = std::max(prev_max_logit[r], aie::reduce_max(scaled_vec));

    tmp_max_logit[r] = bfloat16(prev_max_logit[r] - row_max);
    new_max_logit[r] = row_max;

    aie::vector<bfloat16, COL> row_max_vec =
        aie::broadcast<bfloat16, COL>(row_max);
    aie::accum<accfloat, COL> shifted = aie::sub(scaled, row_max_vec);
    aie::store_v(row_ptr, shifted.template to_vector<bfloat16>());
  }

  // Pass 2: scale_exp[0..32) = exp(tmp_max_logit) via 2^(log2e * x)
  {
    aie::vector<bfloat16, COL> v = aie::load_v<COL>(&tmp_max_logit[0]);
    aie::store_v(&scale_exp[0], exp_vector(v));
  }

  // Pass 3: per-row exp, sum, and new_sum_exp update
  for (int r = 0; r < ROW; r++) {
    aie::vector<bfloat16, COL> shifted =
        aie::load_v<COL>(&attention_score[r][0]);
    aie::vector<bfloat16, COL> exp_val = exp_vector(shifted);
    aie::store_v(&attention_weight[r][0], exp_val);

    aie::accum<accfloat, COL> sum_acc;
    sum_acc.from_vector(exp_val, 0);
    float accum_exp_val = aie::reduce_add(sum_acc.template to_vector<float>());

    new_sum_exp[r] =
        bfloat16(prev_sum_exp[r] * scale_exp[r] + bfloat16(accum_exp_val));
  }
}

} // extern "C"
