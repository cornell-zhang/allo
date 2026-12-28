/*
 * Copyright Allo authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <aie_api/aie.hpp>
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

// Pair columns 16, 8, 4, 2 and 1 apart, just like a single-row reduction.
// Four independent results occupy lanes 0..3. The final two folds duplicate
// them to fill the vector.
template <typename Op>
static inline auto reduce_four_rows(const aie::vector<bfloat16, 32> (&rows)[4],
                                    Op op) {
  auto fold = [=](auto a, auto b, int n) {
    auto [lo, hi] = aie::interleave_unzip(a, b, n);
    return op(lo, hi);
  };
  auto a = fold(rows[0], rows[1], 16);
  auto b = fold(rows[2], rows[3], 16);
  auto x = fold(a, b, 8);
  auto y = fold(x.template extract<16>(0), x.template extract<16>(1), 4);
  y = fold(y, y, 2);
  return fold(y, y, 1).template extract<8>(0);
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

  alignas(aie::vector_decl_align) bfloat16 maxima[ROW];
  alignas(aie::vector_decl_align) float row_sum[ROW];

  for (int r = 0; r < ROW; r += 4) {
    aie::vector<bfloat16, COL> scores[4], weights[4];
    aie::accum<accfloat, COL> scaled[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      scaled[i] = aie::mul(aie::load_v<COL>(attention_score[r + i]), scale);
      scores[i] = scaled[i].to_vector<bfloat16>();
    }
    auto local =
        reduce_four_rows(scores, [](auto a, auto b) { return aie::max(a, b); });
    auto prev = aie::shuffle_down(aie::load_v<ROW>(prev_max_logit), r);
    auto row_max = aie::max(local, prev.extract<8>(0));

#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      maxima[r + i] = row_max[i];
      auto shifted =
          aie::sub(scaled[i], aie::broadcast<bfloat16, COL>(row_max[i]));
      weights[i] = exp_vector(shifted.to_vector<bfloat16>());
      aie::store_v(attention_weight[r + i], weights[i]);
    }
    auto sums = reduce_four_rows(weights, [](auto a, auto b) {
      return aie::add(aie::accum<accfloat, a.size()>(a), b)
          .template to_vector<float>();
    });
    aie::store_v(row_sum + r, sums.extract<4>(0));
  }

  // The caller updates both states in place. Load them before either store.
  auto max_vec = aie::load_v<ROW>(maxima);
  auto delta = aie::sub(aie::load_v<ROW>(prev_max_logit), max_vec);
  auto correction = exp_vector(delta);
  auto sum = aie::mul(aie::load_v<ROW>(prev_sum_exp), correction);
  sum = aie::add(sum, aie::accum<accfloat, ROW>(aie::load_v<ROW>(row_sum))
                          .to_vector<bfloat16>());
  aie::store_v(new_max_logit, max_vec);
  aie::store_v(scale_exp, correction);
  aie::store_v(new_sum_exp, sum.to_vector<bfloat16>());
}

} // extern "C"
