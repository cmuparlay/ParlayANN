//
// Created by 付聪 on 2017/6/21.
//

#ifndef EFANNA2E_DISTANCE_H
#define EFANNA2E_DISTANCE_H

#include <math.h>
#include <x86intrin.h>

#include <algorithm>
#include <iostream>
#include <type_traits>

#include "parlay/parallel.h"
#include "parlay/primitives.h"


namespace efanna2e {

#ifdef __AVX__
static inline float hsum256_ps(__m256 v) {
  __m128 vlow = _mm256_castps256_ps128(v);
  __m128 vhigh = _mm256_extractf128_ps(v, 1);
  vlow = _mm_add_ps(vlow, vhigh);
  __m128 shuf = _mm_movehdup_ps(vlow);
  __m128 sums = _mm_add_ps(vlow, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

static inline __m256 fmadd256_ps(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(c, _mm256_mul_ps(a, b));
#endif
}
#endif

#ifdef __AVX2__
static inline int32_t hsum256_epi32(__m256i v) {
  __m128i vlow = _mm256_castsi256_si128(v);
  __m128i vhigh = _mm256_extracti128_si256(v, 1);
  vlow = _mm_add_epi32(vlow, vhigh);
  __m128i hi64 = _mm_unpackhi_epi64(vlow, vlow);
  __m128i sum64 = _mm_add_epi32(vlow, hi64);
  __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}
#endif

// atomic_sum_counter<size_t> distance_calls;

enum Metric { L2 = 0, INNER_PRODUCT = 1, FAST_L2 = 2, PQ = 3 };
class Distance {
 public:
  virtual float compare(const float *a, const float *b,
                        unsigned length) const = 0;
  virtual ~Distance() {}
};

class DistanceL2 : public Distance {
 public:
  float compare(const float *a, const float *b, unsigned size) const {
    float result = 0;

#ifdef __GNUC__
#ifdef __AVX__
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    unsigned i = 0;
    for (; i + 16 <= size; i += 16) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
      __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
      sum0 = fmadd256_ps(d0, d0, sum0);
      sum1 = fmadd256_ps(d1, d1, sum1);
    }
    for (; i + 8 <= size; i += 8) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
      sum0 = fmadd256_ps(d0, d0, sum0);
    }
    result = hsum256_ps(_mm256_add_ps(sum0, sum1));
    for (; i < size; ++i) {
      float diff = a[i] - b[i];
      result += diff * diff;
    }
    
    /*
#else
#ifdef __SSE2__
#define SSE_L2SQR(addr1, addr2, dest, tmp1, tmp2) \
        tmp1 = _mm_load_ps(addr1);\
        tmp2 = _mm_load_ps(addr2);\
        tmp1 = _mm_sub_ps(tmp1, tmp2); \
        tmp1 = _mm_mul_ps(tmp1, tmp1); \
        dest = _mm_add_ps(dest, tmp1);

__m128 sum;
__m128 l0, l1, l2, l3;
__m128 r0, r1, r2, r3;
unsigned D = (size + 3) & ~3U;
unsigned DR = D % 16;
unsigned DD = D - DR;
const float *l = a;
const float *r = b;
const float *e_l = l + DD;
const float *e_r = r + DD;
float unpack[4] __attribute__ ((aligned (16))) = {0, 0, 0, 0};

sum = _mm_load_ps(unpack);
switch (DR) {
    case 12:
    SSE_L2SQR(e_l+8, e_r+8, sum, l2, r2);
    case 8:
    SSE_L2SQR(e_l+4, e_r+4, sum, l1, r1);
    case 4:
    SSE_L2SQR(e_l, e_r, sum, l0, r0);
  default:
    break;
}
for (unsigned i = 0; i < DD; i += 16, l += 16, r += 16) {
    SSE_L2SQR(l, r, sum, l0, r0);
    SSE_L2SQR(l + 4, r + 4, sum, l1, r1);
    SSE_L2SQR(l + 8, r + 8, sum, l2, r2);
    SSE_L2SQR(l + 12, r + 12, sum, l3, r3);
}
_mm_storeu_ps(unpack, sum);
result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
*/
// normal distance
#else

    float diff0, diff1, diff2, diff3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group) {
      diff0 = a[0] - b[0];
      diff1 = a[1] - b[1];
      diff2 = a[2] - b[2];
      diff3 = a[3] - b[3];
      result += diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;
      a += 4;
      b += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last) {
      diff0 = *a++ - *b++;
      result += diff0 * diff0;
    }
// #endif
#endif
#endif

    return result;
  }
};

class DistanceInnerProduct : public Distance {
 public:
  float compare(const float *a, const float *b, unsigned size) const {
    float result = 0;
#ifdef __GNUC__
#ifdef __AVX__
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    unsigned i = 0;
    for (; i + 16 <= size; i += 16) {
      sum0 = fmadd256_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
      sum1 = fmadd256_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
    }
    for (; i + 8 <= size; i += 8) {
      sum0 = fmadd256_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
    }
    result = hsum256_ps(_mm256_add_ps(sum0, sum1));
    for (; i < size; ++i) {
      result += a[i] * b[i];
    }
/*
#else
#ifdef __SSE2__
      #define SSE_DOT(addr1, addr2, dest, tmp1, tmp2) \
          tmp1 = _mm128_loadu_ps(addr1);\
          tmp2 = _mm128_loadu_ps(addr2);\
          tmp1 = _mm128_mul_ps(tmp1, tmp2); \
          dest = _mm128_add_ps(dest, tmp1);
      __m128 sum;
      __m128 l0, l1, l2, l3;
      __m128 r0, r1, r2, r3;
      unsigned D = (size + 3) & ~3U;
      unsigned DR = D % 16;
      unsigned DD = D - DR;
      const float *l = a;
      const float *r = b;
      const float *e_l = l + DD;
      const float *e_r = r + DD;
      float unpack[4] __attribute__ ((aligned (16))) = {0, 0, 0, 0};

      sum = _mm_load_ps(unpack);
      switch (DR) {
          case 12:
          SSE_DOT(e_l+8, e_r+8, sum, l2, r2);
          case 8:
          SSE_DOT(e_l+4, e_r+4, sum, l1, r1);
          case 4:
          SSE_DOT(e_l, e_r, sum, l0, r0);
        default:
          break;
      }
      for (unsigned i = 0; i < DD; i += 16, l += 16, r += 16) {
          SSE_DOT(l, r, sum, l0, r0);
          SSE_DOT(l + 4, r + 4, sum, l1, r1);
          SSE_DOT(l + 8, r + 8, sum, l2, r2);
          SSE_DOT(l + 12, r + 12, sum, l3, r3);
      }
      _mm_storeu_ps(unpack, sum);
      result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
*/
#else

    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group) {
      dot0 = a[0] * b[0];
      dot1 = a[1] * b[1];
      dot2 = a[2] * b[2];
      dot3 = a[3] * b[3];
      result += dot0 + dot1 + dot2 + dot3;
      a += 4;
      b += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last) {
      result += *a++ * *b++;
    }
// #endif
#endif
#endif
    return result;
  }
};
class DistanceFastL2 : public DistanceInnerProduct {
 public:
  float norm(const float *a, unsigned size) const {
    float result = 0;
#ifdef __GNUC__
#ifdef __AVX__
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    unsigned i = 0;
    for (; i + 16 <= size; i += 16) {
      __m256 v0 = _mm256_loadu_ps(a + i);
      __m256 v1 = _mm256_loadu_ps(a + i + 8);
      sum0 = fmadd256_ps(v0, v0, sum0);
      sum1 = fmadd256_ps(v1, v1, sum1);
    }
    for (; i + 8 <= size; i += 8) {
      __m256 v0 = _mm256_loadu_ps(a + i);
      sum0 = fmadd256_ps(v0, v0, sum0);
    }
    result = hsum256_ps(_mm256_add_ps(sum0, sum1));
    for (; i < size; ++i) {
      result += a[i] * a[i];
    }
/*
#else
#ifdef __SSE2__
#define SSE_L2NORM(addr, dest, tmp) \
    tmp = _mm128_loadu_ps(addr); \
    tmp = _mm128_mul_ps(tmp, tmp); \
    dest = _mm128_add_ps(dest, tmp);

    __m128 sum;
    __m128 l0, l1, l2, l3;
    unsigned D = (size + 3) & ~3U;
    unsigned DR = D % 16;
    unsigned DD = D - DR;
    const float *l = a;
    const float *e_l = l + DD;
    float unpack[4] __attribute__ ((aligned (16))) = {0, 0, 0, 0};

    sum = _mm_load_ps(unpack);
    switch (DR) {
        case 12:
        SSE_L2NORM(e_l+8, sum, l2);
        case 8:
        SSE_L2NORM(e_l+4, sum, l1);
        case 4:
        SSE_L2NORM(e_l, sum, l0);
      default:
        break;
    }
    for (unsigned i = 0; i < DD; i += 16, l += 16) {
        SSE_L2NORM(l, sum, l0);
        SSE_L2NORM(l + 4, sum, l1);
        SSE_L2NORM(l + 8, sum, l2);
        SSE_L2NORM(l + 12, sum, l3);
    }
    _mm_storeu_ps(unpack, sum);
    result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
*/
#else
    float dot0, dot1, dot2, dot3;
    const float *last = a + size;
    const float *unroll_group = last - 3;

    /* Process 4 items with each loop for efficiency. */
    while (a < unroll_group) {
      dot0 = a[0] * a[0];
      dot1 = a[1] * a[1];
      dot2 = a[2] * a[2];
      dot3 = a[3] * a[3];
      result += dot0 + dot1 + dot2 + dot3;
      a += 4;
    }
    /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
    while (a < last) {
      result += (*a) * (*a);
      a++;
    }
// #endif
#endif
#endif
    return result;
  }
  using DistanceInnerProduct::compare;
  float compare(const float *a, const float *b, float norm,
                unsigned size) const {  // not implement
    float result = -2 * DistanceInnerProduct::compare(a, b, size);
    result += norm;
    return result;
  }
};
}  // namespace efanna2e



#endif  // EFANNA2E_DISTANCE_H
