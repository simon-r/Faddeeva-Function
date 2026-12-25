/* Copyright (C) 2026 Simone Riva
 *
 * This file is part of Faddeeva-Function.
 *
 * This library is free software; you can redistribute it and/or modify it under
 * the terms of the GNU Lesser General Public License version 2.1, as published
 * by the Free Software Foundation.
 *
 * This library is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 * FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
 * details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with this library; if not, see <https://www.gnu.org/licenses/>.
 *
 * SPDX-License-Identifier: LGPL-2.1-only
 */

/* Internal parameters and kernels shared by fad_any_z.c and fad_fixed_y.c. Not part of the
 * public interface; may change without notice. */
#ifndef FADDEEVA_C99_INTERNAL_H
#define FADDEEVA_C99_INTERNAL_H

/* Compiler flags: the kernels give the same accuracy with and without -ffast-math (also
 * -Ofast, -funsafe-math-optimizations, -fassociative-math, -ffinite-math-only, clang
 * -ffp-model=fast; checked with the compilers listed in the README). fad_compiler.h asks the
 * compiler for IEEE arithmetic in these files; the constructions below keep the results right
 * also where the compiler ignores it, or with FAD_NO_PRAGMAS. They are active in the builds that
 * declare fast-math:
 *   - the shifter (t + 1.5*2^52) - 1.5*2^52, which rounds t to an integer (exp, sincos and
 *     trapezoidal kernels), the Cody-Waite reductions and the exact low parts (Dekker
 *     products, two_sum): with reassociation a compiler simplifies them (to t, to 0, or
 *     loses the exact first step). The value that must not be simplified goes through
 *     the value barrier fad_keep (below): nothing (GCC without fast-math), clang's
 *     __arithmetic_fence (clang without __FAST_MATH__: no instruction), or an XOR with an
 *     opaque zero (GCC and clang with fast-math, other compilers); the values are the
 *     same bit for bit as without it;
 *   - tests for inf and NaN (x != x, isinf, !(x < c)), which -ffinite-math-only folds:
 *     with that flag (FAD_BIT_TESTS, below) they are integer tests on the bits
 *     (fad_isnan_bits, fad_nonfinite_bits, fad_nan_bit63); the rare paths for non-finite
 *     inputs always test the bits;
 *   - the sign of zero where the code fixes it (Im w(+-0 + iy) = +-0 for |z| < 1 and for
 *     non-finite inputs), lost with -fno-signed-zeros: set from the bits.
 * Flush-to-zero and denormals-are-zero (linking with -ffast-math on x86): results that
 * would be subnormal become 0, as everywhere in such a program; the wings scale without
 * a subnormal reciprocal (no NaN for |z| near DBL_MAX).
 * Rounding: round-to-nearest is assumed. In the other modes the shifter and the exact products
 * are wrong (fad_selftest reports it). x87 extended precision is not supported (fad_compiler.h).
 * FAD_NO_FLAG_CHECK (the compile-time check of the previous versions) is accepted and has
 * no effect. */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "fad_coeffs.h"
#include "fad_compiler.h" /* FAD_FAST_MATH_DECLARED; already included first by the .c files */
#include "fad_config.h"

/* IEEE bits of a double and back (memcpy: no aliasing issue, a register move) */
FAD_INLINE uint64_t
fad_as_u64(const double d) {
  uint64_t i;
  memcpy(&i, &d, sizeof(i));
  return i;
}
FAD_INLINE double
fad_as_f64(const uint64_t i) {
  double d;
  memcpy(&d, &i, sizeof(d));
  return d;
}

/* opaque zero: 0, but the compiler cannot know it (empty asm statement, or a volatile read
 * without extensions); fad_opaque(v): v through it, for the few values that must never be
 * folded, whatever the barrier kind (NaN from inf - inf with -ffinite-math-only; not in
 * the kernels) */
#if !defined(FAD_NO_EXTENSIONS) && (defined(__GNUC__) || defined(__clang__))
FAD_INLINE uint64_t
fad_opaque_zero_x(void) {
  uint64_t z = 0;
  __asm__("" : "+r"(z));
  return z;
}
#else
static const volatile uint64_t fad_volatile_zero = 0;
FAD_INLINE uint64_t
fad_opaque_zero_x(void) {
  return fad_volatile_zero;
}
#endif
FAD_INLINE double
fad_opaque(const double v) {
  return fad_as_f64(fad_as_u64(v) ^ fad_opaque_zero_x());
}

/* fad_arg(v): an argument or a result passed by value that may be inf or NaN. With
 * -ffinite-math-only clang tells its optimizer that no double passed or returned by value is inf or
 * NaN (nofpclass, whatever the pragmas say), and folds also the tests on the bits (clang 23): v is
 * hidden behind the opaque zero. Nothing with the normal flags and with GCC. */
#if defined(__clang__) && FAD_FAST_MATH_DECLARED
#define fad_arg(v) fad_opaque(v)
#else
#define fad_arg(v) (v)
#endif

#define FAD_EXP_BITS UINT64_C(0x7FF0000000000000)
#define FAD_SIGN_BIT UINT64_C(0x8000000000000000)
/* inf or NaN / NaN, from the exponent bits: valid also with -ffinite-math-only */
FAD_INLINE int
fad_nonfinite_bits(const double v) {
  return (fad_as_u64(fad_arg(v)) & FAD_EXP_BITS) == FAD_EXP_BITS;
}
FAD_INLINE int
fad_isnan_bits(const double v) {
  return (fad_as_u64(fad_arg(v)) & ~FAD_SIGN_BIT) > FAD_EXP_BITS;
}
/* bit 63 set iff v is NaN (only adds and ands: vectorizable also on SSE2) */
FAD_INLINE uint64_t
fad_nan_bit63(const double v) {
  return (fad_as_u64(v) & ~FAD_SIGN_BIT) + UINT64_C(0x000FFFFFFFFFFFFF);
}
/* +-0 with the sign of v, from the bits */
FAD_INLINE double
fad_signed_zero(const double v) {
  return fad_as_f64(fad_as_u64(v) & FAD_SIGN_BIT);
}
/* bit 63 set iff v = +-0: with u = the bits of v << 1, ~u & (u - 1) has bit 63 only for
 * u = 0 (no 64-bit compare, which does not vectorize on SSE2) */
FAD_INLINE uint64_t
fad_zero_bit63(const double v) {
  const uint64_t u = fad_as_u64(v) << 1;
  return ~u & (u - 1u);
}
/* Im w(+-0 + iy) = +-0, the sign of x, for every y (the convention of the MIT package:
 * w(iy) = erfcx(y) is real). The kernels give Im = 0 there, but not always with the sign
 * of x (reflection, series): the array paths note whether some x is +-0 (bit 63 of an
 * OR of fad_zero_bit63) and then set Im from the bits of x, also with -fno-signed-zeros */
FAD_INLINE void
fad_zero_x_im(const double *x, const size_t n, double *wi) {
  size_t l;
  for (l = 0; l < n; l++)
    if ((fad_as_u64(x[l]) << 1) == 0)
      wi[l] = fad_signed_zero(x[l]);
}

/* FAD_BIT_TESTS: 1 where the compiler may assume no inf/NaN (-ffinite-math-only, also in
 * -ffast-math: GCC and clang define __FINITE_MATH_ONLY__ to 1) and then folds the floating
 * point comparisons that detect them: the hot paths (classification, E, fixed_y order
 * check) test the bits instead. 0 with GCC/clang without that flag: the original
 * comparisons, which cost less (the bit tests cost 3-10% in the wings with the normal
 * flags). Other compilers: 1. The rare paths (non-finite inputs) always use the bits. */
#ifndef FAD_BIT_TESTS
#if (defined(__GNUC__) || defined(__clang__)) && defined(__FINITE_MATH_ONLY__)
#if __FINITE_MATH_ONLY__ || FAD_FAST_MATH_DECLARED
#define FAD_BIT_TESTS 1
#else
#define FAD_BIT_TESTS 0
#endif
#else
#define FAD_BIT_TESTS 1
#endif
#endif

/* FAD_ZERO_SIGN_ONE: 1 = the single-value call sets Im w(+-0 + iy) = +-0 (|z| < 1) from the
 * bits, for -fno-signed-zeros. It costs ~10% of the single-value call in the disk, so it is
 * on only where fast-math is known (__FAST_MATH__, or GCC's __ASSOCIATIVE_MATH__, which
 * implies -fno-signed-zeros) and with other compilers. Not detected: -fno-signed-zeros
 * alone, and clang -funsafe-math-optimizations or -ffast-math -fno-finite-math-only (no
 * macro). The arrays (p_mac) always set it: there it costs nothing measurable. */
#ifndef FAD_ZERO_SIGN_ONE
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__FAST_MATH__) && !defined(__ASSOCIATIVE_MATH__) && \
    !FAD_FAST_MATH_DECLARED
#define FAD_ZERO_SIGN_ONE 0
#else
#define FAD_ZERO_SIGN_ONE 1
#endif
#endif

/* value barrier fad_keep(v, zm): v unchanged, but the compiler may not reassociate or
 * simplify the expression of v together with the expressions that use the result. Kinds:
 *   - FENCE: clang (also icx) without __FAST_MATH__: __arithmetic_fence, no instruction
 *     (clang emits nothing when it does not reassociate). Where it reassociates, clang 18
 *     does not vectorize a loop that contains the fence (trapezoidal region 13 -> 63 ns
 *     per value with -ffast-math, AVX-512), so with __FAST_MATH__ (-ffast-math, -Ofast,
 *     -ffp-model=fast) clang gets XOR. clang also reassociates without that macro
 *     (-funsafe-math-optimizations, -ffast-math -fno-finite-math-only, -fassociative-math
 *     -fno-signed-zeros -fno-trapping-math): there the fence keeps the results right but
 *     the loops scalar; -DFAD_VALUE_BARRIER=1 gives XOR;
 *   - XOR: the bits of v XOR an opaque zero zm, which the compiler cannot know is 0 (empty
 *     asm statement on GCC-compatible compilers, a volatile read with FAD_NO_EXTENSIONS or
 *     elsewhere; also clang on the targets without the fence). One integer instruction per
 *     barrier (measured with -ffast-math, GCC 13 and 16: +15% in the trapezoidal region of the
 *     arrays). Scalar code has a form of its own, fad_keep_scalar below (+6-10% there for the single
 *     values). zm is read once per call, outside the loops (fad_opaque_zero), and passed down to
 *     the inlined helpers;
 *   - NONE: GCC >= 12 without fast-math. GCC 12 and later define __ASSOCIATIVE_MATH__
 *     exactly when they reassociate (-fassociative-math with -fno-signed-zeros
 *     -fno-trapping-math, so also -ffast-math, -Ofast, -funsafe-math-optimizations; GCC 9-11
 *     do not define it and get XOR); without it the barriers are not needed and the code
 *     is the same as without them.
 * GCC's __builtin_assoc_barrier is not used: in vectorized loops GCC 13 drops it (checked:
 * exp, sincos and the trapezoidal kernel are wrong again with -ffast-math).
 * FAD_VALUE_BARRIER=0 (no barriers: only for flags that do not reassociate) or 1 (XOR
 * barriers) overrides the choice. */
#if defined(FAD_VALUE_BARRIER)
#if FAD_VALUE_BARRIER
#define FAD_BARRIER_XOR 1
#else
#define FAD_BARRIER_NONE 1
#endif
#elif defined(FAD_HAS_FENCE) && !defined(__FAST_MATH__)
#define FAD_BARRIER_FENCE 1
#elif defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER) && \
    __GNUC__ >= 12 && !defined(__ASSOCIATIVE_MATH__) && !FAD_FAST_MATH_DECLARED
#define FAD_BARRIER_NONE 1
#else
#define FAD_BARRIER_XOR 1
#endif

/* zm: read once per call, outside the loops; fad_keep(v, zm): the barrier */
#if defined(FAD_BARRIER_XOR)
FAD_INLINE uint64_t
fad_opaque_zero(void) {
  return fad_opaque_zero_x();
}
FAD_INLINE double
fad_keep(const double v, const uint64_t zm) {
  return fad_as_f64(fad_as_u64(v) ^ zm);
}
#else
FAD_INLINE uint64_t
fad_opaque_zero(void) {
  return 0;
}
FAD_INLINE double
fad_keep(const double v, const uint64_t zm) {
  (void)zm;
#if defined(FAD_BARRIER_FENCE)
  return __arithmetic_fence(v);
#else
  return v;
#endif
}
#endif

/* the same barrier for scalar code (the single-value functions). There the XOR takes the value to
 * an integer register and back, ~3 cycles on the critical path; an empty asm statement that claims
 * to modify the value leaves it in its floating point register ("x" on x86, "w" on ARM). Not in
 * loops to be vectorized: it would keep them scalar */
#if defined(FAD_BARRIER_XOR) && !defined(FAD_NO_EXTENSIONS) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__aarch64__))
FAD_INLINE double
fad_keep_scalar(const double v, const uint64_t zm) {
  double r = v;
  (void)zm;
#if defined(__x86_64__)
  __asm__("" : "+x"(r));
#else
  __asm__("" : "+w"(r));
#endif
  return r;
}
#else
#define fad_keep_scalar(v, zm) fad_keep((v), (zm))
#endif

#ifndef FAD_TRAP_N
#define FAD_TRAP_N 13 /* trapezoidal rule with N + 1 nodes (11..14) */
#endif
#ifndef FAD_TRAP_YMAX
#define FAD_TRAP_YMAX 1.0 /* |z| < R: trapezoidal rule for |Im z| below this, Weideman above */
#endif
#ifndef FAD_MAC_R2
#define FAD_MAC_R2 1.0 /* |z|^2 below which the Maclaurin series is used */
#endif
#ifndef FAD_MAC_N
#define FAD_MAC_N 40 /* Maclaurin terms (multiple of 4, <= FAD_MAC_NMAX) */
#endif
/* trapezoidal rule: nodes per shared division, 4 (1 division every 4 nodes) or 1.
 * Measured on Sapphire Rapids (GCC 13): 4 is 5-8% faster with AVX-512, 1 is 2-5% faster
 * with AVX2 or SSE2; not measured on ARM, where the default is 4. */
#ifndef FAD_TRAP_DIVGROUP
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && !defined(__AVX512F__)
#define FAD_TRAP_DIVGROUP 1
#else
#define FAD_TRAP_DIVGROUP 4
#endif
#endif
#define FAD_RADIUS FAD_THRESHOLD /* wings: |z| >= R */
#define FAD_Y_AXIS 0.1           /* wings: Stokes term E = exp(-z^2) added below this |Im z| */

/* Blocked Goertzel recurrence over LANES lanes, u0 = t u1 - q u2 + c_k for the NT coefficients of
 * TAB (highest degree first); the caller declares t, q, u1, u2 arrays, VL (block size) and m8
 * (lanes in use rounded up to 8). FAD_GOERTZEL4, FAD_GOERTZEL8: the same operations, four or eight
 * steps per pass over the lanes: u1 and u2 stay in registers between the steps instead of going
 * through memory at each one. Full blocks have a trip count known to the compiler.
 * FAD_GOERTZEL_BLOCK (FAD_GOERTZEL_BLOCK4: series with more terms) chooses the fastest form
 * measured for the compiler and the target. */
#define FAD_GOERTZEL(TAB, NT, LANES)                                             \
  do {                                                                           \
    unsigned int k_;                                                             \
    size_t       l_;                                                             \
    for (k_ = 0; k_ < (NT); k_++) {                                              \
      const double ck_ = (TAB)[k_];                                              \
      for (l_ = 0; l_ < (LANES); l_++) {                                         \
        const double u0_ = FAD_FMA(t[l_], u1[l_], FAD_FMA(-q[l_], u2[l_], ck_)); \
        u2[l_]           = u1[l_];                                               \
        u1[l_]           = u0_;                                                  \
      }                                                                          \
    }                                                                            \
  } while (0)
#define FAD_GOERTZEL_STEP_(a, b, ck) FAD_FMA(t[l_], (a), FAD_FMA(-q[l_], (b), (ck)))
#define FAD_GOERTZEL4(TAB, NT, LANES)                                                                        \
  do {                                                                                                       \
    unsigned int k_;                                                                                         \
    size_t       l_;                                                                                         \
    for (k_ = 0; k_ + 4 <= (NT); k_ += 4) {                                                                  \
      const double c0_ = (TAB)[k_], c1_ = (TAB)[k_ + 1], c2_ = (TAB)[k_ + 2], c3_ = (TAB)[k_ + 3];           \
      for (l_ = 0; l_ < (LANES); l_++) {                                                                     \
        const double a_ = FAD_GOERTZEL_STEP_(u1[l_], u2[l_], c0_), b_ = FAD_GOERTZEL_STEP_(a_, u1[l_], c1_); \
        const double c_ = FAD_GOERTZEL_STEP_(b_, a_, c2_), d_ = FAD_GOERTZEL_STEP_(c_, b_, c3_);             \
        u2[l_] = c_;                                                                                         \
        u1[l_] = d_;                                                                                         \
      }                                                                                                      \
    }                                                                                                        \
    for (; k_ < (NT); k_++) {                                                                                \
      const double ck_ = (TAB)[k_];                                                                          \
      for (l_ = 0; l_ < (LANES); l_++) {                                                                     \
        const double u0_ = FAD_GOERTZEL_STEP_(u1[l_], u2[l_], ck_);                                          \
        u2[l_]           = u1[l_];                                                                           \
        u1[l_]           = u0_;                                                                              \
      }                                                                                                      \
    }                                                                                                        \
  } while (0)
#define FAD_GOERTZEL8(TAB, NT, LANES)                                                                        \
  do {                                                                                                       \
    const unsigned int n8_ = (NT) & ~7u;                                                                     \
    unsigned int       j_;                                                                                   \
    size_t             l_;                                                                                   \
    for (j_ = 0; j_ < n8_; j_ += 8) {                                                                        \
      const double c0_ = (TAB)[j_], c1_ = (TAB)[j_ + 1], c2_ = (TAB)[j_ + 2], c3_ = (TAB)[j_ + 3];           \
      const double c4_ = (TAB)[j_ + 4], c5_ = (TAB)[j_ + 5], c6_ = (TAB)[j_ + 6], c7_ = (TAB)[j_ + 7];       \
      for (l_ = 0; l_ < (LANES); l_++) {                                                                     \
        const double a_ = FAD_GOERTZEL_STEP_(u1[l_], u2[l_], c0_), b_ = FAD_GOERTZEL_STEP_(a_, u1[l_], c1_); \
        const double c_ = FAD_GOERTZEL_STEP_(b_, a_, c2_), d_ = FAD_GOERTZEL_STEP_(c_, b_, c3_);             \
        const double e_ = FAD_GOERTZEL_STEP_(d_, c_, c4_), f_ = FAD_GOERTZEL_STEP_(e_, d_, c5_);             \
        const double g_ = FAD_GOERTZEL_STEP_(f_, e_, c6_), h_ = FAD_GOERTZEL_STEP_(g_, f_, c7_);             \
        u2[l_] = g_;                                                                                         \
        u1[l_] = h_;                                                                                         \
      }                                                                                                      \
    }                                                                                                        \
    if ((NT) > n8_)                                                                                          \
      FAD_GOERTZEL4((TAB) + n8_, (NT) - n8_, LANES);                                                         \
  } while (0)
/* partial blocks, up to 2.5 times faster than with one step per pass; m8 = 8 apart, so that the
 * compiler knows the trip count */
#if FAD_HAVE_FMA
#define FAD_GOERTZEL_PART(TAB, NT) \
  do {                             \
    if (m8 == 8)                   \
      FAD_GOERTZEL8(TAB, NT, 8);   \
    else                           \
      FAD_GOERTZEL8(TAB, NT, m8);  \
  } while (0)
#else
#define FAD_GOERTZEL_PART(TAB, NT) \
  do {                             \
    if (m8 == 8)                   \
      FAD_GOERTZEL4(TAB, NT, 8);   \
    else                           \
      FAD_GOERTZEL(TAB, NT, m8);   \
  } while (0)
#endif
/* full blocks, FAD_GOERTZEL_BLOCK: one step per pass, eight with 256-bit or 128-bit vectors and
 * FMA; FAD_GOERTZEL_BLOCK4 (more terms): four. One step for all with GCC 15 and later, which keeps
 * u1 and u2 in registers by itself, and is slower on the longer loop bodies (GCC 15 on AVX2: 1.9
 * times) */
#if defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_COMPILER) && __GNUC__ >= 15
#define FAD_GOERTZEL_FULL(TAB, NT) FAD_GOERTZEL(TAB, NT, (size_t)VL)
#define FAD_GOERTZEL_FULL4(TAB, NT) FAD_GOERTZEL(TAB, NT, (size_t)VL)
#else
#if FAD_HAVE_FMA && FAD_LANES == 4
#define FAD_GOERTZEL_FULL(TAB, NT) FAD_GOERTZEL8(TAB, NT, (size_t)VL)
#else
#define FAD_GOERTZEL_FULL(TAB, NT) FAD_GOERTZEL(TAB, NT, (size_t)VL)
#endif
#define FAD_GOERTZEL_FULL4(TAB, NT) FAD_GOERTZEL4(TAB, NT, (size_t)VL)
#endif
#define FAD_GOERTZEL_BLOCK(TAB, NT) \
  do {                              \
    if (m8 == (size_t)VL)           \
      FAD_GOERTZEL_FULL(TAB, NT);   \
    else                            \
      FAD_GOERTZEL_PART(TAB, NT);   \
  } while (0)
#define FAD_GOERTZEL_BLOCK4(TAB, NT) \
  do {                               \
    if (m8 == (size_t)VL)            \
      FAD_GOERTZEL_FULL4(TAB, NT);   \
    else                             \
      FAD_GOERTZEL_PART(TAB, NT);    \
  } while (0)

#ifdef __cplusplus
extern "C" {
#endif

/* exp(-2 pi |y| / h), the modulus of q in the trapezoidal rule */
double
fad_internal_trap_eq(const double y);
/* trapezoidal rule at fixed y >= 0 (eq from fad_internal_trap_eq), 1 <= |z| < R */
void
fad_internal_trap_y(const double *x, const double y, const double eq, const size_t n, double *wr, double *wi);
/* same, Re w only */
void
fad_internal_trap_y_re(const double *x, const double y, const double eq, const size_t n, double *wr);
/* fast variant, 1 <= |z| < R, 0 <= y < FAD_Y_AXIS: Weideman on the real axis + Taylor + E */
void
fad_internal_taylor_y(const double *x, const double y, const size_t n, double *wr, double *wi);
/* Maclaurin series at fixed y, |z| < 1 */
void
fad_internal_mac_y(const double *x, const double y, const size_t n, double *wr, double *wi);
/* wr + i wi += exp(-z^2), z = x + iy (wr, wi are input and output) */
void
fad_internal_add_E(const double *x, const double y, const size_t n, double *wr, double *wi);
/* selection of the points whose 64-bit code has bit c set, for the classes c < 5 with bit c
 * set in used; code[] must be zero past n up to a multiple of 8, n <= FAD_SEL_MAX.
 * Portable: index lists; x86 AVX-512 / AVX2: 8-lane masks (compress / expand). pack copies
 * the selected src[] to dst[0 .. count) (dst needs 8 spare slots), unpack the reverse
 * (src needs 8 readable spare slots); src of pack and dst of unpack may be user arrays of
 * length n (only selected lanes are read or written). */
#define FAD_SEL_NCLASS 5
#define FAD_SEL_MAX 512
typedef struct {
  size_t        count, ngroups;
  unsigned int  idx[FAD_SEL_MAX + 8];
  unsigned char mk[FAD_SEL_MAX / 8];
} fad_selection;
void
fad_internal_sel_build(const uint64_t *code, const size_t n, const uint64_t used, fad_selection *s);
void
fad_internal_sel_pack(const fad_selection *s, const double *src, double *dst);
void
fad_internal_sel_unpack(const fad_selection *s, const double *src, double *dst);
/* nonzero when |exp(-z^2)| < 2^-60 times both components of w (wings, |z| >= R) */
int
fad_internal_E_negligible(const double x, const double y);

#ifdef __cplusplus
}
#endif

#endif
