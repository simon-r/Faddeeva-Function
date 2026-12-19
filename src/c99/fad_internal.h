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

/* Floating point reassociation is refused: the kernels rely on IEEE rounding in the order
 * written, and with -fassociative-math the results are wrong (relative errors of order 1
 * and more). Two constructions break:
 *   - the shifter (t + 1.5*2^52) - 1.5*2^52, which rounds t to an integer (exp, sincos and
 *     trapezoidal kernels): the compiler simplifies it to t;
 *   - the exact low parts (Dekker products, two_sum): the compiler simplifies them to 0.
 * The other parts of -ffast-math are allowed (-ffast-math -fno-associative-math, see the
 * README for what they cost).
 * GCC defines __ASSOCIATIVE_MATH__ exactly when it reassociates; __FAST_MATH__ stays defined
 * with -ffast-math -fno-associative-math, so it is not used for GCC. Clang has no macro for
 * reassociation and defines __FAST_MATH__ only for the complete -ffast-math: other flags
 * that reassociate are not detected (list in the README; `make test` finds them).
 * The check is here and not in fad_config.h because cpp/faddeeva_fixed_y.h includes that
 * file: code that only calls the functions may be compiled with any flag.
 * -DFAD_NO_FLAG_CHECK removes the check, for compilers where the detection is wrong. */
#if !defined(FAD_NO_FLAG_CHECK)
#if defined(__ASSOCIATIVE_MATH__) || (defined(__clang__) && defined(__FAST_MATH__)) || defined(_M_FP_FAST)
#error "fad_*.c: floating point reassociation (-ffast-math, -Ofast, -funsafe-math-optimizations, -fassociative-math, MSVC /fp:fast) gives wrong results; -ffast-math -fno-associative-math is allowed (see README)"
#endif
#endif

#include <stddef.h>
#include <stdint.h>

#include "fad_coeffs.h"
#include "fad_config.h"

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

/* Blocked Goertzel recurrence over LANES lanes, u0 = t u1 - q u2 + c_k for the NT
 * coefficients of TAB (highest degree first); the caller declares t, q, u1, u2 arrays,
 * VL (block size) and m8 (lanes in use rounded up to 8). Full blocks get a compile-time
 * trip count, partial blocks run over m8 lanes only. */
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
#define FAD_GOERTZEL_BLOCK(TAB, NT)      \
  do {                                   \
    if (m8 == (size_t)VL)                \
      FAD_GOERTZEL(TAB, NT, (size_t)VL); \
    else                                 \
      FAD_GOERTZEL(TAB, NT, m8);         \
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
