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

/* Pure C99 Faddeeva function w(z) for arbitrary complex z. See fad_any_z.h for the interface.
 * No intrinsics, no target-specific code: see fad_config.h for the portability notes.
 * The file is also valid C++ (FAD_RESTRICT instead of restrict).
 *
 * Regions, on z' = z (Im z >= 0) or -z (Im z < 0), z' = a' + i b, b >= 0:
 *   wings |z'| >= R       : Laplace asymptotic series (scaled 1/z), + E = exp(-z^2) for b < 0.1
 *                           (Stokes term) unless E is negligible;
 *   |z| < 1               : Maclaurin series sum (iz)^n / Gamma(n/2 + 1), on z itself (no
 *                           reflection: the series is entire and has no cancellation there);
 *   core, b >= YMAX       : Weideman (1994), blocked Goertzel recurrence;
 *   core, elsewhere       : modified trapezoidal / midpoint rule (Al Azah & Chandler-Wilde 2021),
 *                           where Re w is a sum of positive terms (no cancellation near the axis);
 *                           fast variant (fad_any_z_eval_fast): YMAX = 0.1 and, below, Weideman on
 *                           the real axis + Taylor in ib + E (the 11/12 method);
 *   Im z < 0              : w(z) = 2E - w(-z) (wings, Weideman; inside the trapezoidal kernel).
 * Arrays: each chunk is classified (one 64-bit code per point). A chunk of one class, and one in
 * the wings, is evaluated in place; otherwise the points are moved once, sorted by class, to work
 * arrays, evaluated and moved back. The kernels are loops over the points that the compilers
 * vectorize. The value of a point does not depend on its position in the array, on n or on the
 * other points; with GCC 15 and later, and with GCC on NEON, the last bits can: in a*b + c*d the
 * scalar code of the last points fuses the other product. */
#include "fad_compiler.h" /* first */

#include "fad_any_z.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "fad_coeffs.h"
#include "fad_config.h"
#include "fad_internal.h"
#include "fad_lanes.h"
#include "fad_trap_coeffs.h"
#include "fad_two_over_pi.h"
#if defined(FAD_SEL_AVX512) || defined(FAD_SEL_AVX2)
#include <immintrin.h>
#endif

/* ------------------------------------------------------------ parameters ---- */

#define FAD_TCAT_(a, b, c) a##b##c
#define FAD_TCAT(a, b, c) FAD_TCAT_(a, b, c)
#define FAD_TN (FAD_TRAP_N + 1) /* number of nodes */
#define FAD_TH FAD_TCAT(FAD_T, FAD_TRAP_N, _H)
#define FAD_TINVH_HI FAD_TCAT(FAD_T, FAD_TRAP_N, _INVH_HI)
#define FAD_TINVH_LO FAD_TCAT(FAD_T, FAD_TRAP_N, _INVH_LO)
#define FAD_T2H_PI FAD_TCAT(FAD_T, FAD_TRAP_N, _2H_PI)
#define FAD_T2PI_H FAD_TCAT(FAD_T, FAD_TRAP_N, _2PI_H)
#define FAD_TV FAD_TCAT(fad_t, FAD_TRAP_N, _V) /* nodes and weights, one vector per value (arrays) */
#define FAD_TX FAD_TCAT(fad_t, FAD_TRAP_N, _X)
#define FAD_TNP FAD_TCAT(FAD_T, FAD_TRAP_N, _NP) /* nodes padded to 4k (single value) */
#define FAD_TP2 FAD_TCAT(fad_t, FAD_TRAP_N, _P2)
#define FAD_TPC FAD_TCAT(fad_t, FAD_TRAP_N, _PC)

#define FAD_INV_SQRT_PI 0.5641895835477562869480794515607725858
#define FAD_TWO_SQRT_PI 1.1283791670955125738961589031215451717 /* 2/sqrt(pi) */
#define FAD_TWO_PI 6.2831853071795864769252867665590057684
#define FAD_CHUNK 512

/* the vectorized E = exp(-z^2) (p_E) is used for |z|^2 up to this value; beyond (possible only
 * for Im z < 0: elsewhere E is negligible there) efix_special. The low parts of x^2, y^2 and
 * 2xy, at most u |z|^2 each, enter p_E to first order, so that their squares must stay below u;
 * without FMA the bound also keeps the error of the reduction of 2xy (2e-21 k) below u */
#if FAD_HAVE_FMA
#define FAD_E_R2MAX 16777216.0 /* 2^24: |z| <= 4096 */
#else
#define FAD_E_R2MAX 65536.0 /* |z| <= 256 */
#endif
#define FAD_E_EXMAX 709.0    /* y^2 - x^2 above this: 2 |E| can overflow */
#define FAD_E_R2IN 690.0     /* |z|^2 up to this: e^(y^2 - x^2) and its factor 2^k are normal numbers */
#define FAD_X_TINY 0x1p-1000 /* below this 2xy can be subnormal, with few significant bits */

/* wings: for FAD_Y_STOKES <= |Im z| < FAD_Y_AXIS, E < 2^-60 times both components of w: no E term */
#define FAD_Y_STOKES 0x1p-24
#define FAD_MAC_TAB (fad_mac_C + (FAD_MAC_NMAX - FAD_MAC_N))

FAD_STATIC_ASSERT(FAD_CHUNK % 8 == 0 && FAD_CHUNK <= FAD_SEL_MAX, chunk_size);
FAD_STATIC_ASSERT(FAD_LANES == 4 || FAD_LANES == 8, lanes_per_vector);
/* work arrays: a chunk, every segment padded to a multiple of 8, and 8 more */
#define FAD_WORK (FAD_CHUNK + 8 * 7)
FAD_STATIC_ASSERT(FAD_MAC_N % 4 == 0 && FAD_MAC_N <= FAD_MAC_NMAX, maclaurin_terms);

/* a point where every kernel can be evaluated: value of the lanes that hold no point of the caller */
#define FAD_PAD_X 3.0
#define FAD_PAD_Y 2.0

/* ------------------------------------------------------ bit-level helpers ---- */

static const double fad_shifter = 6755399441055744.0; /* 1.5 * 2^52 */

/* bits of a double and back, opaque zero zm and value barrier fad_keep(v, zm): see
 * fad_internal.h. Every function that needs zm reads it once at entry, outside the loops,
 * and passes it down to the inlined helpers */
#define as_u64 fad_as_u64
#define as_f64 fad_as_f64
#define KEEP(v) fad_keep((v), zm)

/* condition -> all-ones / all-zeros mask, and m ? a : b. Bitwise on purpose: GCC does
 * not if-convert `c ? a : b` on doubles for targets without masked instructions (SSE,
 * AVX2, NEON), which then leaves the whole loop scalar. */
#define FAD_MASK(c) ((uint64_t)0 - (uint64_t)((c) != 0))
FAD_INLINE double
sel(const uint64_t m, const double a, const double b) {
  return as_f64((as_u64(a) & m) | (as_u64(b) & ~m));
}

/* reflection z -> -z for y < 0: -1 there, +1 elsewhere (also y = -0) */
FAD_INLINE double
fad_sign(const double y) {
  return sel(FAD_MASK(y < 0.0), -1.0, 1.0);
}

/* value barrier in the helpers below: sc = 0, code to be vectorized; sc = 1 (constant at every call
 * site), scalar code of the single-value functions (fad_keep_scalar) */
#define KEEPS(v) ((sc) ? fad_keep_scalar((v), zm) : fad_keep((v), zm))

/* exact product a*b = *p + *e: FMA, or Dekker's splitting (overflows for |a|,|b| >
 * ~1e300: callers mask *e there). KEEP: with reassociation ta - (ta - a) would become a,
 * sp*a - a would become 2^27 a (also by FMA contraction), and the error sum would be
 * factored (ah*bh + ah*bl = ah*b) and cancel against *p */
FAD_INLINE void
two_prod_g(const double a, const double b, const int sc, const uint64_t zm, double *p, double *e) {
  *p = KEEPS(a * b);
#if FAD_HAVE_FMA
  *e = FAD_FMA(a, b, -*p);
#else
  {
    const double sp = 134217729.0; /* 2^27 + 1 */
    const double ta = KEEPS(sp * a), ah = KEEPS(ta - KEEPS(ta - a)), al = a - ah;
    const double tb = KEEPS(sp * b), bh = KEEPS(tb - KEEPS(tb - b)), bl = b - bh;
    *e = ((KEEPS(ah * bh - *p) + ah * bl) + al * bh) + al * bl;
  }
#endif
}
#define two_prod(a, b, zm, p, e) two_prod_g(a, b, 0, zm, p, e)

/* floor(log2 |v|) + 1023 for v normal (0 for v = 0 or subnormal), as a double */
FAD_INLINE double
exponent_field(const double v) {
  return as_f64(((as_u64(v) >> 52) & 0x7FFu) | UINT64_C(0x4330000000000000)) - 4503599627370496.0;
}

/* |v| capped at 2^500: squares and products of capped values cannot overflow (no spurious
 * FE_OVERFLOW for |z| > 1e154); used where only comparisons depend on them. cap500: always
 * (single-value paths, no measurable cost); cap_arr: array paths, only with FAD_CAP_HUGE=1
 * (it costs 3-9% there, see fad_config.h), otherwise |v| */
FAD_INLINE double
cap500(const double v) {
  const double a = fabs(v);
  return sel(FAD_MASK(a > 0x1p500), 0x1p500, a);
}
FAD_INLINE double
cap_arr(const double v) {
#if FAD_CAP_HUGE
  return cap500(v);
#else
  return fabs(v);
#endif
}
/* |z|^2 in the array paths */
FAD_INLINE double
r2_arr(const double x, const double y) {
  const double a = cap_arr(x), b = cap_arr(y);
  return a * a + b * b;
}

/* ------------------------------------------------------------ exp, sincos ---- */

/* exp(t) = p 2^k, ~1 ulp, for |t| < 2^30: returns p; k as a double, and in the low mantissa bits of
 * kd = k + shifter.
 * KEEP: the shifter roundings, the integer k they give (otherwise the compiler substitutes
 * k = kd - S and recombines the S terms) and the first (exact) step of the Cody-Waite reduction */
FAD_INLINE double
exp_pk(const double t, const int sc, const uint64_t zm, double *kd, double *k) {
  const double log2e = 1.44269504088896338700e+00;
  const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
  double       r, p;
  *kd = KEEPS(t * log2e + fad_shifter);
  *k  = KEEPS(*kd - fad_shifter);
  r   = KEEPS(FAD_FMA(-*k, ln2hi, t)) - *k * ln2lo; /* explicit: no contraction with a product in t */
  p   = 1.0 / 6227020800.0;
  p   = FAD_FMA(p, r, 1.0 / 479001600.0);
  p   = FAD_FMA(p, r, 1.0 / 39916800.0);
  p   = FAD_FMA(p, r, 1.0 / 3628800.0);
  p   = FAD_FMA(p, r, 1.0 / 362880.0);
  p   = FAD_FMA(p, r, 1.0 / 40320.0);
  p   = FAD_FMA(p, r, 1.0 / 5040.0);
  p   = FAD_FMA(p, r, 1.0 / 720.0);
  p   = FAD_FMA(p, r, 1.0 / 120.0);
  p   = FAD_FMA(p, r, 1.0 / 24.0);
  p   = FAD_FMA(p, r, 1.0 / 6.0);
  p   = FAD_FMA(p, r, 0.5);
  p   = FAD_FMA(p, r, 1.0);
  p   = FAD_FMA(p, r, 1.0);
  return p;
}

/* branch-free exp for any t; underflow to 0 and overflow to inf by clamping. 2^k as 2^k1 2^k2 split
 * in double arithmetic (no 64-bit arithmetic shift on AVX2 / NEON). KEEP: also k1 and k - k1 (e.g.
 * (kd + S) - h1 with kd + S > 2^53 would be rounded) */
FAD_INLINE double
exp_bf(const double t0, const uint64_t zm) {
  double t, kd, k, p, h1, k1, h2;
  t = sel(FAD_MASK(t0 < -746.0), -746.0, t0);
  t = sel(FAD_MASK(t > 710.0), 710.0, t);
  p = exp_pk(t, 0, zm, &kd, &k);
  /* low mantissa bits of (k_i + shifter) hold k_i + 2^51; the 2^51 is shifted out */
  h1 = KEEP(k * 0.5 + fad_shifter);
  k1 = KEEP(h1 - fad_shifter);
  h2 = KEEP(k - k1) + fad_shifter;
  return (p * as_f64((as_u64(h1) + 1023u) << 52)) * as_f64((as_u64(h2) + 1023u) << 52);
}

/* the same values for |t| < 700, where 2^k is a normal number: no clamping, one factor */
FAD_INLINE double
exp_in(const double t, const int sc, const uint64_t zm) {
  double       kd, k;
  const double p = exp_pk(t, sc, zm, &kd, &k);
  return p * as_f64((as_u64(kd) + 1023u) << 52);
}

/* branch-free sin, cos: Cody-Waite by pi/2, fdlibm minimax kernels, |t| <= FAD_E_R2MAX.
 * KEEP: the shifter and k, the first step of the reduction without FMA, and the order of the
 * compensated sum of cos (each partial sum, else (1 - wc) - hz would become 0) */
FAD_INLINE void
sincos_g(const double t, const int sc, const uint64_t zm, double *s, double *c) {
  const double two_over_pi = 6.36619772367581382433e-01;
  const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
               S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
  const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
               C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
  const double kd = KEEPS(t * two_over_pi + fad_shifter);
  const double k  = KEEPS(kd - fad_shifter);
  double       r, r2, ps, sr, pc, hz, wc, cr, s0, c0;
  uint64_t     q, swap;
#if FAD_HAVE_FMA
  r = FAD_FMA(-k, 1.57079632679489655800e+00, t);
  r = FAD_FMA(-k, 6.12323399573676588613e-17, r);
  r = FAD_FMA(-k, -1.4973849048591698e-33, r);
#else
  r = (KEEPS(t - k * 1.57079632673412561417e+00) - k * 6.07710050650619224932e-11) - k * 2.02226624879595063154e-21;
#endif
  q    = (as_u64(kd) - as_u64(fad_shifter)) & 3u;
  r2   = r * r;
  ps   = S2 + r2 * (S3 + r2 * (S4 + r2 * (S5 + r2 * S6)));
  sr   = r + r * r2 * (S1 + r2 * ps);
  pc   = C1 + r2 * (C2 + r2 * (C3 + r2 * (C4 + r2 * (C5 + r2 * C6))));
  hz   = 0.5 * r2;
  wc   = KEEPS(1.0 - hz);
  cr   = wc + KEEPS(KEEPS(KEEPS(1.0 - wc) - hz) + r2 * r2 * pc);
  swap = FAD_MASK(as_f64((q & 1u) | as_u64(1.0)) != 1.0);
  s0   = sel(swap, cr, sr);
  c0   = sel(swap, sr, cr);
  *s   = as_f64(as_u64(s0) ^ ((q & 2u) << 62));
  *c   = as_f64(as_u64(c0) ^ (((q + 1u) & 2u) << 62));
}
#define sincos_bf(t, zm, s, c) sincos_g(t, 0, zm, s, c)

/* E = exp(-z^2) for z = x + iy, |z|^2 <= FAD_E_R2MAX, y^2 - x^2 and 2xy carried in
 * double-double (FMA or Dekker), the low parts to first order. Larger |z|, overflow of E and
 * subnormal 2xy: efix_special (the masks below only keep such lanes free of NaN).
 * in = 1 (constant at every call site): |z|^2 <= FAD_E_R2IN and 2xy = 0 or not subnormal, i.e.
 * nearly every call: the same values without the masks (only the sign of a zero Im E can differ).
 * KEEP: two_sum of p1 - p2 (with reassociation bb would cancel and the low part would
 * lose its exactness) */
FAD_INLINE void
p_E_g(const double xj, const double yj, const int in, const int sc, const uint64_t zm, double *Er, double *Ei) {
  double p1, e1, p2, e2, ph, ph_lo, ex, bb, ex_lo, modE, sn, cs, fi;
  two_prod_g(yj, yj, sc, zm, &p1, &e1);
  two_prod_g(xj, xj, sc, zm, &p2, &e2);
  two_prod_g(2.0 * xj, yj, sc, zm, &ph, &ph_lo);
  ex    = KEEPS(p1 - p2);
  bb    = KEEPS(ex - p1);
  ex_lo = (KEEPS(p1 - KEEPS(ex - bb)) + KEEPS(-p2 - bb)) + (e1 - e2);
  if (in)
    modE = exp_in(ex, sc, zm) * (1.0 + ex_lo);
  else {
    const uint64_t live = FAD_MASK(ex >= -745.0) & FAD_MASK(ex <= 710.0);
    const uint64_t okph = live & FAD_MASK(fabs(ph) < 1e300);
    ex_lo               = sel(live, ex_lo, 0.0);
    ph                  = sel(okph, ph, 0.0);
    ph_lo               = sel(okph, ph_lo, 0.0);
    /* ex = NaN when y^2 and x^2 both overflow (|w| overflows or has no defined phase, Im z <
     * 0): NaN kept explicitly (bit test), with -ffinite-math-only the comparisons in exp_bf
     * may treat it as a number */
#if FAD_BIT_TESTS
    modE = sel((uint64_t)0 - (fad_nan_bit63(ex) >> 63), ex, exp_bf(ex, zm) * (1.0 + ex_lo));
#else
    modE = exp_bf(ex, zm) * (1.0 + ex_lo); /* NaN propagates through exp_bf in IEEE arithmetic */
#endif
  }
  sincos_g(ph, sc, zm, &sn, &cs);
  fi  = sn + ph_lo * cs;
  *Er = modE * (cs - ph_lo * sn);
  if (in)
    *Ei = -modE * fi;
  else
    /* KEEP: no effect on the value; without it GCC 13 for SVE2 with -ffast-math stops with an
     * internal compiler error on this select (also with the sources before the barriers) */
    *Ei = sel(FAD_MASK(fi == 0.0), 0.0, KEEP(-modE * fi));
}
#define p_E(xj, yj, zm, Er, Ei) p_E_g(xj, yj, 0, 0, zm, Er, Ei)
#define p_E_in(xj, yj, zm, Er, Ei) p_E_g(xj, yj, 1, 0, zm, Er, Ei)

/* -------------------------------------------------------------- kernels ---- */

/* The kernels p_* are not inlined in the drivers of the chunk: compiled together with them, GCC 13
 * assigns the registers of the loops worse (wings +35%, trapezoidal rule +12% on AVX2).
 * The series are blocked Goertzel recurrences u_k = c_k + t u_{k+1} - q u_{k+2} (fad_internal.h),
 * the q u2 term off the dependence chain */

/* Weideman (1994) on z' = sign(y) z (the reflection 2E - w for y < 0 is applied afterwards
 * by p_efix); blocked Goertzel recurrence. axis != 0 (fast variant): points with
 * Im z' < FAD_Y_AXIS are evaluated on the real axis, z' = sign(y) x, for D(x') = Im w(x')
 * (in wi; Re is not used), the input of the Taylor kernel */
FAD_INLINE void
weid_g(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const int axis,
       double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  enum { VL = FAD_BLOCK };
  const double L = FAD_L;
  double       Zr[VL] FAD_ALIGN64, Zi[VL] FAD_ALIGN64, t[VL] FAD_ALIGN64, q[VL] FAD_ALIGN64, ir[VL] FAD_ALIGN64,
      ii[VL] FAD_ALIGN64, u1[VL] FAD_ALIGN64, u2[VL] FAD_ALIGN64;
  size_t j, l;
  for (j = 0; j < n; j += VL) {
    const size_t m = (n - j < (size_t)VL) ? (n - j) : (size_t)VL, m8 = (m + 7) & ~(size_t)7;
    for (l = 0; l < m; l++) {
      const double sj = fad_sign(y[j + l]);
      const double xj = sj * x[j + l], y0 = sj * y[j + l];
      const double yj = axis ? sel(FAD_MASK(y0 < FAD_Y_AXIS), 0.0, y0) : y0;
      const double dr = L + yj, nr = L - yj, xx = xj * xj;
      const double inv = 1.0 / (dr * dr + xx);
      ir[l]            = dr * inv;
      ii[l]            = xj * inv;
      Zr[l]            = (nr * dr - xx) * inv;
      Zi[l]            = 2.0 * L * xj * inv;
      t[l]             = 2.0 * Zr[l];
      q[l]             = (nr * nr + xx) * inv;
      u1[l]            = 0.0;
      u2[l]            = 0.0;
    }
    for (l = m; l < m8; l++) t[l] = q[l] = u1[l] = u2[l] = 0.0;
    FAD_GOERTZEL_BLOCK(FAD_A_TAB, FAD_N);
    for (l = 0; l < m; l++) {
      const double pr = u1[l] - Zr[l] * u2[l], pi = Zi[l] * u2[l];
      const double i2r = ir[l] * ir[l] - ii[l] * ii[l], i2i = 2.0 * ir[l] * ii[l];
      wr[j + l] = 2.0 * (pr * i2r - pi * i2i) + FAD_INV_SQRT_PI * ir[l];
      wi[j + l] = 2.0 * (pr * i2i + pi * i2r) + FAD_INV_SQRT_PI * ii[l];
    }
  }
}

FAD_NOINLINE static void
p_weid(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
       double *FAD_RESTRICT wi) {
  weid_g(x, y, n, 0, wr, wi);
}

/* fast variant: all of 1 <= |z| < R in one pass, Im z' < FAD_Y_AXIS on the real axis */
FAD_NOINLINE static void
p_weid_axis(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
            double *FAD_RESTRICT wi) {
  weid_g(x, y, n, 1, wr, wi);
}

/* Maclaurin series w(z) = sum_n c_n zeta^n, zeta = iz = -y + ix, c_n = 1/Gamma(n/2 + 1), on
 * z itself (any sign of y), |z| < 1; real coefficients: blocked Goertzel recurrence.
 * Down to subnormal x it gives Im w = 2x/sqrt(pi) (1 - 2y + ...) and the sign of -0. */
FAD_NOINLINE static void
p_mac(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
      double *FAD_RESTRICT wi) {
  enum { VL = FAD_BLOCK };
  double t[VL] FAD_ALIGN64, q[VL] FAD_ALIGN64, u1[VL] FAD_ALIGN64, u2[VL] FAD_ALIGN64;
  size_t j, l;
  for (j = 0; j < n; j += VL) {
    const size_t m = (n - j < (size_t)VL) ? (n - j) : (size_t)VL, m8 = (m + 7) & ~(size_t)7;
    for (l = 0; l < m; l++) {
      const double Zr = -y[j + l], Zi = x[j + l];
      t[l]  = 2.0 * Zr;
      q[l]  = Zr * Zr + Zi * Zi;
      u1[l] = 0.0;
      u2[l] = 0.0;
    }
    for (l = m; l < m8; l++) t[l] = q[l] = u1[l] = u2[l] = 0.0;
    FAD_GOERTZEL_BLOCK4(FAD_MAC_TAB, FAD_MAC_N);
    /* Im w(+-0 + iy) = +-0 with the sign of x: x u2 gives it in IEEE arithmetic; with
     * -fno-signed-zeros (in -ffast-math) the sign of a zero result is not kept, so for
     * x = +-0 it is taken from the bits (same value with the normal flags). Mask without
     * 64-bit compares (they do not vectorize on SSE2): bit 63 of ~v & (v - 1), v = the
     * bits of |x| << 1, is set only for v = 0 */
    for (l = 0; l < m; l++) {
      const double   xl = x[j + l];
      const uint64_t v  = as_u64(xl) << 1;
      const uint64_t z0 = (uint64_t)0 - ((~v & (v - 1u)) >> 63);
      wr[j + l]         = u1[l] + y[j + l] * u2[l]; /* u0 - conj(zeta) u1 */
      wi[j + l]         = sel(z0, fad_signed_zero(xl), xl * u2[l]);
    }
  }
}

/* nodes t_k^2 and weights c_k of the two rules, from the tables of fad_trap_coeffs.h: the value of
 * the midpoint rule, and the bits that turn it into that of the trapezoidal rule; lane i of the
 * vector of each value. The tables are reached through pointers that the compiler cannot follow,
 * taken again for each vector of points: with the values in sight GCC makes every one an immediate,
 * moved to an integer register and broadcast at each pass (56 constants, ~50 instructions for one
 * execution port), and with pointers fixed during the loop it copies them to the stack first (65
 * ns, half the time of 8 points) */
FAD_INLINE const double *
fad_nodes_v(void) {
  const double *v = FAD_TV;
#if !defined(FAD_NO_EXTENSIONS) && (defined(__GNUC__) || defined(__clang__))
  __asm__("" : "+r"(v));
#endif
  return v;
}
FAD_INLINE const uint64_t *
fad_nodes_x(void) {
  const uint64_t *x = FAD_TX;
#if !defined(FAD_NO_EXTENSIONS) && (defined(__GNUC__) || defined(__clang__))
  __asm__("" : "+r"(x));
#endif
  return x;
}
#define FAD_NODE_(j, w) as_f64(as_u64(tv[(2 * (j) + (w)) * FAD_LANES + i]) ^ (tx[(2 * (j) + (w)) * FAD_LANES + i] & mt))
#define FAD_NODE_T2(j) FAD_NODE_(j, 0)
#define FAD_NODE_C(j) FAD_NODE_(j, 1)

/* modified trapezoidal (or midpoint) rule, one point; reflection and conjugation inside.
 * z' = sign(y) z, z1 = |a'| + i b; then w(z') = conj(w(z1)) if a' < 0 and w(z) = 2E - w(z')
 * if y < 0. For z1 = a + ib, a, b >= 0, with nodes t_k and weights c_k:
 *   w = (2ih/pi) z1 sum_k c_k / (z1^2 - t_k^2) + 2 E q / (q - s),   q = exp(2 i pi z1 / h),
 * s = +1 (trapezoidal nodes k h, c_0 halved) or -1 (midpoint nodes (k + 1/2) h). The rule is
 * chosen per point so that the nodes stay >= h/4 away from a (Al Azah & Chandler-Wilde 2021,
 * rule (10)): trapezoidal when b < a and frac(a/h) in [1/4, 3/4], midpoint otherwise.
 * With d_k = z1^2 - t_k^2, g_k = c_k / |d_k|^2, r2 = |z1|^2:
 *   Re(sum part) = (2h/pi) b sum g_k (r2 + t_k^2)   -- positive terms: no cancellation for small b
 *   Im(sum part) = (2h/pi) a sum g_k (r2 - t_k^2).
 * The denominators |d_k|^2 of 4 nodes share one division.
 * The phase 2 pi a / h of q is taken as 2 pi r with a/h = k + r, |r| <= 1/2, computed with
 * an exact product and 1/h in double-double (absolute phase error ~1e-16, not ~1e-14).
 * KEEP: the shifter and k, the exact a/h - k, and aa - t^2 for every node (with
 * reassociation the compiler would form the loop invariant aa + lm first, which loses the
 * exactness near the nodes) */
/* im = 0 (constant at every call site): Re w only, the Im sums are not formed */
FAD_INLINE void
trap_lane_g(const double x, const double y, const double eq, const int im, const uint64_t zm, const double *tv,
            const uint64_t *tx, const size_t i, double *wr, double *wi) {
  const double sy = fad_sign(y);
  const double xp = sy * x, b = sy * y, a = fabs(xp);
  const double sx = as_f64(as_u64(1.0) | (as_u64(xp) & UINT64_C(0x8000000000000000))); /* +-1, also -0 */
  double       Er, Ei, qs, qc, qr, qi, Pr, Pi, dr, di, id, cr, ci;
  double       aa, ae2, lm, lp, B2, r2, ah, ae, k, r, sr, ir, ii;
  uint64_t     mt, negm;
  double       sre = 0.0, sim = 0.0;
  /* sums term by term: sum g (r2 + t^2) has positive terms, and sum g (r2 - t^2) is more
   * accurate than r2 G - T (Im w near |z| ~ 1: kappa-scaled error 14 -> 8) */
  /* dd = aa - t^2 (kept) */
#define FAD_TRAP_ACC(g, t2, dd)                \
  do {                                         \
    const double g_ = (g), t2_ = (t2);         \
    sre = FAD_FMA(g_, r2 + t2_, sre);          \
    if (im)                                    \
      sim = FAD_FMA(g_, (dd) + lp, sim);       \
  } while (0)
  p_E_in(a, b, zm, &Er, &Ei); /* |z| < R, 2ab = 0 or, for b subnormal, with no effect on w */
  /* a/h = k + r */
  two_prod(a, FAD_TINVH_HI, zm, &ah, &ae);
  k  = KEEP(KEEP(ah + fad_shifter) - fad_shifter);
  r  = (KEEP(ah - k) + ae) + a * FAD_TINVH_LO;
  mt = FAD_MASK(b < a) & FAD_MASK(fabs(r) >= 0.25);
  sr = sel(mt, 1.0, -1.0);
  /* q = eq (cos + i sin)(2 pi r), eq = exp(-2 pi b / h) */
  sincos_bf(FAD_TWO_PI * r, zm, &qs, &qc);
  qr = eq * qc;
  qi = eq * qs;
  /* 2 E q / (q - s) */
  /* explicit FMAs: no freedom left to -ffp-contract, so the w and Re-only instances of
   * this kernel give the same Re w bit for bit whatever the compiler inlines */
  Pr = FAD_FMA(Er, qr, -(Ei * qi));
  Pi = FAD_FMA(Er, qi, Ei * qr);
  dr = qr - sr;
  di = qi;
  id = 2.0 / FAD_FMA(dr, dr, di * di);
  cr = FAD_FMA(Pr, dr, Pi * di) * id;
  ci = im ? FAD_FMA(Pi, dr, -(Pr * di)) * id : 0.0;
  /* sum over the nodes */
  /* a^2 = aa + ae2 exactly: a^2 - t^2 is exact near a node (Sterbenz); the weights and
   * Im w (sum of g (r^2 - t^2)) no longer carry the rounding of a^2 (Im near |z| ~ 1:
   * 11.7 -> ~6 kappa u on the second review's sets) */
  two_prod(a, a, zm, &aa, &ae2);
  lm = FAD_FMA(-b, b, ae2); /* d = (aa - t^2) + lm = a^2 - b^2 - t^2 */
  lp = FAD_FMA(b, b, ae2);  /* r^2 - t^2 = (aa - t^2) + lp */
  r2 = aa + lp;
  B2 = (2.0 * a * b) * (2.0 * a * b);
  /* term by term, without a loop: with an inner loop icx at -O2 leaves the kernel scalar */
#define FAD_TRAP_NODE(j)                                                \
  do {                                                                  \
    const double t0 = FAD_NODE_T2(j), e0 = KEEP(aa - t0), d0 = e0 + lm; \
    FAD_TRAP_ACC(FAD_NODE_C(j) / FAD_FMA(d0, d0, B2), t0, e0);          \
  } while (0)
#if FAD_TRAP_DIVGROUP == 1
#define FAD_TRAP_PAIR(j)  \
  do {                    \
    FAD_TRAP_NODE(j);     \
    FAD_TRAP_NODE(j + 1); \
  } while (0)
#define FAD_TRAP_GROUP(j) \
  do {                    \
    FAD_TRAP_PAIR(j);     \
    FAD_TRAP_PAIR(j + 2); \
  } while (0)
#else /* the nodes of a group (of a pair) share one division: 1/D_0 = D_1 D_2 D_3 / (D_0 D_1 D_2 D_3) */
#define FAD_TRAP_PAIR(j)                                             \
  do {                                                               \
    const double t0 = FAD_NODE_T2(j), t1 = FAD_NODE_T2(j + 1);       \
    const double e0 = KEEP(aa - t0), e1 = KEEP(aa - t1);             \
    const double d0 = e0 + lm, d1 = e1 + lm;                         \
    const double D0 = FAD_FMA(d0, d0, B2), D1 = FAD_FMA(d1, d1, B2); \
    const double iv = 1.0 / (D0 * D1);                               \
    FAD_TRAP_ACC(FAD_NODE_C(j) * (D1 * iv), t0, e0);                 \
    FAD_TRAP_ACC(FAD_NODE_C(j + 1) * (D0 * iv), t1, e1);             \
  } while (0)
#define FAD_TRAP_GROUP(j)                                                                        \
  do {                                                                                           \
    const double t0 = FAD_NODE_T2(j), t1 = FAD_NODE_T2(j + 1);                                   \
    const double t2 = FAD_NODE_T2(j + 2), t3 = FAD_NODE_T2(j + 3);                               \
    const double e0 = KEEP(aa - t0), e1 = KEEP(aa - t1), e2 = KEEP(aa - t2), e3 = KEEP(aa - t3); \
    const double d0 = e0 + lm, d1 = e1 + lm, d2 = e2 + lm, d3 = e3 + lm;                         \
    const double D0 = FAD_FMA(d0, d0, B2), D1 = FAD_FMA(d1, d1, B2);                             \
    const double D2 = FAD_FMA(d2, d2, B2), D3 = FAD_FMA(d3, d3, B2);                             \
    const double p01 = D0 * D1, p23 = D2 * D3;                                                   \
    const double iv = 1.0 / (p01 * p23), i01 = p23 * iv, i23 = p01 * iv;                         \
    FAD_TRAP_ACC(FAD_NODE_C(j) * (D1 * i01), t0, e0);                                            \
    FAD_TRAP_ACC(FAD_NODE_C(j + 1) * (D0 * i01), t1, e1);                                        \
    FAD_TRAP_ACC(FAD_NODE_C(j + 2) * (D3 * i23), t2, e2);                                        \
    FAD_TRAP_ACC(FAD_NODE_C(j + 3) * (D2 * i23), t3, e3);                                        \
  } while (0)
#endif
  FAD_TRAP_GROUP(0); /* FAD_TN = 12 .. 15 nodes */
  FAD_TRAP_GROUP(4);
  FAD_TRAP_GROUP(8);
#if FAD_TRAP_N >= 13
  FAD_TRAP_PAIR(12);
#endif
#if FAD_TRAP_N == 12 || FAD_TRAP_N == 14
  FAD_TRAP_NODE(FAD_TN - 1);
#endif
#undef FAD_TRAP_NODE
#undef FAD_TRAP_PAIR
#undef FAD_TRAP_GROUP
#undef FAD_TRAP_ACC
  ir = FAD_FMA(FAD_T2H_PI * b, sre, cr);
  if (!im) {
    *wr = sel(FAD_MASK(sy < 0.0), 2.0 * Er - ir, ir);
    return;
  }
  ii = FAD_FMA(FAD_T2H_PI * a, sim, ci);
  /* back to z' (conjugate if a' < 0), then to z (reflection if y < 0) */
  ii   = sx * ii;
  Ei   = sx * Ei;
  negm = FAD_MASK(sy < 0.0);
  *wr  = sel(negm, 2.0 * Er - ir, ir);
  *wi  = sel(negm, 2.0 * Ei - ii, ii);
}

/* one vector of ln points (constant at every call site: FAD_LANES, half of it, or 1). The pointers
 * to the tables are parameters with restrict: otherwise clang must exclude at run time that wr or
 * wi overlap them, which it does not do for loops as short as these: they stay scalar */
FAD_INLINE void
trap_lanes(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t ln, const int im, const uint64_t zm,
           const double *FAD_RESTRICT tv, const uint64_t *FAD_RESTRICT tx, double *FAD_RESTRICT wr,
           double *FAD_RESTRICT wi) {
  size_t i;
  FAD_IVDEP
  for (i = 0; i < ln; i++)
    trap_lane_g(x[i], y[i], exp_in(-FAD_T2PI_H * fabs(y[i]), 0, zm), im, zm, tv, tx, i, wr + i, wi + i);
}
FAD_INLINE void
trap_pass(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t ln, const int im, const uint64_t zm,
          double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  trap_lanes(x, y, ln, im, zm, fad_nodes_v(), fad_nodes_x(), wr, wi);
}

/* the last r points of an array, 0 < r < FAD_LANES: one in scalar code, more in half a vector or in
 * a whole one, the free lanes filled with padding (a vector takes about the time of one point in
 * scalar code). p: 2 FAD_LANES doubles for the copies, an aligned array of the callers: with it
 * clang aligns their stack frames, and so the vectors that it keeps there (trapezoidal kernel up to
 * 20% faster) */
FAD_NOINLINE static void
trap_tail(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t r, double *FAD_RESTRICT p,
          double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  double         pr[FAD_LANES] FAD_ALIGN64, pi[FAD_LANES] FAD_ALIGN64;
  size_t         i;
  for (i = 0; i < (size_t)FAD_LANES; i++) {
    p[i]             = i < r ? x[i] : FAD_PAD_X;
    p[FAD_LANES + i] = i < r ? y[i] : FAD_PAD_Y;
  }
  if (r == 1)
    trap_pass(p, p + FAD_LANES, 1, 1, zm, pr, pi);
  else if (r <= FAD_LANES / 2)
    trap_pass(p, p + FAD_LANES, FAD_LANES / 2, 1, zm, pr, pi);
  else
    trap_pass(p, p + FAD_LANES, FAD_LANES, 1, zm, pr, pi);
  for (i = 0; i < r; i++) {
    wr[i] = pr[i];
    wi[i] = pi[i];
  }
}

FAD_NOINLINE static void
p_trap(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
       double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  double         p[2 * FAD_LANES] FAD_ALIGN64;
  size_t         l;
  for (l = 0; l + FAD_LANES <= n; l += FAD_LANES) trap_pass(x + l, y + l, FAD_LANES, 1, zm, wr + l, wi + l);
  if (l < n)
    trap_tail(x + l, y + l, n - l, p, wr + l, wi + l);
}

/* Re w only (wi: scratch) */
FAD_NOINLINE static void
p_trap_re(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
          double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  double         p[2 * FAD_LANES] FAD_ALIGN64;
  size_t         l;
  for (l = 0; l + FAD_LANES <= n; l += FAD_LANES) trap_pass(x + l, y + l, FAD_LANES, 0, zm, wr + l, wi + l);
  if (l < n)
    trap_tail(x + l, y + l, n - l, p, wr + l, wi + l);
}

/* fast variant (the 11/12 method), 1 <= |z| < R, |Im z| < FAD_Y_AXIS: w = E + i sg D(x'+iy'),
 * D = Im w on the real axis continued by Taylor in iy', with e_k = y^k D^(k)(x)/k!,
 * e_{k+1} = -(a e_k + b e_{k-1})/(k+1), a = 2xy, b = 2y^2 (from D' = 2/sqrt(pi) - 2xD);
 * (xj, yj) = z' = sg z, sg = sign(Im z), D0 = D(xj) = Im w(xj) */
#define FAD_TAYLOR_K 15 /* Taylor terms e_1 .. e_15 (7 pairs after e_1) */
FAD_INLINE void
p_taylor_one(const double xj, const double yj, const double sg, const double D0, const uint64_t zm, double *wr,
             double *wi) {
  /* -1/(k+1) and the sign of e_{k+1} in Dr (even) or Di (odd), k = 1..14 */
  static const double ck[FAD_TAYLOR_K] = {0.0,       -1.0 / 2,  -1.0 / 3,  -1.0 / 4,  -1.0 / 5,
                                          -1.0 / 6,  -1.0 / 7,  -1.0 / 8,  -1.0 / 9,  -1.0 / 10,
                                          -1.0 / 11, -1.0 / 12, -1.0 / 13, -1.0 / 14, -1.0 / 15};
  double              Er, Ei, a, b, em, ek, Dr, Di, s;
  int                 j;
  p_E_in(xj, yj, zm, &Er, &Ei);
  a  = 2.0 * xj * yj;
  b  = 2.0 * yj * yj;
  em = D0;
  ek = yj * (FAD_TWO_SQRT_PI - 2.0 * xj * D0);
  Dr = em;
  Di = ek;
  s  = -1.0;
  /* pairs: e_{2j} into Dr, e_{2j+1} into Di, both with sign (-1)^j */
  FAD_UNROLL
  for (j = 1; j <= (FAD_TAYLOR_K - 1) / 2; j++) {
    const double ee = FAD_FMA(a, ek, b * em) * ck[2 * j - 1];
    const double eo = FAD_FMA(a, ee, b * ek) * ck[2 * j];
    Dr += s * ee;
    Di += s * eo;
    em = ee;
    ek = eo;
    s  = -s;
  }
  *wr = Er - sg * Di;
  *wi = FAD_FMA(sg, Dr, Ei); /* explicit: the product in Ei stays rounded, as in the other regions */
}

/* Taylor kernel on the original z (reflection included), D0 = D(x') from p_weid_axis */
FAD_NOINLINE static void
p_taylor(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const double *FAD_RESTRICT D0, const size_t n,
         double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) {
    const double s = fad_sign(y[l]);
    p_taylor_one(s * x[l], s * y[l], s, D0[l], zm, wr + l, wi + l);
  }
}

/* asymptotic series, |z| >= R, scaled 1/z. The series is odd: evaluated on z itself it gives w(z')
 * for z' = z and -w(z') for z' = -z (Im z < 0), i.e. w(z) without its E terms (p_ewing).
 * xs^2 + ys^2 >= ~1, unless flush-to-zero turns 1/s into 0 (|z| > 2^1022, where w ~ 1/z is
 * subnormal): the denominator is then raised to 0.5 and w becomes 0, not 0/0 = NaN */
FAD_NOINLINE static void
p_wing(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
       double *FAD_RESTRICT wi) {
  enum { VL = FAD_BLOCK };
  double sr[VL] FAD_ALIGN64, si[VL] FAD_ALIGN64, t[VL] FAD_ALIGN64, q[VL] FAD_ALIGN64, rr[VL] FAD_ALIGN64,
      ri[VL] FAD_ALIGN64, u1[VL] FAD_ALIGN64, u2[VL] FAD_ALIGN64;
  size_t j, l;
  for (j = 0; j < n; j += VL) {
    const size_t m = (n - j < (size_t)VL) ? (n - j) : (size_t)VL, m8 = (m + 7) & ~(size_t)7;
    for (l = 0; l < m; l++) {
      const double xj = x[j + l], yj = y[j + l], ax = fabs(xj), ay = fabs(yj);
      const double s = sel(FAD_MASK(ax > ay), ax, ay), is = 1.0 / s;
      const double xs = xj * is, ys = yj * is, d2 = xs * xs + ys * ys;
      const double id = is / sel(FAD_MASK(d2 > 0.5), d2, 0.5);
      rr[l] = xs * id;
      ri[l] = -ys * id;
      sr[l] = rr[l] * rr[l] - ri[l] * ri[l];
      si[l] = 2.0 * rr[l] * ri[l];
      t[l]  = 2.0 * sr[l];
      q[l]  = sr[l] * sr[l] + si[l] * si[l];
      u1[l] = 0.0;
      u2[l] = 0.0;
    }
    for (l = m; l < m8; l++) t[l] = q[l] = u1[l] = u2[l] = 0.0;
    FAD_GOERTZEL_BLOCK(FAD_C_TAB, FAD_M);
    for (l = 0; l < m; l++) {
      const double Pr = u1[l] - sr[l] * u2[l], Pi = si[l] * u2[l];
      wr[j + l] = -FAD_INV_SQRT_PI * (rr[l] * Pi + ri[l] * Pr);
      wi[j + l] = +FAD_INV_SQRT_PI * (rr[l] * Pr - ri[l] * Pi);
    }
  }
}

/* E corrections, u = w(z'): w_up = u (+ E for wing points with Im z' < 0.1, Stokes term);
 * w = 2E - w_up if the original Im z was negative */
FAD_INLINE void
p_efix_one(const double xj, const double yj, const double sg, const double ur, const double ui, const uint64_t zm,
           double *wr, double *wi) {
  double   Er, Ei, upr, upi;
  uint64_t stokes, neg;
  p_E(xj, yj, zm, &Er, &Ei);
  stokes = FAD_MASK(yj < FAD_Y_AXIS) & FAD_MASK(r2_arr(xj, yj) >= FAD_RADIUS * FAD_RADIUS);
  upr    = ur + sel(stokes, Er, 0.0);
  upi    = ui + sel(stokes, Ei, 0.0);
  neg    = FAD_MASK(sg < 0.0);
  *wr    = sel(neg, 2.0 * Er - upr, upr);
  *wi    = sel(neg, 2.0 * Ei - upi, upi);
}

/* points of the E class that p_E does not cover, all with Im z < 0: |z|^2 > FAD_E_R2MAX (also
 * where the squares overflow), |E| near or beyond overflow, x so small that 2xy is subnormal.
 * r2 = |z|^2, or anything larger than FAD_E_R2MAX where it would overflow. *xm, *ym: z' with these
 * lanes set to 0 (no overflow or NaN in p_E there) */
FAD_INLINE uint64_t
efix_is_special(const double xj, const double yj, const double r2, double *xm, double *ym) {
  const double   ax   = fabs(xj);
  const uint64_t in   = FAD_MASK(r2 <= FAD_E_R2MAX); /* 0 also for NaN */
  const uint64_t tiny = FAD_MASK(ax < FAD_X_TINY) & FAD_MASK(ax > 0.0);
  const double   xb = as_f64(as_u64(xj) & in), yb = as_f64(as_u64(yj) & in);
  const uint64_t ok = in & ~(tiny | FAD_MASK(yb * yb - xb * xb > FAD_E_EXMAX));
  *xm = as_f64(as_u64(xb) & ok);
  *ym = as_f64(as_u64(yb) & ok);
  return ~ok;
}

/* 32 bits of 2/pi starting at bit o (bit 0 has weight 1/2; zeros for o < 0) */
static uint32_t
two_over_pi_bits(const int o) {
  if (o <= -32)
    return 0;
  if (o < 0)
    return fad_two_over_pi[0] >> -o;
  {
    const int k = o >> 5, sh = o & 31;
    return sh ? (fad_two_over_pi[k] << sh) | (fad_two_over_pi[k + 1] >> (32 - sh)) : fad_two_over_pi[k];
  }
}

/* 2xy >= 1 for sure (from the exponents), x normal, y >= 1; otherwise 2xy < 8 (y < 2^1024, and
 * x < 2^-1022 if subnormal) */
static int
phase_ge_1(const double x, const double y) {
  const int kx = (int)((as_u64(x) >> 52) & 0x7FFu), ky = (int)((as_u64(y) >> 52) & 0x7FFu);
  return kx != 0 && kx + ky - 2 * 1023 + 1 >= 0;
}

/* sin(2xy), cos(2xy) for finite x, y > 0 with 2xy >= 1, any magnitude (2xy may be far beyond
 * DBL_MAX), with relative accuracy (Payne and Hanek 1983, integer arithmetic: no effect of the
 * floating point flags on the reduction). 2xy = M 2^e with M < 2^106; the bits of 2/pi of
 * weight >= 2^(2-e) give multiples of 4 and are dropped, 256 are used, so that 2xy (2/pi)
 * mod 4 has an absolute error < 2^-148 */
static void
sincos_2xy(const double x, const double y, const uint64_t zm, double *s, double *c) {
  const uint64_t bx = as_u64(x), by = as_u64(y), man = UINT64_C(0x000FFFFFFFFFFFFF), one = UINT64_C(0x0010000000000000);
  const uint64_t mx = (bx & man) | one, my = (by & man) | one; /* both normal: 2xy >= 1 */
  const int      e = (int)((bx >> 52) & 0x7FFu) + (int)((by >> 52) & 0x7FFu) - 2 * 1075 + 1;
  const uint64_t mask = UINT64_C(0xFFFFFFFF);
  uint32_t       m[4], p[8], g[8]; /* least significant word first */
  uint64_t       t, u;
  int            i, j, lz, neg, n;
  double         fh, fl, r, rl, sn, cs, S, C, sc;
  { /* M = mx my */
    const uint64_t a0 = mx & mask, a1 = mx >> 32, b0 = my & mask, b1 = my >> 32;
    const uint64_t p0 = a0 * b0, p1 = a0 * b1 + (p0 >> 32), p2 = a1 * b0 + (p1 & mask);
    const uint64_t p3 = a1 * b1 + (p1 >> 32) + (p2 >> 32);
    m[0] = (uint32_t)(p0 & mask);
    m[1] = (uint32_t)(p2 & mask);
    m[2] = (uint32_t)(p3 & mask);
    m[3] = (uint32_t)(p3 >> 32);
  }
  /* P = M F mod 2^256, F = the 256 bits of 2/pi from bit e - 2: 2xy (2/pi) mod 4 = P 2^-254 */
  for (i = 0; i < 8; i++) {
    g[7 - i] = two_over_pi_bits(e - 2 + 32 * i);
    p[i]     = 0;
  }
  for (i = 0; i < 4; i++) {
    t = 0;
    for (j = 0; i + j < 8; j++) {
      t += (uint64_t)m[i] * g[j] + p[i + j];
      p[i + j] = (uint32_t)(t & mask);
      t >>= 32;
    }
  }
  /* quadrant (nearest multiple of pi/2) and fraction g 2^-256 in [0, 1/2] */
  n = (int)(p[7] >> 30);
  for (i = 7; i > 0; i--) g[i] = (p[i] << 2) | (p[i - 1] >> 30);
  g[0] = p[0] << 2;
  neg  = (int)(g[7] >> 31);
  if (neg) {
    n++;
    t = 1;
    for (i = 0; i < 8; i++) {
      t += (uint64_t)(~g[i] & mask);
      g[i] = (uint32_t)(t & mask);
      t >>= 32;
    }
  }
  /* fraction = fh + fl, 53 + 43 bits after the leading zeros */
  for (i = 7; i > 2 && g[i] == 0; i--) {
  }
  lz = 32 * (7 - i);
  u  = ((uint64_t)g[i] << 32) | g[i - 1];
  t  = g[i - 2];
  while (u && !(u >> 63)) {
    u = (u << 1) | ((t >> 31) & 1u);
    t = (t << 1) & mask;
    lz++;
  }
  sc = as_f64((uint64_t)(1023 - lz) << 52); /* 2^-lz */
  fh = (double)(u >> 11) * 0x1p-53 * sc;
  fl = (double)(((u & 0x7FFu) << 32) | t) * 0x1p-96 * sc;
  /* r + rl = fraction pi/2, in [-pi/4, pi/4] */
  two_prod(fh, 1.57079632679489655800e+00, zm, &r, &rl);
  rl += fh * 6.12323399573676603587e-17 + fl * 1.57079632679489655800e+00;
  if (neg) {
    r  = -r;
    rl = -rl;
  }
  sincos_bf(r, zm, &sn, &cs);
  S  = sn + rl * cs;
  C  = cs - rl * sn;
  *s = (n & 1) ? ((n & 2) ? -C : C) : ((n & 2) ? -S : S);
  *c = (n & 1) ? ((n & 2) ? S : -S) : ((n & 2) ? -C : C);
}

/* w = 2E - u at the points of efix_is_special, z' = x + iy with y > 0, u = w(z'), for any finite
 * z' (Im z < 0). Exponent (y - |x|)(y + |x|) with the rounding errors of both factors and of the
 * product: no overflow of the squares, relative error O(u^2); phase from sincos_2xy. Where |E|
 * overflows, each component is multiplied by |E|^(1/4) four times, so that it becomes infinite,
 * with its sign, only if its own value is out of range. */
static void
efix_special(const double x, const double y, const double ur, const double ui, const uint64_t zm, double *wr,
             double *wi) {
  const double ax = fabs(x);
  double       d, dl, h, hl, bb, p = 0.0, lo = 0.0, sn, cs, ss = 0.0, Er, Ei;
  int          tiny;
  if (fad_nonfinite_bits(x) || fad_nonfinite_bits(y)) { /* array paths: set by fix_nonfinite */
    *wr = *wi = 0.0;
    return;
  }
  { /* y - |x| = d + dl, (y + |x|)/2 = h + hl. From y/4 and |x|/4: no sum can overflow, not even
     * one that the compiler adds (clang with -ffast-math) */
    const double a = KEEP(0.25 * y), b = KEEP(0.25 * ax);
    d  = KEEP(a - b);
    bb = KEEP(d - a);
    dl = 4.0 * (KEEP(a - KEEP(d - bb)) + KEEP(-b - bb));
    d  = 4.0 * d;
    h  = KEEP(a + b);
    bb = KEEP(h - a);
    hl = 2.0 * (KEEP(a - KEEP(h - bb)) + KEEP(b - bb));
    h  = 2.0 * h;
  }
  if (d != 0.0) { /* d = 0 only for y = |x|: exponent 0 */
    const double ad = fabs(d), hc = h < 0x1p60 ? h : 0x1p60;
    if (ad > 4096.0 || 2.0 * ad * hc > 1600.0) { /* saturated (h >= ad/2) */
      if (d < 0.0) {                             /* E = 0 */
        *wr = -ur;
        *wi = -ui;
        return;
      }
      p = 1600.0; /* overflow of every nonzero component */
    } else {
      two_prod(2.0 * d, h, zm, &p, &lo);
      lo += 2.0 * (d * hl + dl * h);
    }
  }
  tiny = ax < FAD_X_TINY && y < 0x1p100; /* sin(2xy) = 2xy, formed as ss 2^-600 */
  if (tiny) {
    cs = 1.0;
    sn = 0.0;
    ss = 2.0 * KEEP(ax * 0x1p600) * y;
  } else if (!phase_ge_1(ax, y)) {
    /* 2xy < 8; for huge y scaled by 2^500 (Dekker's splitting would overflow) */
    const double sx = y > 0x1p500 ? 0x1p500 : 1.0, sy = y > 0x1p500 ? 0x1p-500 : 1.0;
    double       ph, pl;
    two_prod(2.0 * ax * sx, y * sy, zm, &ph, &pl);
    sincos_bf(ph, zm, &sn, &cs);
    sn += pl * cs;
    cs -= pl * sn;
  } else
    sincos_2xy(ax, y, zm, &sn, &cs);
  if (p <= FAD_E_EXMAX) {
    const double m = exp_bf(p, zm) * (1.0 + lo);
    Er = m * cs;
    Ei = tiny ? KEEP(m * ss) * 0x1p-600 : m * sn;
  } else {
    const double m = exp_bf(0.25 * p, zm);
    Er = KEEP(KEEP(KEEP(KEEP(cs * m) * m) * m) * m) * (1.0 + lo);
    Ei = tiny ? KEEP(KEEP(ss * m) * 0x1p-600) : KEEP(sn * m);
    Ei = KEEP(KEEP(KEEP(Ei * m) * m) * m) * (1.0 + lo);
  }
  *wr = 2.0 * Er - ur;
  *wi = (x < 0.0 ? 2.0 * Ei : -2.0 * Ei) - ui;
}

/* E corrections on the original z (reflected here). Chunks without points of efix_is_special
 * (nearly all): one plain loop; otherwise these points are masked in it and then done one by one */
FAD_NOINLINE static void
p_efix(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const double *FAD_RESTRICT ur,
       const double *FAD_RESTRICT ui, const size_t n, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm      = fad_opaque_zero();
  uint64_t       special = 0;
  size_t         l;
  for (l = 0; l < n; l++) { /* a sum: clang 18 does not vectorize |= here */
    double xm, ym;
    special += efix_is_special(x[l], fabs(y[l]), r2_arr(x[l], y[l]), &xm, &ym) & 1u;
  }
  if (!special) {
    for (l = 0; l < n; l++) {
      const double s = fad_sign(y[l]);
      p_efix_one(s * x[l], s * y[l], s, ur[l], ui[l], zm, wr + l, wi + l);
    }
    return;
  }
  for (l = 0; l < n; l++) {
    const double s = fad_sign(y[l]);
    double       xm, ym;
    efix_is_special(s * x[l], s * y[l], r2_arr(x[l], y[l]), &xm, &ym);
    p_efix_one(xm, ym, s, ur[l], ui[l], zm, wr + l, wi + l);
  }
  for (l = 0; l < n; l++) {
    const double s = fad_sign(y[l]);
    double       xm, ym;
    if (efix_is_special(s * x[l], s * y[l], r2_arr(x[l], y[l]), &xm, &ym))
      efix_special(s * x[l], s * y[l], ur[l], ui[l], zm, wr + l, wi + l);
  }
}

/* reflection of the Weideman points, w = 2E - u for y < 0 (u = w(-z) on input, w on output; points
 * with y > 0 are left as they are). general != 0: some x is so small that 2xy is subnormal */
FAD_NOINLINE static void
p_reflect(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const int general,
          double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  if (general) { /* rare, all points with y < 0 */
    double ur[FAD_WORK], ui[FAD_WORK];
    for (l = 0; l < n; l++) {
      ur[l] = wr[l];
      ui[l] = wi[l];
    }
    p_efix(x, y, ur, ui, n, wr, wi);
    return;
  }
  for (l = 0; l < n; l++) {
    const uint64_t neg = FAD_MASK(y[l] < 0.0);
    double         Er, Ei;
    p_E_in(x[l], y[l], zm, &Er, &Ei); /* E(-z) = E(z) */
    wr[l] = sel(neg, 2.0 * Er - wr[l], wr[l]);
    wi[l] = sel(neg, 2.0 * Ei - wi[l], wi[l]);
  }
}

/* E terms of the wings: v = series(z) on input (p_wing); + E for 0 <= y < 0.1, - E for -0.1 < y < 0
 * (Stokes term, of w(-z)), + 2E for y < 0. general != 0: |z|^2 > FAD_E_R2IN or subnormal 2xy */
FAD_NOINLINE static void
p_ewing(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const int general,
        double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  if (general) {
    double ur[FAD_WORK], ui[FAD_WORK];
    for (l = 0; l < n; l++) {
      const double sg = fad_sign(y[l]);
      ur[l]           = sg * wr[l];
      ui[l]           = sg * wi[l];
    }
    p_efix(x, y, ur, ui, n, wr, wi);
    return;
  }
  for (l = 0; l < n; l++) {
    const uint64_t neg = FAD_MASK(y[l] < 0.0), stokes = FAD_MASK(fabs(y[l]) < FAD_Y_AXIS);
    const double   sg = sel(neg, -1.0, 1.0);
    double         Er, Ei, vr, vi;
    p_E_in(x[l], y[l], zm, &Er, &Ei);
    vr    = wr[l] + sg * sel(stokes, Er, 0.0);
    vi    = wi[l] + sg * sel(stokes, Ei, 0.0);
    wr[l] = sel(neg, 2.0 * Er + vr, vr);
    wi[l] = sel(neg, 2.0 * Ei + vi, vi);
  }
}

/* mask when, for |z'| >= R, |E| = e^(y^2-x^2) < 2^-60 times both components of the series value
 * (|y| and |x| over sqrt(pi)|z|^2), with upper bounds of the logarithms from the exponent fields of
 * |z|^2 and y 2^52. For the single values and fad_fixed_y_init, with |x|, |y| <= 2^500 (cap500);
 * the arrays have their own test (classify) */
FAD_INLINE uint64_t
p_E_negligible(const double xp, const double yp, const double r2) {
  const double log2e = 1.44269504088896338700e+00;
  const double ex    = (yp - xp) * (yp + xp);
  const double FZ    = exponent_field(r2);
  const double FY    = exponent_field(yp * 4503599627370496.0);
  return FAD_MASK(FAD_FMA(ex, log2e, FZ) + fabs(FY - 1074.0) < 960.17);
}

/* ---------------------------------------------- internal, for fad_fixed_y.c ---- */

double
fad_internal_trap_eq(const double y) {
  const uint64_t zm = fad_opaque_zero();
  return exp_bf(-FAD_T2PI_H * fabs(y), zm);
}

/* y and eq fixed; im = 0: Re w only, wi: scratch */
FAD_INLINE void
trap_lanes_y(const double *FAD_RESTRICT x, const double y, const double eq, const int im, const uint64_t zm,
             const double *FAD_RESTRICT tv, const uint64_t *FAD_RESTRICT tx, double *FAD_RESTRICT wr,
             double *FAD_RESTRICT wi) {
  size_t i;
  FAD_IVDEP
  for (i = 0; i < (size_t)FAD_LANES; i++) trap_lane_g(x[i], y, eq, im, zm, tv, tx, i, wr + i, wi + i);
}
FAD_INLINE void
trap_y_g(const double *FAD_RESTRICT x, const double y, const double eq, const size_t n, const int im,
         double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  double         p[2 * FAD_LANES] FAD_ALIGN64, pi[FAD_LANES] FAD_ALIGN64;
  size_t         l, i;
  for (l = 0; l + FAD_LANES <= n; l += FAD_LANES)
    trap_lanes_y(x + l, y, eq, im, zm, fad_nodes_v(), fad_nodes_x(), wr + l, im ? wi + l : pi);
  if (l < n) {
    double yb[FAD_LANES];
    for (i = 0; i < (size_t)FAD_LANES; i++) yb[i] = y;
    trap_tail(x + l, yb, n - l, p, wr + l, im ? wi + l : pi);
  }
}

void
fad_internal_trap_y(const double *FAD_RESTRICT x, const double y, const double eq, const size_t n,
                    double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  trap_y_g(x, y, eq, n, 1, wr, wi);
}

void
fad_internal_trap_y_re(const double *FAD_RESTRICT x, const double y, const double eq, const size_t n,
                       double *FAD_RESTRICT wr) {
  trap_y_g(x, y, eq, n, 0, wr, NULL);
}

void
fad_internal_mac_y(const double *x, const double y, const size_t n, double *wr, double *wi) {
  enum { C = 256 };
  double yb[C];
  size_t j, l;
  for (l = 0; l < (size_t)C; l++) yb[l] = y;
  for (j = 0; j < n; j += C) p_mac(x + j, yb, (n - j < (size_t)C) ? (n - j) : (size_t)C, wr + j, wi + j);
}

void
fad_internal_taylor_y(const double *x, const double y, const size_t n, double *wr, double *wi) {
  enum { C = 256 };
  double yb[C], D0[C];
  size_t j, l;
  for (l = 0; l < (size_t)C; l++) yb[l] = y;
  for (j = 0; j < n; j += C) {
    const size_t m = (n - j < (size_t)C) ? (n - j) : (size_t)C;
    p_weid_axis(x + j, yb, m, wr + j, D0); /* y < FAD_Y_AXIS: on the real axis */
    p_taylor(x + j, yb, D0, m, wr + j, wi + j);
  }
}

void
fad_internal_add_E(const double *x, const double y, const size_t n, double *wr, double *wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) {
    double Er, Ei;
    p_E(x[l], y, zm, &Er, &Ei);
    wr[l] += Er;
    wi[l] += Ei;
  }
}

int
fad_internal_E_negligible(const double x, const double y) {
  const double xc = cap500(x), yc = cap500(y);
  return p_E_negligible(xc, yc, xc * xc + yc * yc) != 0;
}

/* non-finite inputs: limits where they exist (|z| -> inf in the closed upper half plane and
 * x -> +-inf at finite y: w -> 0, Im w with the sign of x; z -> -i inf: +inf); NaN where
 * there is no limit (x - i inf with x != 0, inf - i inf) or the input is NaN.
 * Tests on the bits and NaN from kept operands (inf - inf): also with -ffinite-math-only,
 * which folds x != x, isinf, x - x and y * 0, and with -fno-signed-zeros */
static void
fix_nonfinite(const double x1, const double y1, double *wr, double *wi) {
  const double x = fad_arg(x1), y = fad_arg(y1);
  const int    x0 = (as_u64(x) << 1) == 0; /* x = +-0 */
  if (fad_isnan_bits(x) || fad_isnan_bits(y)) {
    *wr = *wi = x + y; /* NaN */
    if (x0)
      *wi = fad_signed_zero(x); /* w(iy) is real for every y (as the MIT package): Im = +-0 */
  } else if (fad_nonfinite_bits(x) && fad_nonfinite_bits(y) && y < 0.0) {
    *wr = *wi = fad_opaque(x) - x; /* NaN */
  } else if (y >= 0.0 || fad_nonfinite_bits(x)) {
    *wr = 0.0;
    *wi = fad_signed_zero(x);
  } else if (x0) { /* y = -inf on the imaginary axis: w(-iy) = erfcx(-y) -> +inf */
    *wr = as_f64(FAD_EXP_BITS ^ fad_opaque_zero_x()); /* +inf */
    *wi = fad_signed_zero(x);
  } else {                     /* y = -inf, x finite nonzero: |w| -> inf with an oscillating phase */
    *wr = *wi = fad_opaque(y) + fad_opaque(-y); /* NaN (y * 0.0 would be folded to 0) */
  }
}

/* ------------------------- selection by index lists, for fad_fixed_y.c ---- */

/* index lists of the points of each class, built in one pass, 8 lanes per step: the low
 * byte of the 8 codes is packed in one 64-bit word, and the lane mask of class c is
 * extracted with a multiply (bit c of every byte -> 8-bit mask) */
FAD_INLINE unsigned int
popcount8(const unsigned int m0) {
  unsigned int m = m0 - ((m0 >> 1) & 0x55u);
  m              = (m & 0x33u) + ((m >> 2) & 0x33u);
  return (m + (m >> 4)) & 0x0Fu;
}

/* code[] must be zero past n up to a multiple of 8 */
void
fad_internal_sel_build(const uint64_t *FAD_RESTRICT code, const size_t n, const uint64_t used, fad_selection *s) {
  size_t       k[FAD_SEL_NCLASS] = {0, 0, 0, 0, 0}, l;
  unsigned int j, c;
  for (l = 0; l < n; l += 8) {
    uint64_t w = 0;
    FAD_UNROLL
    for (j = 0; j < 8; j++) w |= (code[l + j] & 0xFFu) << (8 * j);
    for (c = 0; c < FAD_SEL_NCLASS; c++) {
      const unsigned int m =
          (unsigned int)((((w >> c) & UINT64_C(0x0101010101010101)) * UINT64_C(0x0102040810204080)) >> 56);
      if ((used >> c) & 1u) {
#if defined(FAD_SEL_AVX512) || defined(FAD_SEL_AVX2)
        s[c].mk[l / 8] = (unsigned char)m;
#elif FAD_SEL_IDX8
        { /* 8 lane indices at once (vectorizable); past popcount: overwritten next */
          const unsigned char *p = fad_lanes[m];
          unsigned int         t[8];
          for (j = 0; j < 8; j++) t[j] = (unsigned int)l + p[j];
          memcpy(s[c].idx + k[c], t, sizeof t);
        }
#else
        if (m) { /* one lane at a time; past popcount: overwritten next */
          const unsigned char *p = fad_lanes[m];
          for (j = 0; j < 8; j++) s[c].idx[k[c] + j] = (unsigned int)l + p[j];
        }
#endif
        k[c] += popcount8(m);
      }
    }
  }
  for (c = 0; c < FAD_SEL_NCLASS; c++) {
    s[c].count   = k[c];
    s[c].ngroups = (n + 7) / 8;
  }
}

#if defined(FAD_SEL_AVX512)
/* AVX-512: compress / expand in registers, masked loads and stores at the user arrays */
void
fad_internal_sel_pack(const fad_selection *s, const double *src, double *dst) {
  size_t g, k = 0;
  for (g = 0; g < s->ngroups; g++) {
    const __mmask8 m = (__mmask8)s->mk[g];
    if (!m)
      continue;
    _mm512_storeu_pd(dst + k, _mm512_maskz_compress_pd(m, _mm512_maskz_loadu_pd(m, src + 8 * g)));
    k += popcount8(m);
  }
}
void
fad_internal_sel_unpack(const fad_selection *s, const double *src, double *dst) {
  size_t g, k = 0;
  for (g = 0; g < s->ngroups; g++) {
    const __mmask8 m = (__mmask8)s->mk[g];
    if (!m)
      continue;
    _mm512_mask_storeu_pd(dst + 8 * g, m, _mm512_maskz_expand_pd(m, _mm512_loadu_pd(src + k)));
    k += popcount8(m);
  }
}
#elif defined(FAD_SEL_AVX2)
/* AVX2: 4 lanes at a time; pack = left-pack permutation, unpack = its inverse, both from
 * 16-entry tables of 32-bit lane indices (vpermd), masked load / store at the user arrays */
static const int fad_sel_cmp[16][8] = {
    {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 0, 1, 0, 1, 0, 1}, {2, 3, 2, 3, 2, 3, 2, 3}, {0, 1, 2, 3, 0, 1, 0, 1},
    {4, 5, 4, 5, 4, 5, 4, 5}, {0, 1, 4, 5, 0, 1, 0, 1}, {2, 3, 4, 5, 0, 1, 0, 1}, {0, 1, 2, 3, 4, 5, 0, 1},
    {6, 7, 6, 7, 6, 7, 6, 7}, {0, 1, 6, 7, 0, 1, 0, 1}, {2, 3, 6, 7, 0, 1, 0, 1}, {0, 1, 2, 3, 6, 7, 0, 1},
    {4, 5, 6, 7, 0, 1, 0, 1}, {0, 1, 4, 5, 6, 7, 0, 1}, {2, 3, 4, 5, 6, 7, 0, 1}, {0, 1, 2, 3, 4, 5, 6, 7}};
static const int fad_sel_exp[16][8] = {
    {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 2, 3, 0, 1, 0, 1},
    {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 2, 3, 0, 1}, {0, 1, 0, 1, 2, 3, 0, 1}, {0, 1, 2, 3, 4, 5, 0, 1},
    {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 2, 3}, {0, 1, 0, 1, 0, 1, 2, 3}, {0, 1, 2, 3, 0, 1, 4, 5},
    {0, 1, 0, 1, 0, 1, 2, 3}, {0, 1, 0, 1, 2, 3, 4, 5}, {0, 1, 0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5, 6, 7}};
FAD_INLINE __m256i
sel_lanes(const unsigned int m) {
  return _mm256_set_epi64x(-(long long)((m >> 3) & 1u), -(long long)((m >> 2) & 1u), -(long long)((m >> 1) & 1u),
                           -(long long)(m & 1u));
}
void
fad_internal_sel_pack(const fad_selection *s, const double *src, double *dst) {
  size_t g, h, k = 0;
  for (g = 0; g < s->ngroups; g++) {
    const unsigned int m8 = s->mk[g];
    if (!m8)
      continue;
    for (h = 0; h < 2; h++) {
      const unsigned int m = (m8 >> (4 * h)) & 15u;
      if (!m)
        continue;
      {
        const __m256d v = _mm256_maskload_pd(src + 8 * g + 4 * h, sel_lanes(m));
        const __m256i p = _mm256_loadu_si256((const __m256i *)fad_sel_cmp[m]);
        _mm256_storeu_pd(dst + k, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(v), p)));
      }
      k += popcount8(m);
    }
  }
}
void
fad_internal_sel_unpack(const fad_selection *s, const double *src, double *dst) {
  size_t g, h, k = 0;
  for (g = 0; g < s->ngroups; g++) {
    const unsigned int m8 = s->mk[g];
    if (!m8)
      continue;
    for (h = 0; h < 2; h++) {
      const unsigned int m = (m8 >> (4 * h)) & 15u;
      if (!m)
        continue;
      {
        const __m256i p = _mm256_loadu_si256((const __m256i *)fad_sel_exp[m]);
        const __m256d v =
            _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(_mm256_loadu_pd(src + k)), p));
        _mm256_maskstore_pd(dst + 8 * g + 4 * h, sel_lanes(m), v);
      }
      k += popcount8(m);
    }
  }
}
#else
void
fad_internal_sel_pack(const fad_selection *s, const double *src, double *dst) {
  size_t i;
  for (i = 0; i < s->count; i++) dst[i] = src[s->idx[i]];
}
void
fad_internal_sel_unpack(const fad_selection *s, const double *src, double *dst) {
  size_t i;
  for (i = 0; i < s->count; i++) dst[s->idx[i]] = src[i];
}
#endif

/* ------------------------------------------------------------- chunk ---- */

enum { FAD_V_FULL = 0, FAD_V_RE = 1, FAD_V_FAST = 2 };

/* classes of points, in the order of their segments in the work arrays of a chunk */
enum { S_MAC = 0, S_TRAP, S_WEID, S_WEIDN, S_WINGE, S_WING, S_N };
/* code of a point. |z| < R: 1, + 2 for |z| < 1, + 4 for the trapezoidal rule (fast variant:
 * Taylor), + 8 for Weideman with y < 0. Wings: 0, or 2 where E counts */
static const unsigned char fad_code_of[S_N] = {3, 5, 1, 9, 2, 0};

/* evaluates the segments of points, the class c in [of[c], of[c + 1]); nt = points of the segment
 * S_TRAP to be evaluated (the others are padding) */
static void
eval_segments(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const unsigned int *of, const size_t nt,
              const int variant, const int general, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
#define FAD_SEG(c0, c1) x + of[c0], y + of[c0], (size_t)(of[c1] - of[c0])
#define FAD_OUT(c0) wr + of[c0], wi + of[c0]
  if (of[S_TRAP] > of[S_MAC])
    p_mac(FAD_SEG(S_MAC, S_TRAP), FAD_OUT(S_MAC));
  if (variant == FAD_V_FAST) { /* one Weideman pass, then Taylor on the points near the axis */
    if (of[S_WINGE] > of[S_TRAP])
      p_weid_axis(FAD_SEG(S_TRAP, S_WINGE), FAD_OUT(S_TRAP));
    if (nt) {
      double D0[FAD_WORK] FAD_ALIGN64;
      memcpy(D0, wi + of[S_TRAP], nt * sizeof(double));
      p_taylor(x + of[S_TRAP], y + of[S_TRAP], D0, nt, FAD_OUT(S_TRAP));
    }
  } else {
    if (nt && variant == FAD_V_RE)
      p_trap_re(x + of[S_TRAP], y + of[S_TRAP], nt, FAD_OUT(S_TRAP));
    else if (nt)
      p_trap(x + of[S_TRAP], y + of[S_TRAP], nt, FAD_OUT(S_TRAP));
    if (of[S_WINGE] > of[S_WEID])
      p_weid(FAD_SEG(S_WEID, S_WINGE), FAD_OUT(S_WEID));
  }
  if (of[S_WINGE] > of[S_WEIDN])
    p_reflect(FAD_SEG(S_WEIDN, S_WINGE), general, FAD_OUT(S_WEIDN));
  if (of[S_N] > of[S_WINGE])
    p_wing(FAD_SEG(S_WINGE, S_N), FAD_OUT(S_WINGE));
  if (of[S_WING] > of[S_WINGE])
    p_ewing(FAD_SEG(S_WINGE, S_WING), general, FAD_OUT(S_WINGE));
#undef FAD_SEG
#undef FAD_OUT
}

/* E terms on some of the points of a chunk in the wings (those with a code), moved to work arrays */
static void
ewing_some(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const uint64_t *FAD_RESTRICT cd, const size_t n,
           const int general, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  double       px[FAD_WORK] FAD_ALIGN64, py[FAD_WORK] FAD_ALIGN64, pr[FAD_WORK] FAD_ALIGN64, pi[FAD_WORK] FAD_ALIGN64;
  unsigned int idx[FAD_WORK];
  size_t       l, k = 0;
  for (l = 0; l < n; l++) {
    idx[k] = (unsigned int)l;
    k += (size_t)(cd[l] != 0);
  }
  for (l = 0; l < (size_t)FAD_LANES; l++) {
    px[k + l] = FAD_PAD_X;
    py[k + l] = FAD_PAD_Y;
    pr[k + l] = pi[k + l] = 0.0;
  }
  for (l = 0; l < k; l++) {
    px[l] = x[idx[l]];
    py[l] = y[idx[l]];
    pr[l] = wr[idx[l]];
    pi[l] = wi[idx[l]];
  }
  p_ewing(px, py, (k + (FAD_LANES - 1)) & ~(size_t)(FAD_LANES - 1), general, pr, pi);
  for (l = 0; l < k; l++) {
    wr[idx[l]] = pr[l];
    wi[idx[l]] = pi[l];
  }
}

/* chunk of one class (code c), |z| < R: in place */
static void
eval_one_class(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const unsigned int c,
               const int variant, const int general, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  if (c & 2u)
    p_mac(x, y, n, wr, wi);
  else if (variant == FAD_V_FAST) {
    p_weid_axis(x, y, n, wr, wi);
    if (c & 4u) {
      double D0[FAD_CHUNK] FAD_ALIGN64;
      memcpy(D0, wi, n * sizeof(double));
      p_taylor(x, y, D0, n, wr, wi);
    }
  } else if (!(c & 4u))
    p_weid(x, y, n, wr, wi);
  else if (variant == FAD_V_RE)
    p_trap_re(x, y, n, wr, wi);
  else
    p_trap(x, y, n, wr, wi);
  if (c & 8u)
    p_reflect(x, y, n, general, wr, wi);
}

/* chunk of several classes: one stable partition into the segments of the work arrays (a counting
 * sort on the codes), the kernels, and back. Every segment is padded to whole vectors.
 * A full chunk is counted and moved in 4 interleaved streams: with one stream, runs of points of
 * the same class wait for the previous update of their counter */
static void
eval_mixed(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const uint64_t *FAD_RESTRICT cd, const size_t n,
           const int variant, const int general, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  enum { SUB = FAD_CHUNK / 4 };
  double       px[FAD_WORK] FAD_ALIGN64, py[FAD_WORK] FAD_ALIGN64, pr[FAD_WORK] FAD_ALIGN64, pi[FAD_WORK] FAD_ALIGN64;
  unsigned int pos[FAD_CHUNK] FAD_ALIGN64, cn[4][16] = {{0}}, of[S_N + 1], nt = 0, t = 0, c, q;
  const unsigned int ns = n == (size_t)FAD_CHUNK ? 4 : 1;
  size_t             l;
  if (ns == 4)
    for (l = 0; l < (size_t)SUB; l++) {
      cn[0][cd[l]]++;
      cn[1][cd[SUB + l]]++;
      cn[2][cd[2 * SUB + l]]++;
      cn[3][cd[3 * SUB + l]]++;
    }
  else
    for (l = 0; l < n; l++) cn[0][cd[l]]++;
  for (c = 0; c < S_N; c++) { /* counts -> first positions */
    const unsigned int code = fad_code_of[c];
    of[c]                   = t;
    for (q = 0; q < ns; q++) {
      const unsigned int k = cn[q][code];
      cn[q][code]          = t;
      t += k;
    }
    if (c == S_TRAP)
      nt = t - of[c];
    /* padding, before the points: the excess is overwritten by the next segment */
    for (l = 0; l < (size_t)FAD_LANES; l++) {
      px[t + l] = FAD_PAD_X;
      py[t + l] = FAD_PAD_Y;
    }
    t = (t + (FAD_LANES - 1)) & ~(unsigned int)(FAD_LANES - 1);
  }
  of[S_N] = t;
#define FAD_MOVE(q, i)                       \
  do {                                       \
    const size_t       i_ = (i);             \
    const unsigned int p_ = cn[q][cd[i_]]++; \
    pos[i_]               = p_;              \
    px[p_]                = x[i_];           \
    py[p_]                = y[i_];           \
  } while (0)
  if (ns == 4)
    for (l = 0; l < (size_t)SUB; l++) {
      FAD_MOVE(0, l);
      FAD_MOVE(1, SUB + l);
      FAD_MOVE(2, 2 * SUB + l);
      FAD_MOVE(3, 3 * SUB + l);
    }
  else
    for (l = 0; l < n; l++) FAD_MOVE(0, l);
#undef FAD_MOVE
  /* trapezoidal points: the last ones with their padding, unless trap_tail takes them in half a
   * vector */
  if ((nt & (FAD_LANES - 1)) > FAD_LANES / 2)
    nt = (nt + (FAD_LANES - 1)) & ~(unsigned int)(FAD_LANES - 1);
  eval_segments(px, py, of, nt, variant, general, pr, pi);
  for (l = 0; l < n; l++) {
    wr[l] = pr[pos[l]];
    wi[l] = pi[pos[l]];
  }
}

/* fast variant, every point with 1 <= |z| < R: the Weideman pass (and the reflection) in place,
 * only the points of the Taylor kernel are moved */
static void
eval_core_fast(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const uint64_t *FAD_RESTRICT cd,
               const size_t n, const int reflect, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  double px[FAD_WORK] FAD_ALIGN64, py[FAD_WORK] FAD_ALIGN64, D0[FAD_WORK] FAD_ALIGN64, pr[FAD_WORK] FAD_ALIGN64,
      pi[FAD_WORK] FAD_ALIGN64;
  unsigned int idx[FAD_WORK];
  size_t       l, k = 0;
  p_weid_axis(x, y, n, wr, wi);
  for (l = 0; l < n; l++) {
    idx[k] = (unsigned int)l;
    k += (size_t)((cd[l] >> 2) & 1u);
  }
  for (l = 0; l < k; l++) {
    px[l] = x[idx[l]];
    py[l] = y[idx[l]];
    D0[l] = wi[idx[l]];
  }
  if (reflect)
    p_reflect(x, y, n, 0, wr, wi);
  if (k)
    p_taylor(px, py, D0, k, pr, pi);
  for (l = 0; l < k; l++) {
    wr[idx[l]] = pr[l];
    wi[idx[l]] = pi[l];
  }
}

/* Codes of a chunk, n <= FAD_CHUNK, from the sign bits of differences: subtractions, shifts and
 * 64-bit logic only, which every compiler vectorizes on every target (GCC 13 and 16 do not vectorize
 * short loops on masks from comparisons). A difference has the sign of the comparison also when it
 * is tiny (gradual underflow is not needed: the constants are not small).
 * In the wings E can count only for y < -0.1 or |y| < FAD_Y_STOKES. It is left out where 2|E| <
 * 2^-55 times both components of w, which are at least |y| / (sqrt(pi) |z|^2) there (y^2 < x^2). The
 * test is done as far as the chunk needs it, level (constant at every call site):
 *   0: no test: enough if the chunk has no point of those two kinds;
 *   1: for y < -0.1: x^2 - (1.004 y)^2 > 43 (the worst point is z = 7.3 - 3.2i);
 *   2: for any point: (x^2 - y^2) log2(e) > 56 + log2(sqrt(pi) |z|^2) - log2 |y|, with log2 |y| >=
 *      (exponent field of y) - 1023 and log2(sqrt(pi) |z|^2) <= 6.4 + 0.008 |z|^2 log2(e) (tangent
 *      at 125). The last term is joined to the first one, (x^2 - (1.008 y)^2) 0.992 log2(e), which
 *      is rounded to an integer by the shifter: the test is made on the bits v (sign bit set: far
 *      below 0). For y = 0 and y subnormal it means E < 2^-1080, which rounds to 0.
 * The differences of squares are written as products: both tests hold up to the overflow threshold,
 * without inf - inf.
 * any, all: or, and of the codes. Sign bits: more = some points need a higher level; far = E counts
 * at some points with |z|^2 >= FAD_E_R2IN; nonfin, small: see below */
typedef struct {
  uint64_t any, all, nonfin, small, more, far;
} chunk_flags;
FAD_INLINE void
classify(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const double ylim, const int level,
         uint64_t *FAD_RESTRICT cd, chunk_flags *f) {
  const double R2 = FAD_RADIUS * FAD_RADIUS, log2e = 1.44269504088896338700e+00;
  uint64_t     any = 0, all = ~(uint64_t)0, nonfin = 0, small = 0, more = 0, far = 0;
  size_t       l;
  for (l = 0; l < n; l++) {
    const double   ac = cap_arr(x[l]), bc = cap_arr(y[l]);
    const double   r2   = ac * ac + bc * bc;
    const uint64_t core = as_u64(r2 - R2), mac = as_u64(r2 - FAD_MAC_R2), low = as_u64(bc - ylim);
    const uint64_t below = as_u64(y[l] + FAD_Y_AXIS), axis = as_u64(bc - FAD_Y_STOKES);
    uint64_t       e = 0, c;
    if (level == 0)
      more |= ~core & (below | axis);
    else if (level == 1) {
      e = ~core & below & as_u64((ac - 1.004 * bc) * (ac + 1.004 * bc) - 43.0);
      more |= ~core & axis;
    } else {
      const uint64_t v = as_u64(FAD_FMA((ac - 1.008 * bc) * (ac + 1.008 * bc), 0.992 * log2e, fad_shifter - 64.0));
      e                = ~core & (below | axis) & (v | (v + (as_u64(bc) >> 52) - (as_u64(fad_shifter) + 1023u)));
    }
    if (level)
      far |= e & ~as_u64(r2 - FAD_E_R2IN);
    c = (core >> 63) | (((mac | e) >> 63) << 1) | (((core & ~mac & low) >> 63) << 2) |
        (((core & ~mac & ~low & as_u64(y[l])) >> 63) << 3);
    cd[l] = c;
    any |= c;
    all &= c;
    /* inf, NaN and huge finite z (r2 >= 2^1000, inf or NaN), from the bits: bit 63 of (bits >> 1) +
     * 2^63 - (bits of 2^1000 >> 1) is set exactly for bits >= those of 2^1000, any NaN included */
    nonfin |= (as_u64(r2) >> 1) + UINT64_C(0x40C8000000000000);
    small |= as_u64(ac - FAD_X_TINY); /* x = 0 or |x| < 2^-1000 */
  }
  f->any    = any;
  f->all    = all;
  f->nonfin = nonfin;
  f->small  = small;
  f->more   = more;
  f->far    = far;
}

/* level of classify for one point, as bits: 1, 2 */
FAD_INLINE uint64_t
level_of(const double x, const double y) {
  const uint64_t wing = ~as_u64(r2_arr(x, y) - FAD_RADIUS * FAD_RADIUS);
  return ((wing & as_u64(y + FAD_Y_AXIS)) >> 63) | (((wing & as_u64(fabs(y) - FAD_Y_STOKES)) >> 63) << 1);
}

/* one chunk. The level of the classification is guessed from the first point and from one in 64 of
 * the others; it is raised when it was not enough */
static void
eval_chunk(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const int variant,
           double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const double ylim = variant == FAD_V_FAST ? FAD_Y_AXIS : FAD_TRAP_YMAX;
  uint64_t     cd[FAD_CHUNK] FAD_ALIGN64, any, all, lv = level_of(x[0], y[0]);
  chunk_flags  f = {0, 0, 0, 0, 0, 0};
  int          general;
  size_t       l;
  for (l = 63; l < n; l += 64) lv |= level_of(x[l], y[l]);
  if (lv == 0)
    classify(x, y, n, ylim, 0, cd, &f);
  if (lv == 1 || (f.more >> 63))
    classify(x, y, n, ylim, 1, cd, &f);
  if (lv >= 2 || (f.more >> 63))
    classify(x, y, n, ylim, 2, cd, &f);
  any = f.any;
  all = f.all;
  /* general: E terms outside the range of p_E_in, |z|^2 >= FAD_E_R2IN or 2xy subnormal (only with 0
   * < |x| < 2^-1000: x = +-0 is harmless) */
  general = (int)(f.far >> 63);
  if ((f.small >> 63) && (any & 14u))
    for (l = 0; l < n; l++) general |= fabs(x[l]) < FAD_X_TINY && fabs(x[l]) > 0.0;

  if (!(any & 1u)) { /* wings: the series in place, then E on the points that need it */
    p_wing(x, y, n, wr, wi);
    if (all)
      p_ewing(x, y, n, general, wr, wi);
    else if (any)
      ewing_some(x, y, cd, n, general, wr, wi);
  } else if (any == all)
    eval_one_class(x, y, n, (unsigned int)any, variant, general, wr, wi);
  else if (variant == FAD_V_FAST && !general && (all & 1u) && !(any & 2u))
    eval_core_fast(x, y, cd, n, (int)(any >> 3), wr, wi);
  else
    eval_mixed(x, y, cd, n, variant, general, wr, wi);

  if (f.nonfin >> 63) /* the non-finite points, one by one */
    for (l = 0; l < n; l++)
      if (fad_nonfinite_bits(x[l]) || fad_nonfinite_bits(y[l]))
        fix_nonfinite(x[l], y[l], wr + l, wi + l);

  if ((f.small >> 63) && variant != FAD_V_RE) /* x = +-0: Im w = x */
    fad_zero_x_im(x, n, wi);
}

void
fad_any_z_eval(const double *x, const double *y, const size_t n, double *wr, double *wi) {
  size_t j;
  for (j = 0; j < n; j += FAD_CHUNK) {
    const size_t m = (n - j < FAD_CHUNK) ? (n - j) : FAD_CHUNK;
    eval_chunk(x + j, y + j, m, FAD_V_FULL, wr + j, wi + j);
  }
}

/* fast variant: in 1 <= |z| < R the 11/12 method, Weideman for |Im z| >= FAD_Y_AXIS and
 * Weideman on the real axis + Taylor in iy + E below; the other regions as fad_any_z_eval */
void
fad_any_z_eval_fast(const double *x, const double *y, const size_t n, double *wr, double *wi) {
  size_t j;
  for (j = 0; j < n; j += FAD_CHUNK) {
    const size_t m = (n - j < FAD_CHUNK) ? (n - j) : FAD_CHUNK;
    eval_chunk(x + j, y + j, m, FAD_V_FAST, wr + j, wi + j);
  }
}

/* Re w only: same regions and kernels; in the trapezoidal region (the most expensive one)
 * the Im sums are not formed; elsewhere Im comes almost for free and is discarded */
void
fad_any_z_re_eval(const double *x, const double *y, const size_t n, double *wr) {
  double wi[FAD_CHUNK] FAD_ALIGN64;
  size_t j;
  for (j = 0; j < n; j += FAD_CHUNK) {
    const size_t m = (n - j < FAD_CHUNK) ? (n - j) : FAD_CHUNK;
    eval_chunk(x + j, y + j, m, FAD_V_RE, wr + j, wi);
  }
}

/* ------------------------------------------------------------- scalar ---- */

/* Weideman, one value: 4 independent Goertzel chains in W = Z^4. The chains are written
 * as plain a + t*u1 - q*u2: compiled with contraction (-ffp-contract=fast) they become
 * FMAs, and explicit FAD_FMA() made GCC pack the four chains into one vector, ~25% slower.
 * Not inlined: inlined into fad_any_z_one, GCC 13 on SSE2 (no FMA) stops pairing the
 * chains in 2-wide vectors and the call gets ~25% slower; no effect with AVX2 / AVX-512. */
FAD_NOINLINE static void
weid_one(const double xj, const double yj, double *wr, double *wi) {
  const double L  = FAD_L;
  const double dr = L + yj, nr = L - yj, xx = xj * xj;
  const double inv = 1.0 / (dr * dr + xx);
  const double ir = dr * inv, ii = xj * inv;
  const double Zr = (nr * dr - xx) * inv, Zi = 2.0 * L * xj * inv;
  const double q1  = (nr * nr + xx) * inv;
  const double Z2r = Zr * Zr - Zi * Zi, Z2i = 2.0 * Zr * Zi;
  const double Z3r = Z2r * Zr - Z2i * Zi, Z3i = Z2r * Zi + Z2i * Zr;
  const double Wr = Z2r * Z2r - Z2i * Z2i, Wi = 2.0 * Z2r * Z2i;
  const double t = 2.0 * Wr, q2 = q1 * q1, q = q2 * q2;
  double       u1[4] = {0, 0, 0, 0}, u2[4] = {0, 0, 0, 0};
  double       Qr[4], Qi[4], pr, pi, i2r, i2i;
  unsigned int m, r;
  for (m = 0; m < FAD_N / 4; m++)
    for (r = 0; r < 4; r++) {
      const double u0 = FAD_A_TAB[4 * m + r] + t * u1[r] - q * u2[r];
      u2[r]           = u1[r];
      u1[r]           = u0;
    }
  for (r = 0; r < 4; r++) {
    Qr[r] = u1[r] - Wr * u2[r];
    Qi[r] = Wi * u2[r];
  }
  /* A[4m + r] has degree 4(K-1-m) + (3-r): chain r is multiplied by Z^(3-r) */
  pr  = Qr[3] + (Qr[2] * Zr - Qi[2] * Zi) + (Qr[1] * Z2r - Qi[1] * Z2i) + (Qr[0] * Z3r - Qi[0] * Z3i);
  pi  = Qi[3] + (Qr[2] * Zi + Qi[2] * Zr) + (Qr[1] * Z2i + Qi[1] * Z2r) + (Qr[0] * Z3i + Qi[0] * Z3r);
  i2r = ir * ir - ii * ii;
  i2i = 2.0 * ir * ii;
  *wr = 2.0 * (pr * i2r - pi * i2i) + FAD_INV_SQRT_PI * ir;
  *wi = 2.0 * (pr * i2i + pi * i2r) + FAD_INV_SQRT_PI * ii;
}

/* inlined: one_g is expanded twice (w and Re w), a call here costs ~2 ns per value */
FAD_INLINE void
wing_one(const double xj, const double yj, double *wr, double *wi) {
  const double ax = fabs(xj), s = ax > yj ? ax : yj, is = 1.0 / s;
  const double xs = xj * is, ys = yj * is, d2 = xs * xs + ys * ys;
  const double id = is / (d2 > 0.5 ? d2 : 0.5); /* flush-to-zero: see p_wing */
  const double rr = xs * id, ri = -ys * id;
  const double sr = rr * rr - ri * ri, si = 2.0 * rr * ri;
  const double t = 2.0 * sr, q = sr * sr + si * si;
  double       u1 = 0.0, u2 = 0.0, Pr, Pi;
  unsigned int k;
  for (k = 0; k < FAD_M; k++) {
    const double u0 = FAD_C_TAB[k] + t * u1 - q * u2;
    u2              = u1;
    u1              = u0;
  }
  Pr  = u1 - sr * u2;
  Pi  = si * u2;
  *wr = -FAD_INV_SQRT_PI * (rr * Pi + ri * Pr);
  *wi = +FAD_INV_SQRT_PI * (rr * Pr - ri * Pi);
}

/* one value, |z|^2 = r2 >= FAD_FAR7_R2 (no overflow: |x|, |y| < 2^500): the first MF = 7 terms of
 * the series, or 3 from FAD_FAR3_R2 on. With T terms the first one omitted, c_T |z|^(-2T), times
 * 2T + 1 (its weight in Re w for Im z -> 0), is below 2^-55 */
#define FAD_FAR7_R2 925.0
#define FAD_FAR3_R2 7.9e5
FAD_INLINE void
wing_far_one(const double xj, const double yj, const double r2, double *wr, double *wi) {
  const double inv = 1.0 / r2, rr = xj * inv, ri = -yj * inv; /* 1/z */
  const double sr = rr * rr - ri * ri, si = 2.0 * rr * ri;    /* 1/z^2 */
  double       Pr, Pi;
  if (r2 >= FAD_FAR3_R2) {
    const double qr = 0.5 + 0.75 * sr, qi = 0.75 * si;
    Pr = 1.0 + (sr * qr - si * qi);
    Pi = sr * qi + si * qr;
  } else {
    enum { MF = 7 };
    const double t = 2.0 * sr, q = sr * sr + si * si;
    double       u1 = 0.0, u2 = 0.0;
    unsigned int k;
    for (k = FAD_M - MF; k < FAD_M; k++) {
      const double u0 = FAD_C_TAB[k] + t * u1 - q * u2;
      u2              = u1;
      u1              = u0;
    }
    Pr = u1 - sr * u2;
    Pi = si * u2;
  }
  *wr = -FAD_INV_SQRT_PI * (rr * Pi + ri * Pr);
  *wi = +FAD_INV_SQRT_PI * (rr * Pr - ri * Pi);
}

/* Maclaurin series, one value: 4 Goertzel chains in W = zeta^4 (as weid_one) */
FAD_NOINLINE static void
mac_one(const double xj, const double yj, double *wr, double *wi) {
  /* 4 independent Goertzel chains in zeta = iz, each on a block of B consecutive degrees
   * (Q_r = sum_m c_{rB+m} zeta^m), w = Q_0 + zeta^B Q_1 + zeta^2B (Q_2 + zeta^B Q_3).
   * Chains on residues mod 4 (in zeta^4) cancel among themselves near zeta = -1 (z near
   * i y): the blocks of consecutive degrees do not. */
  enum { B = FAD_MAC_N / 4 };
  const double Zr = -yj, Zi = xj;
  const double t = 2.0 * Zr, q = Zr * Zr + Zi * Zi;
  double       u1[4] = {0, 0, 0, 0}, u2[4] = {0, 0, 0, 0};
  double       Qr[4], Qi[4], Pr = Zr, Pi = Zi, P2r, P2i, Ar, Ai, Cr, Ci;
  unsigned int m, r, e;
  for (m = 0; m < (unsigned int)B; m++)
    for (r = 0; r < 4; r++) {
      const double u0 = FAD_MAC_TAB[(3 - r) * B + m] + t * u1[r] - q * u2[r];
      u2[r]           = u1[r];
      u1[r]           = u0;
    }
  for (r = 0; r < 4; r++) {
    Qr[r] = u1[r] - Zr * u2[r];
    Qi[r] = Zi * u2[r];
  }
  /* zeta^B by binary powering (off the critical path of the chains) */
  {
    double Rr = 1.0, Ri = 0.0;
    for (e = (unsigned int)B; e; e >>= 1) {
      if (e & 1u) {
        const double tr = Rr * Pr - Ri * Pi;
        Ri              = Rr * Pi + Ri * Pr;
        Rr              = tr;
      }
      {
        const double tr = Pr * Pr - Pi * Pi;
        Pi              = 2.0 * Pr * Pi;
        Pr              = tr;
      }
    }
    Pr = Rr;
    Pi = Ri;
  }
  P2r = Pr * Pr - Pi * Pi;
  P2i = 2.0 * Pr * Pi;
  Ar  = Qr[0] + (Pr * Qr[1] - Pi * Qi[1]);
  Ai  = Qi[0] + (Pr * Qi[1] + Pi * Qr[1]);
  Cr  = Qr[2] + (Pr * Qr[3] - Pi * Qi[3]);
  Ci  = Qi[2] + (Pr * Qi[3] + Pi * Qr[3]);
  *wr = Ar + (P2r * Cr - P2i * Ci);
  *wi = Ai + (P2r * Ci + P2i * Cr);
  if (xj == 0.0)
    *wi = xj; /* Im w(iy) = 0 with the sign of x (odd in x); see also one_g */
}

/* Trapezoidal rule, one value, vectorized inside the call (the array kernel vectorizes
 * across points, here there is one point): the nodes go 4 per lane group (padded with zero
 * terms), the 4 denominators of a lane share one division (as FAD_TRAP_DIVGROUP 4), and
 * exp, sin, cos of E = exp(-z^2) and of q = exp(2 pi i z / h) are evaluated together in
 * 2 lanes. Fixed-size loops over 2 or 4 lanes: the compiler maps them to SSE2 / AVX /
 * NEON / SVE vectors (128 or 256 bit, never the slow 512-bit division).
 * KEEP: as p_E_g (two_sum) and trap_lane_g (shifter, a/h - k, aa - t^2) */
FAD_INLINE void
trap_one_g(const double x, const double y, const int im, const uint64_t zm, double *wr, double *wi) {
  enum { G = FAD_TNP / 4 };
  const int     sc = 1; /* KEEPS: scalar barrier outside the loops over the lanes, KEEP in them */
  const double  sy = fad_sign(y);
  const double  xp = sy * x, b = sy * y, a = fabs(xp);
  const double  sx = as_f64(as_u64(1.0) | (as_u64(xp) & UINT64_C(0x8000000000000000))); /* +-1, also -0 */
  double        te[2], tp[2], me[2], sn[2], cs[2], gw[FAD_TNP], D[G][4], dd[G][4];
  double        p1, e1, p2, e2, ph, ph_lo, ex, bb, ex_lo, fi, modE, Er, Ei, qr, qi, Pr, Pi, dr, di, id, cr, ci;
  double        aa, ae2, b2, lm, lp, B2, r2, ah, ae, k, r, sr, ir, ii, sre, sim;
  uint64_t      mt, negm;
  const double *T2, *C;
  int           g, l;
  /* E = exp(-z'^2), phase and exponent in double-double (as p_E_in) */
  two_prod_g(b, b, sc, zm, &p1, &e1);
  two_prod_g(a, a, sc, zm, &p2, &e2);
  two_prod_g(2.0 * a, b, sc, zm, &ph, &ph_lo);
  ex    = KEEPS(p1 - p2);
  bb    = KEEPS(ex - p1);
  ex_lo = (KEEPS(p1 - KEEPS(ex - bb)) + KEEPS(-p2 - bb)) + (e1 - e2);
  /* a/h = k + r, |r| <= 1/2 */
  two_prod_g(a, FAD_TINVH_HI, sc, zm, &ah, &ae);
  k  = KEEPS(KEEPS(ah + fad_shifter) - fad_shifter);
  r  = (KEEPS(ah - k) + ae) + a * FAD_TINVH_LO;
  mt = FAD_MASK(b < a) & FAD_MASK(fabs(r) >= 0.25);
  sr = sel(mt, 1.0, -1.0);
  /* lane 0: E, lane 1: q */
  te[0] = ex;
  te[1] = -FAD_T2PI_H * b;
  tp[0] = ph;
  tp[1] = FAD_TWO_PI * r;
  for (l = 0; l < 2; l++) me[l] = exp_in(te[l], 0, zm);
  for (l = 0; l < 2; l++) sincos_bf(tp[l], zm, &sn[l], &cs[l]);
  modE = me[0] * (1.0 + ex_lo);
  fi   = sn[0] + ph_lo * cs[0];
  Er   = modE * (cs[0] - ph_lo * sn[0]);
  Ei   = sel(FAD_MASK(fi == 0.0), 0.0, KEEP(-modE * fi));
  qr   = me[1] * cs[1];
  qi   = me[1] * sn[1];
  /* 2 E q / (q - s) */
  Pr = Er * qr - Ei * qi;
  Pi = Er * qi + Ei * qr;
  dr = qr - sr;
  di = qi;
  id = 2.0 / (dr * dr + di * di);
  cr = (Pr * dr + Pi * di) * id;
  ci = im ? (Pi * dr - Pr * di) * id : 0.0;
  /* sum over the nodes: lane l of group g holds node 4g + l */
  /* a^2 = aa + ae2 exactly: a^2 - t^2 is then exact near a node (Sterbenz), where the
   * weights and Im w (sum of g (r^2 - t^2)) would otherwise lose the rounding of a^2 */
  two_prod_g(a, a, sc, zm, &aa, &ae2);
  b2 = b * b;
  lm = ae2 - b2; /* d = (aa - t^2) + lm = a^2 - b^2 - t^2 */
  lp = ae2 + b2; /* r^2 - t^2 = (aa - t^2) + lp */
  r2 = aa + lp;
  B2 = (2.0 * a * b) * (2.0 * a * b);
  T2 = FAD_TP2[1u - (mt & 1u)]; /* mt: trapezoidal (row 0), else midpoint (row 1) */
  C  = FAD_TPC[1u - (mt & 1u)];
  for (g = 0; g < G; g++)
    for (l = 0; l < 4; l++) {
      const double d = (dd[g][l] = KEEP(aa - T2[4 * g + l])) + lm;
      D[g][l]        = FAD_FMA(d, d, B2);
    }
#if FAD_TNP == 16
  /* 1/D for 4 groups with one division per lane: 1/D_g = (product of the other 3) / (D_0 D_1 D_2 D_3) */
  {
    double iv[4][4];
    for (l = 0; l < 4; l++) {
      const double p01 = D[0][l] * D[1][l], p23 = D[2][l] * D[3][l];
      const double v = 1.0 / (p01 * p23), i01 = p23 * v, i23 = p01 * v;
      iv[0][l] = D[1][l] * i01;
      iv[1][l] = D[0][l] * i01;
      iv[2][l] = D[3][l] * i23;
      iv[3][l] = D[2][l] * i23;
    }
    for (g = 0; g < G; g++)
      for (l = 0; l < 4; l++) gw[4 * g + l] = C[4 * g + l] * iv[g][l];
  }
#else
  for (g = 0; g < G; g++)
    for (l = 0; l < 4; l++) gw[4 * g + l] = C[4 * g + l] / D[g][l];
#endif
  /* 4 partial sums (lane l: nodes l, 4 + l, ...), largest terms first */
  {
    double ar[4], ai[4];
    for (l = 0; l < 4; l++) ar[l] = gw[l] * (r2 + T2[l]);
    for (g = 1; g < G; g++)
      for (l = 0; l < 4; l++) ar[l] = FAD_FMA(gw[4 * g + l], r2 + T2[4 * g + l], ar[l]);
    sre = (ar[0] + ar[1]) + (ar[2] + ar[3]);
    sim = 0.0;
    if (im) {
      for (l = 0; l < 4; l++) ai[l] = gw[l] * (dd[0][l] + lp);
      for (g = 1; g < G; g++)
        for (l = 0; l < 4; l++) ai[l] = FAD_FMA(gw[4 * g + l], dd[g][l] + lp, ai[l]);
      sim = (ai[0] + ai[1]) + (ai[2] + ai[3]);
    }
  }
  ir   = FAD_T2H_PI * b * sre + cr;
  ii   = FAD_T2H_PI * a * sim + ci;
  negm = FAD_MASK(sy < 0.0);
  *wr  = sel(negm, 2.0 * Er - ir, ir);
  if (!im)
    return;
  /* back to z' (conjugate if a' < 0), then to z (reflection if y < 0) */
  ii  = sx * ii;
  Ei  = sx * Ei;
  *wi = sel(negm, 2.0 * Ei - ii, ii);
}
FAD_NOINLINE FAD_ONE_VEC static void
trap_one(const double x, const double y, double *wr, double *wi) {
  trap_one_g(x, y, 1, fad_opaque_zero(), wr, wi);
}
FAD_NOINLINE FAD_ONE_VEC static double
trap_one_re(const double x, const double y) {
  double r, unused;
  trap_one_g(x, y, 0, fad_opaque_zero(), &r, &unused);
  return r;
}

/* w = 2E - u for one value, Im z < 0, z' = x + iy, r2 as in efix_is_special */
FAD_INLINE void
efix_neg_one(const double x, const double y, const double r2, const double ur, const double ui, double *wr, double *wi) {
  const uint64_t zm = fad_opaque_zero();
  double         xm, ym;
  if (r2 <= FAD_E_R2IN && y >= FAD_Y_AXIS && !(fabs(x) < FAD_X_TINY)) { /* nearly always: no masks, no Stokes term */
    double Er, Ei;
    p_E_g(x, y, 1, 1, zm, &Er, &Ei);
    *wr = 2.0 * Er - ur;
    *wi = 2.0 * Ei - ui;
  } else if (efix_is_special(x, y, r2, &xm, &ym))
    efix_special(x, y, ur, ui, zm, wr, wi);
  else
    p_efix_one(x, y, -1.0, ur, ui, zm, wr, wi);
}

/* one value; re != 0: only *wr is needed (Re w), the trapezoidal region skips the Im sums */
FAD_INLINE void
one_g(const double a, const double b, const int re, double *wr, double *wi) {
  const int    neg = b < 0.0;
  const double xp  = neg ? -a : a;
  const double yp  = neg ? -b : b;
  /* |x| or |y| >= 2^500, inf or NaN (rare): wings or non-finite; below, |z|^2 cannot
   * overflow. With FAD_BIT_TESTS integer tests on the bits (|v| as unsigned, NaN above
   * inf) */
#if FAD_BIT_TESTS
  const uint64_t b500 = UINT64_C(0x5F30000000000000); /* bits of 2^500 */
  const int      big  = (as_u64(xp) & ~FAD_SIGN_BIT) >= b500 || (as_u64(yp) & ~FAD_SIGN_BIT) >= b500;
#else
  const int big = !(fabs(xp) < 0x1p500) || !(yp < 0x1p500);
#endif
  double ur, ui, r2 = 0x1p1000; /* big: only compared, always beyond the limits */
  if (big && (fad_nonfinite_bits(a) || fad_nonfinite_bits(b))) {
    fix_nonfinite(a, b, wr, wi);
    return;
  }
  if (!big) {
    r2 = xp * xp + yp * yp;
    if (r2 < FAD_MAC_R2) {
      mac_one(a, b, wr, wi); /* on z itself */
#if FAD_ZERO_SIGN_ONE
      if ((as_u64(a) << 1) == 0)
        *wi = fad_signed_zero(a); /* Im w(iy) = +-0 from the bits: also with -fno-signed-zeros
                                   * (here and not in mac_one, whose vectorized code on SVE
                                   * would change) */
#endif
      return;
    }
    if (r2 < FAD_RADIUS * FAD_RADIUS) {
      if (yp < FAD_TRAP_YMAX) { /* reflection inside */
        if (re)
          *wr = trap_one_re(a, b);
        else
          trap_one(a, b, wr, wi);
        return;
      }
      weid_one(xp, yp, &ur, &ui);
      if (!neg) {
        *wr = ur;
        *wi = ui;
      } else
        efix_neg_one(xp, yp, r2, ur, ui, wr, wi);
      if (!re && (as_u64(a) << 1) == 0)
        *wi = fad_signed_zero(a); /* Im w(+-0 + iy) = +-0, see fad_zero_x_im */
      return;
    }
    if (r2 >= FAD_FAR7_R2)
      wing_far_one(xp, yp, r2, &ur, &ui);
    else
      wing_one(xp, yp, &ur, &ui);
  } else
    wing_one(xp, yp, &ur, &ui);
  if (!(neg || yp < FAD_Y_AXIS)) {
    *wr = ur;
    *wi = ui;
  } else if (p_E_negligible(cap500(xp), cap500(yp), cap500(xp) * cap500(xp) + cap500(yp) * cap500(yp)) !=
             0) { /* E below 2^-60 of both components */
    *wr = neg ? -ur : ur;
    *wi = neg ? -ui : ui;
  } else if (neg)
    efix_neg_one(xp, yp, r2, ur, ui, wr, wi);
  else
    p_efix_one(xp, yp, 1.0, ur, ui, fad_opaque_zero(), wr, wi);
  if (!re && (as_u64(a) << 1) == 0)
    *wi = fad_signed_zero(a);
}

void
fad_any_z_one(const double a, const double b, double *wr, double *wi) {
  one_g(fad_arg(a), fad_arg(b), 0, wr, wi);
}

double
fad_any_z_re_one(const double a, const double b) {
  double wr, wi;
  one_g(fad_arg(a), fad_arg(b), 1, &wr, &wi);
  return fad_arg(wr);
}
