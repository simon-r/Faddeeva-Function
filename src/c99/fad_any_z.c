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
 * You should have received a copy of the GNU Lesser General Public License
 * along with this library; if not, see <https://www.gnu.org/licenses/>.
 *
 * SPDX-License-Identifier: LGPL-2.1-only
 */

/* Pure C99 Faddeeva function w(z) for arbitrary complex z. See fad_any_z.h for
 * the interface. No intrinsics, no target-specific code: see fad_config.h for
 * the portability notes. The file is also valid C++ (FAD_RESTRICT instead of
 * restrict).
 *
 * Regions, on z' = z (Im z >= 0) or -z (Im z < 0), z' = a' + i b, b >= 0:
 *   wings |z'| >= R       : Laplace asymptotic series (scaled 1/z), + E =
 * exp(-z^2) for b < 0.1 (Stokes term) unless E is negligible; |z| < 1 :
 * Maclaurin series sum (iz)^n / Gamma(n/2 + 1), on z itself (no reflection: the
 * series is entire and has no cancellation there); core, b >= YMAX       :
 * Weideman (1994), blocked Goertzel recurrence; core, elsewhere       :
 * modified trapezoidal / midpoint rule (Al Azah & Chandler-Wilde 2021), where
 * Re w is a sum of positive terms (no cancellation near the axis); fast variant
 * (fad_any_z_eval_fast): YMAX = 0.1 and, below, Weideman on the real axis +
 * Taylor in ib + E (the 11/12 method); Im z < 0              : w(z) = 2E -
 * w(-z) (wings, Weideman; inside the trapezoidal kernel). Arrays: each chunk is
 * classified (one 64-bit code per point), every class is packed into contiguous
 * buffers (index lists) and evaluated by a vectorizable kernel. */
#include "fad_any_z.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "fad_coeffs.h"
#include "fad_config.h"
#include "fad_internal.h"
#include "fad_lanes.h"
#include "fad_trap_coeffs.h"
#if defined(FAD_SEL_AVX512) || defined(FAD_SEL_AVX2)
#include <immintrin.h>
#endif

/* ------------------------------------------------------------ parameters ----
 */

#define FAD_TCAT_(a, b, c) a##b##c
#define FAD_TCAT(a, b, c) FAD_TCAT_(a, b, c)
#define FAD_TN (FAD_TRAP_N + 1) /* number of nodes */
#define FAD_TH FAD_TCAT(FAD_T, FAD_TRAP_N, _H)
#define FAD_TINVH_HI FAD_TCAT(FAD_T, FAD_TRAP_N, _INVH_HI)
#define FAD_TINVH_LO FAD_TCAT(FAD_T, FAD_TRAP_N, _INVH_LO)
#define FAD_T2H_PI FAD_TCAT(FAD_T, FAD_TRAP_N, _2H_PI)
#define FAD_T2PI_H FAD_TCAT(FAD_T, FAD_TRAP_N, _2PI_H)
#define FAD_TT2 FAD_TCAT(fad_t, FAD_TRAP_N, _Tt2)
#define FAD_TC FAD_TCAT(fad_t, FAD_TRAP_N, _Tc)
#define FAD_MT2 FAD_TCAT(fad_t, FAD_TRAP_N, _Mt2)
#define FAD_MC FAD_TCAT(fad_t, FAD_TRAP_N, _Mc)
#define FAD_TNP FAD_TCAT(FAD_T, FAD_TRAP_N, _NP) /* nodes padded to 4k (single value) */
#define FAD_TP2 FAD_TCAT(fad_t, FAD_TRAP_N, _P2)
#define FAD_TPC FAD_TCAT(fad_t, FAD_TRAP_N, _PC)

#define FAD_INV_SQRT_PI 0.5641895835477562869480794515607725858
#define FAD_TWO_SQRT_PI                                 \
  1.1283791670955125738961589031215451717 /* 2/sqrt(pi) \
                                           */
#define FAD_TWO_PI 6.2831853071795864769252867665590057684
#define FAD_CHUNK 512

/* |2xy| up to which the vectorized sin/cos reduction is accurate; beyond, libm
 */
#if FAD_HAVE_FMA
#define FAD_PHASE_MAX 1.0e15
#else
#define FAD_PHASE_MAX 1.6e6 /* k * P1 exact only for |k| < 2^20 */
#endif

/* code bits written by the classification */
#define FAD_SH_WING 0
#define FAD_SH_TRAP 1
#define FAD_SH_WEID 2
#define FAD_SH_MAC 3
#define FAD_SH_E 4
#define FAD_SH_FLIP 5
#define FAD_MAC_TAB (fad_mac_C + (FAD_MAC_NMAX - FAD_MAC_N))

/* index lists hold unsigned int; the chunk must fit the counters */
FAD_STATIC_ASSERT(FAD_CHUNK % 8 == 0 && FAD_CHUNK <= FAD_SEL_MAX, chunk_size);
FAD_STATIC_ASSERT(FAD_MAC_N % 4 == 0 && FAD_MAC_N <= FAD_MAC_NMAX, maclaurin_terms);

/* ------------------------------------------------------ bit-level helpers ----
 */

static const double fad_shifter = 6755399441055744.0; /* 1.5 * 2^52 */

/* bits of a double and back, opaque zero zm and value barrier fad_keep(v, zm):
 * see fad_internal.h. Every function that needs zm reads it once at entry,
 * outside the loops, and passes it down to the inlined helpers */
#define as_u64 fad_as_u64
#define as_f64 fad_as_f64
#define KEEP(v) fad_keep((v), zm)

/* condition -> all-ones / all-zeros mask, and m ? a : b. Bitwise on purpose:
 * GCC does not if-convert `c ? a : b` on doubles for targets without masked
 * instructions (SSE, AVX2, NEON), which then leaves the whole loop scalar. */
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

/* exact product a*b = *p + *e: FMA, or Dekker's splitting (overflows for
 * |a|,|b| > ~1e300: callers mask *e there). KEEP: with reassociation ta - (ta -
 * a) would become a, sp*a - a would become 2^27 a (also by FMA contraction),
 * and the error sum would be factored (ah*bh + ah*bl = ah*b) and cancel against
 * *p */
FAD_INLINE void
two_prod(const double a, const double b, const uint64_t zm, double *p, double *e) {
  *p = KEEP(a * b);
#if FAD_HAVE_FMA
  *e = fma(a, b, -*p);
#else
  {
    const double sp = 134217729.0; /* 2^27 + 1 */
    const double ta = KEEP(sp * a), ah = KEEP(ta - KEEP(ta - a)), al = a - ah;
    const double tb = KEEP(sp * b), bh = KEEP(tb - KEEP(tb - b)), bl = b - bh;
    *e = ((KEEP(ah * bh - *p) + ah * bl) + al * bh) + al * bl;
  }
#endif
}

/* floor(log2 |v|) + 1023 for v normal (0 for v = 0 or subnormal), as a double
 */
FAD_INLINE double
exponent_field(const double v) {
  return as_f64(((as_u64(v) >> 52) & 0x7FFu) | UINT64_C(0x4330000000000000)) - 4503599627370496.0;
}

/* |v| capped at 2^500: squares and products of capped values cannot overflow
 * (no spurious FE_OVERFLOW for |z| > 1e154); used where only comparisons depend
 * on them. cap500: always (single-value paths, no measurable cost); cap_arr:
 * array paths, only with FAD_CAP_HUGE=1 (it costs 3-9% there, see
 * fad_config.h), otherwise |v| */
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

/* ------------------------------------------------------------ exp, sincos ----
 */

/* branch-free exp, ~1 ulp; underflow to 0 and overflow to inf by clamping. 2^k
 * as 2^k1 2^k2 split in double arithmetic (no 64-bit arithmetic shift on AVX2 /
 * NEON). KEEP: the shifter roundings, the integers k, k1 they give (otherwise
 * the compiler substitutes k = kd - S and recombines the S terms, e.g. (kd + S)
 * - h1 with kd + S > 2^53 rounded), k - k1 and the first (exact) step of the
 * Cody-Waite reduction */
FAD_INLINE double
exp_bf(const double t0, const uint64_t zm) {
  const double log2e = 1.44269504088896338700e+00;
  const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
  double       t, kd, k, r, p, h1, k1, h2;
  t  = sel(FAD_MASK(t0 < -746.0), -746.0, t0);
  t  = sel(FAD_MASK(t > 710.0), 710.0, t);
  kd = KEEP(t * log2e + fad_shifter);
  k  = KEEP(kd - fad_shifter);
  r  = KEEP(t - k * ln2hi) - k * ln2lo;
  p  = 1.0 / 6227020800.0;
  p  = FAD_FMA(p, r, 1.0 / 479001600.0);
  p  = FAD_FMA(p, r, 1.0 / 39916800.0);
  p  = FAD_FMA(p, r, 1.0 / 3628800.0);
  p  = FAD_FMA(p, r, 1.0 / 362880.0);
  p  = FAD_FMA(p, r, 1.0 / 40320.0);
  p  = FAD_FMA(p, r, 1.0 / 5040.0);
  p  = FAD_FMA(p, r, 1.0 / 720.0);
  p  = FAD_FMA(p, r, 1.0 / 120.0);
  p  = FAD_FMA(p, r, 1.0 / 24.0);
  p  = FAD_FMA(p, r, 1.0 / 6.0);
  p  = FAD_FMA(p, r, 0.5);
  p  = FAD_FMA(p, r, 1.0);
  p  = FAD_FMA(p, r, 1.0);
  /* low mantissa bits of (k_i + shifter) hold k_i + 2^51; the 2^51 is shifted
   * out */
  h1 = KEEP(k * 0.5 + fad_shifter);
  k1 = KEEP(h1 - fad_shifter);
  h2 = KEEP(k - k1) + fad_shifter;
  return (p * as_f64((as_u64(h1) + 1023u) << 52)) * as_f64((as_u64(h2) + 1023u) << 52);
}

/* branch-free sin, cos: Cody-Waite by pi/2, fdlibm minimax kernels, |t| <=
 * FAD_PHASE_MAX. KEEP: the shifter and k, the first step of the reduction
 * without FMA, and the order of the compensated sum of cos (each partial sum,
 * else (1 - wc) - hz would become 0) */
FAD_INLINE void
sincos_bf(const double t, const uint64_t zm, double *s, double *c) {
  const double two_over_pi = 6.36619772367581382433e-01;
  const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
               S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
  const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
               C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
  const double kd = KEEP(t * two_over_pi + fad_shifter);
  const double k  = KEEP(kd - fad_shifter);
  double       r, r2, ps, sr, pc, hz, wc, cr, s0, c0;
  uint64_t     q, swap;
#if FAD_HAVE_FMA
  r = fma(-k, 1.57079632679489655800e+00, t);
  r = fma(-k, 6.12323399573676588613e-17, r);
  r = fma(-k, -1.4973849048591698e-33, r);
#else
  r = (KEEP(t - k * 1.57079632673412561417e+00) - k * 6.07710050650619224932e-11) - k * 2.02226624879595063154e-21;
#endif
  q    = (as_u64(kd) - as_u64(fad_shifter)) & 3u;
  r2   = r * r;
  ps   = S2 + r2 * (S3 + r2 * (S4 + r2 * (S5 + r2 * S6)));
  sr   = r + r * r2 * (S1 + r2 * ps);
  pc   = C1 + r2 * (C2 + r2 * (C3 + r2 * (C4 + r2 * (C5 + r2 * C6))));
  hz   = 0.5 * r2;
  wc   = KEEP(1.0 - hz);
  cr   = wc + KEEP(KEEP(KEEP(1.0 - wc) - hz) + r2 * r2 * pc);
  swap = (uint64_t)0 - (q & 1u);
  s0   = sel(swap, cr, sr);
  c0   = sel(swap, sr, cr);
  *s   = as_f64(as_u64(s0) ^ ((q & 2u) << 62));
  *c   = as_f64(as_u64(c0) ^ (((q + 1u) & 2u) << 62));
}

/* E = exp(-z^2) for z = x + iy, y^2 - x^2 and 2xy carried in double-double (FMA
 * or Dekker); libm != 0 uses libm sin/cos (huge phase). Where E under/overflows
 * or the products overflow, the low parts are masked; an overflowed |E| times a
 * zero phase factor gives a zero imaginary part, not inf * 0 = NaN (e.g. z =
 * -27.5 i). KEEP: two_sum of p1 - p2 (with reassociation bb would cancel and
 * the low part would lose its exactness) */
FAD_INLINE void
p_E(const double xj, const double yj, const int libm, const uint64_t zm, double *Er, double *Ei) {
  double   p1, e1, p2, e2, ph, ph_lo, ex, bb, ex_lo, modE, sn, cs, fi;
  uint64_t live, okph;
  two_prod(yj, yj, zm, &p1, &e1);
  two_prod(xj, xj, zm, &p2, &e2);
  two_prod(2.0 * xj, yj, zm, &ph, &ph_lo);
  ex    = KEEP(p1 - p2);
  bb    = KEEP(ex - p1);
  ex_lo = (KEEP(p1 - KEEP(ex - bb)) + KEEP(-p2 - bb)) + (e1 - e2);
  live  = FAD_MASK(ex >= -745.0) & FAD_MASK(ex <= 710.0);
  okph  = live & FAD_MASK(fabs(ph) < 1e300);
  ex_lo = sel(live, ex_lo, 0.0);
  ph    = sel(okph, ph, 0.0);
  ph_lo = sel(okph, ph_lo, 0.0);
  /* ex = NaN when y^2 and x^2 both overflow (|w| overflows or has no defined
   * phase, Im z < 0): NaN kept explicitly (bit test), with -ffinite-math-only
   * the comparisons in exp_bf may treat it as a number */
#if FAD_BIT_TESTS
  modE = sel((uint64_t)0 - (fad_nan_bit63(ex) >> 63), ex, exp_bf(ex, zm) * (1.0 + ex_lo));
#else
  modE = exp_bf(ex, zm) * (1.0 + ex_lo); /* NaN propagates through exp_bf in IEEE arithmetic */
#endif
  if (libm) {
    sn = sin(ph);
    cs = cos(ph);
  } else {
    sincos_bf(ph, zm, &sn, &cs);
  }
  fi  = sn + ph_lo * cs;
  *Er = modE * (cs - ph_lo * sn);
  /* KEEP: no effect on the value; without it GCC 13 for SVE2 with -ffast-math
   * stops with an internal compiler error on this select (also with the sources
   * before the barriers) */
  *Ei = sel(FAD_MASK(fi == 0.0), 0.0, KEEP(-modE * fi));
}

/* -------------------------------------------------------------- kernels ----
 */

/* Goertzel recurrence u_k = c_k + t u_{k+1} - q u_{k+2} over lanes [0, LANES)
 * of a block, the q u2 term off the dependence chain. Full blocks use the
 * compile-time trip count. */
/* Weideman (1994) on z' = sign(y) z (the reflection 2E - w for y < 0 is applied
 * afterwards by p_efix); blocked Goertzel recurrence. axis != 0 (fast variant):
 * points with Im z' < FAD_Y_AXIS are evaluated on the real axis, z' = sign(y)
 * x, for D(x') = Im w(x') (in wi; Re is not used), the input of the Taylor
 * kernel */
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

static void
p_weid(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
       double *FAD_RESTRICT wi) {
  weid_g(x, y, n, 0, wr, wi);
}

/* fast variant: all of 1 <= |z| < R in one pass, Im z' < FAD_Y_AXIS on the real
 * axis */
static void
p_weid_axis(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
            double *FAD_RESTRICT wi) {
  weid_g(x, y, n, 1, wr, wi);
}

/* Maclaurin series w(z) = sum_n c_n zeta^n, zeta = iz = -y + ix, c_n =
 * 1/Gamma(n/2 + 1), on z itself (any sign of y), |z| < 1; real coefficients:
 * blocked Goertzel recurrence. Down to subnormal x it gives Im w = 2x/sqrt(pi)
 * (1 - 2y + ...) and the sign of -0. */
static void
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
    FAD_GOERTZEL_BLOCK(FAD_MAC_TAB, FAD_MAC_N);
    /* Im w(+-0 + iy) = +-0 with the sign of x: x u2 gives it in IEEE
     * arithmetic; with -fno-signed-zeros (in -ffast-math) the sign of a zero
     * result is not kept, so for x = +-0 it is taken from the bits (same value
     * with the normal flags). Mask without 64-bit compares (they do not
     * vectorize on SSE2): bit 63 of ~v & (v - 1), v = the bits of |x| << 1, is
     * set only for v = 0 */
    for (l = 0; l < m; l++) {
      const double   xl = x[j + l];
      const uint64_t v  = as_u64(xl) << 1;
      const uint64_t z0 = (uint64_t)0 - ((~v & (v - 1u)) >> 63);
      wr[j + l]         = u1[l] + y[j + l] * u2[l]; /* u0 - conj(zeta) u1 */
      wi[j + l]         = sel(z0, fad_signed_zero(xl), xl * u2[l]);
    }
  }
}

/* modified trapezoidal (or midpoint) rule, one point; reflection and
 * conjugation inside. z' = sign(y) z, z1 = |a'| + i b; then w(z') = conj(w(z1))
 * if a' < 0 and w(z) = 2E - w(z') if y < 0. For z1 = a + ib, a, b >= 0, with
 * nodes t_k and weights c_k: w = (2ih/pi) z1 sum_k c_k / (z1^2 - t_k^2) + 2 E q
 * / (q - s),   q = exp(2 i pi z1 / h), s = +1 (trapezoidal nodes k h, c_0
 * halved) or -1 (midpoint nodes (k + 1/2) h). The rule is chosen per point so
 * that the nodes stay >= h/4 away from a (Al Azah & Chandler-Wilde 2021, rule
 * (10)): trapezoidal when b < a and frac(a/h) in [1/4, 3/4], midpoint
 * otherwise. With d_k = z1^2 - t_k^2, g_k = c_k / |d_k|^2, r2 = |z1|^2: Re(sum
 * part) = (2h/pi) b sum g_k (r2 + t_k^2)   -- positive terms: no cancellation
 * for small b Im(sum part) = (2h/pi) a sum g_k (r2 - t_k^2). The denominators
 * |d_k|^2 of 4 nodes share one division. The phase 2 pi a / h of q is taken as
 * 2 pi r with a/h = k + r, |r| <= 1/2, computed with an exact product and 1/h
 * in double-double (absolute phase error ~1e-16, not ~1e-14). KEEP: the shifter
 * and k, the exact a/h - k, and aa - t^2 for every node (with reassociation the
 * compiler would form the loop invariant aa + lm first, which loses the
 * exactness near the nodes) */
/* im = 0 (constant at every call site): Re w only, the Im sums are not formed
 */
FAD_INLINE void
trap_lane_g(const double x, const double y, const double eq, const int im, const uint64_t zm, double *wr, double *wi) {
  const double sy = fad_sign(y);
  const double xp = sy * x, b = sy * y, a = fabs(xp);
  const double sx = as_f64(as_u64(1.0) | (as_u64(xp) & UINT64_C(0x8000000000000000))); /* +-1, also -0 */
  double       Er, Ei, qs, qc, qr, qi, Pr, Pi, dr, di, id, cr, ci;
  double       aa, ae2, lm, lp, B2, r2, ah, ae, k, r, sr, ir, ii;
  uint64_t     mt, negm;
  int          j;
  double       sre = 0.0, sim = 0.0;
  /* sums term by term: sum g (r2 + t^2) has positive terms, and sum g (r2 -
   * t^2) is more accurate than r2 G - T (Im w near |z| ~ 1: kappa-scaled error
   * 14 -> 8) */
  /* dd = aa - t^2 (kept) */
#define FAD_TRAP_ACC(g, t2, dd)          \
  do {                                   \
    const double g_ = (g), t2_ = (t2);   \
    sre = FAD_FMA(g_, r2 + t2_, sre);    \
    if (im)                              \
      sim = FAD_FMA(g_, (dd) + lp, sim); \
  } while (0)
  p_E(a, b, 0, zm, &Er, &Ei);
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
  /* explicit FMAs: no freedom left to -ffp-contract, so the w and Re-only
   * instances of this kernel give the same Re w bit for bit whatever the
   * compiler inlines */
  Pr = FAD_FMA(Er, qr, -(Ei * qi));
  Pi = FAD_FMA(Er, qi, Ei * qr);
  dr = qr - sr;
  di = qi;
  id = 2.0 / FAD_FMA(dr, dr, di * di);
  cr = FAD_FMA(Pr, dr, Pi * di) * id;
  ci = im ? FAD_FMA(Pi, dr, -(Pr * di)) * id : 0.0;
  /* sum over the nodes */
  /* a^2 = aa + ae2 exactly: a^2 - t^2 is exact near a node (Sterbenz); the
   * weights and Im w (sum of g (r^2 - t^2)) no longer carry the rounding of a^2
   * (Im near |z| ~ 1: 11.7 -> ~6 kappa u on the second review's sets) */
  two_prod(a, a, zm, &aa, &ae2);
  lm = FAD_FMA(-b, b, ae2); /* d = (aa - t^2) + lm = a^2 - b^2 - t^2 */
  lp = FAD_FMA(b, b, ae2);  /* r^2 - t^2 = (aa - t^2) + lp */
  r2 = aa + lp;
  B2 = (2.0 * a * b) * (2.0 * a * b);
#if FAD_TRAP_DIVGROUP == 1
  FAD_UNROLL
  for (j = 0; j < FAD_TN; j++) {
    const double t2 = sel(mt, FAD_TT2[j], FAD_MT2[j]);
    const double dd = KEEP(aa - t2), d = dd + lm;
    const double g = sel(mt, FAD_TC[j], FAD_MC[j]) / FAD_FMA(d, d, B2);
    FAD_TRAP_ACC(g, t2, dd);
  }
#else
  /* groups of 4 nodes (and a last pair) share one division:
   * 1/D_k = (product of the other three) / (D_0 D_1 D_2 D_3) */
  FAD_UNROLL
  for (j = 0; j + 4 <= FAD_TN; j += 4) {
    const double t0 = sel(mt, FAD_TT2[j], FAD_MT2[j]), t1 = sel(mt, FAD_TT2[j + 1], FAD_MT2[j + 1]);
    const double t2 = sel(mt, FAD_TT2[j + 2], FAD_MT2[j + 2]), t3 = sel(mt, FAD_TT2[j + 3], FAD_MT2[j + 3]);
    const double e0 = KEEP(aa - t0), e1 = KEEP(aa - t1), e2 = KEEP(aa - t2), e3 = KEEP(aa - t3);
    const double d0 = e0 + lm, d1 = e1 + lm, d2 = e2 + lm, d3 = e3 + lm;
    const double D0 = FAD_FMA(d0, d0, B2), D1 = FAD_FMA(d1, d1, B2);
    const double D2 = FAD_FMA(d2, d2, B2), D3 = FAD_FMA(d3, d3, B2);
    const double p01 = D0 * D1, p23 = D2 * D3;
    const double iv = 1.0 / (p01 * p23), i01 = p23 * iv, i23 = p01 * iv;
    FAD_TRAP_ACC(sel(mt, FAD_TC[j], FAD_MC[j]) * (D1 * i01), t0, e0);
    FAD_TRAP_ACC(sel(mt, FAD_TC[j + 1], FAD_MC[j + 1]) * (D0 * i01), t1, e1);
    FAD_TRAP_ACC(sel(mt, FAD_TC[j + 2], FAD_MC[j + 2]) * (D3 * i23), t2, e2);
    FAD_TRAP_ACC(sel(mt, FAD_TC[j + 3], FAD_MC[j + 3]) * (D2 * i23), t3, e3);
  }
  FAD_UNROLL
  for (; j + 2 <= FAD_TN; j += 2) {
    const double t0 = sel(mt, FAD_TT2[j], FAD_MT2[j]), t1 = sel(mt, FAD_TT2[j + 1], FAD_MT2[j + 1]);
    const double e0 = KEEP(aa - t0), e1 = KEEP(aa - t1);
    const double d0 = e0 + lm, d1 = e1 + lm;
    const double D0 = FAD_FMA(d0, d0, B2), D1 = FAD_FMA(d1, d1, B2);
    const double iv = 1.0 / (D0 * D1);
    FAD_TRAP_ACC(sel(mt, FAD_TC[j], FAD_MC[j]) * (D1 * iv), t0, e0);
    FAD_TRAP_ACC(sel(mt, FAD_TC[j + 1], FAD_MC[j + 1]) * (D0 * iv), t1, e1);
  }
  FAD_UNROLL
  for (; j < FAD_TN; j++) {
    const double t2 = sel(mt, FAD_TT2[j], FAD_MT2[j]);
    const double dd = KEEP(aa - t2), d = dd + lm;
    FAD_TRAP_ACC(sel(mt, FAD_TC[j], FAD_MC[j]) / FAD_FMA(d, d, B2), t2, dd);
  }
#endif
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

FAD_INLINE void
trap_lane_q(const double x, const double y, const double eq, const uint64_t zm, double *wr, double *wi) {
  trap_lane_g(x, y, eq, 1, zm, wr, wi);
}
FAD_INLINE double
trap_lane_q_re(const double x, const double y, const double eq, const uint64_t zm) {
  double r, dummy;
  trap_lane_g(x, y, eq, 0, zm, &r, &dummy);
  return r;
}

FAD_INLINE void
trap_lane(const double x, const double y, const uint64_t zm, double *wr, double *wi) {
  trap_lane_q(x, y, exp_bf(-FAD_T2PI_H * fabs(y), zm), zm, wr, wi);
}

static void
p_trap(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
       double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) trap_lane(x[l], y[l], zm, wr + l, wi + l);
}

/* Re w only (wi set to 0: read later by the flip / E stages of the chunk,
 * discarded) */
static void
p_trap_re(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
          double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) {
    wr[l] = trap_lane_q_re(x[l], y[l], exp_bf(-FAD_T2PI_H * fabs(y[l]), zm), zm);
    wi[l] = 0.0;
  }
}

/* fast variant (the 11/12 method), 1 <= |z| < R, |Im z| < FAD_Y_AXIS: w = E + i
 * sg D(x'+iy'), D = Im w on the real axis continued by Taylor in iy', with e_k
 * = y^k D^(k)(x)/k!, e_{k+1} = -(a e_k + b e_{k-1})/(k+1), a = 2xy, b = 2y^2
 * (from D' = 2/sqrt(pi) - 2xD); (xj, yj) = z' = sg z, sg = sign(Im z), D0 =
 * D(xj) = Im w(xj) */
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
  p_E(xj, yj, 0, zm, &Er, &Ei);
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
  *wi = Ei + sg * Dr;
}

/* Taylor kernel on the original z (reflection included), D0 = D(x') from
 * p_weid_axis */
static void
p_taylor(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const double *FAD_RESTRICT D0, const size_t n,
         double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) {
    const double s = fad_sign(y[l]);
    p_taylor_one(s * x[l], s * y[l], s, D0[l], zm, wr + l, wi + l);
  }
}

/* asymptotic series on z' (reflected here), |z| >= R, scaled 1/z. xs^2 + ys^2
 * >= ~1, unless flush-to-zero turns 1/s into 0 (|z| > 2^1022, where w ~ 1/z is
 * subnormal): the denominator is then raised to 0.5 and w becomes 0, not 0/0 =
 * NaN */
static void
p_wing(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, double *FAD_RESTRICT wr,
       double *FAD_RESTRICT wi) {
  enum { VL = FAD_BLOCK };
  double sr[VL] FAD_ALIGN64, si[VL] FAD_ALIGN64, t[VL] FAD_ALIGN64, q[VL] FAD_ALIGN64, rr[VL] FAD_ALIGN64,
      ri[VL] FAD_ALIGN64, u1[VL] FAD_ALIGN64, u2[VL] FAD_ALIGN64;
  size_t j, l;
  for (j = 0; j < n; j += VL) {
    const size_t m = (n - j < (size_t)VL) ? (n - j) : (size_t)VL, m8 = (m + 7) & ~(size_t)7;
    for (l = 0; l < m; l++) {
      const double sj = fad_sign(y[j + l]);
      const double xj = sj * x[j + l], yj = sj * y[j + l], ax = fabs(xj);
      const double s = sel(FAD_MASK(ax > yj), ax, yj), is = 1.0 / s;
      const double xs = xj * is, ys = yj * is, d2 = xs * xs + ys * ys;
      const double id = is / sel(FAD_MASK(d2 > 0.5), d2, 0.5);
      rr[l]           = xs * id;
      ri[l]           = -ys * id;
      sr[l]           = rr[l] * rr[l] - ri[l] * ri[l];
      si[l]           = 2.0 * rr[l] * ri[l];
      t[l]            = 2.0 * sr[l];
      q[l]            = sr[l] * sr[l] + si[l] * si[l];
      u1[l]           = 0.0;
      u2[l]           = 0.0;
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

/* E corrections, u = w(z'): w_up = u (+ E for wing points with Im z' < 0.1,
 * Stokes term); w = 2E - w_up if the original Im z was negative */
FAD_INLINE void
p_efix_one(const double xj, const double yj, const double sg, const double ur, const double ui, const int libm,
           const uint64_t zm, double *wr, double *wi) {
  double   Er, Ei, upr, upi;
  uint64_t stokes, neg;
  p_E(xj, yj, libm, zm, &Er, &Ei);
  stokes = FAD_MASK(yj < FAD_Y_AXIS) &
           FAD_MASK((cap_arr(xj) * cap_arr(xj) + cap_arr(yj) * cap_arr(yj)) >= FAD_RADIUS * FAD_RADIUS);
  upr    = ur + sel(stokes, Er, 0.0);
  upi    = ui + sel(stokes, Ei, 0.0);
  neg    = FAD_MASK(sg < 0.0);
  *wr    = sel(neg, 2.0 * Er - upr, upr);
  *wi    = sel(neg, 2.0 * Ei - upi, upi);
}

/* E corrections on the original z (reflected here); points with |2xy| >
 * FAD_PHASE_MAX (rare) are redone with libm, their presence is an OR-reduction
 */
static void
p_efix(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const double *FAD_RESTRICT ur,
       const double *FAD_RESTRICT ui, const size_t n, double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  const uint64_t zm   = fad_opaque_zero();
  uint64_t       huge = 0;
  size_t         l;
  for (l = 0; l < n; l++) {
    const double s = fad_sign(y[l]);
    p_efix_one(s * x[l], s * y[l], s, ur[l], ui[l], 0, zm, wr + l, wi + l);
    huge |= FAD_MASK(fabs(2.0 * x[l] * y[l]) > FAD_PHASE_MAX);
  }
  if (huge)
    for (l = 0; l < n; l++)
      if (fabs(2.0 * x[l] * y[l]) > FAD_PHASE_MAX) {
        const double s = fad_sign(y[l]);
        p_efix_one(s * x[l], s * y[l], s, ur[l], ui[l], 1, zm, wr + l, wi + l);
      }
}

/* mask when, for |z'| >= R, |E| = e^(y^2-x^2) < 2^-60 times both components of
 * the series value (|y| and |x| over sqrt(pi)|z|^2), with upper bounds of the
 * logarithms from the exponent fields of |z|^2 and y 2^52. ex is NaN for |x| =
 * |y| >= 2^1023 (array paths without FAD_CAP_HUGE): never negligible, also
 * where the comparison with NaN is not reliable (-ffinite-math-only), so masked
 * on the bits */
FAD_INLINE uint64_t
p_E_negligible(const double xp, const double yp, const double r2) {
  const double log2e = 1.44269504088896338700e+00;
  const double ex    = (yp - xp) * (yp + xp);
  const double FZ    = exponent_field(r2);
  const double FY    = exponent_field(yp * 4503599627370496.0);
#if FAD_BIT_TESTS /* ex = NaN (|x| = |y| >= 2^1023): never negligible, also \
                     when NaN compares true */
  return FAD_MASK(FAD_FMA(ex, log2e, FZ) + fabs(FY - 1074.0) < 960.17) & ((fad_nan_bit63(ex) >> 63) - 1u);
#else
  return FAD_MASK(FAD_FMA(ex, log2e, FZ) + fabs(FY - 1074.0) < 960.17);
#endif
}

/* ---------------------------------------------- internal, for fad_fixed_y.c
 * ---- */

double
fad_internal_trap_eq(const double y) {
  const uint64_t zm = fad_opaque_zero();
  return exp_bf(-FAD_T2PI_H * fabs(y), zm);
}

void
fad_internal_trap_y(const double *x, const double y, const double eq, const size_t n, double *wr, double *wi) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) trap_lane_q(x[l], y, eq, zm, wr + l, wi + l);
}

void
fad_internal_trap_y_re(const double *x, const double y, const double eq, const size_t n, double *wr) {
  const uint64_t zm = fad_opaque_zero();
  size_t         l;
  for (l = 0; l < n; l++) wr[l] = trap_lane_q_re(x[l], y, eq, zm);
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
    p_E(x[l], y, 0, zm, &Er, &Ei);
    wr[l] += Er;
    wi[l] += Ei;
  }
}

int
fad_internal_E_negligible(const double x, const double y) {
  const double xc = cap500(x), yc = cap500(y);
  return p_E_negligible(xc, yc, xc * xc + yc * yc) != 0;
}

/* non-finite inputs: limits where they exist (|z| -> inf in the closed upper
 * half plane and x -> +-inf at finite y: w -> 0, Im w with the sign of x; z ->
 * -i inf: +inf); NaN where there is no limit (x - i inf with x != 0, inf - i
 * inf) or the input is NaN. Tests on the bits and NaN from kept operands (inf -
 * inf): also with -ffinite-math-only, which folds x != x, isinf, x - x and y *
 * 0, and with -fno-signed-zeros */
static void
fix_nonfinite(const double x, const double y, double *wr, double *wi) {
  const int x0 = (as_u64(x) << 1) == 0; /* x = +-0 */
  if (fad_isnan_bits(x) || fad_isnan_bits(y)) {
    *wr = *wi = x + y; /* NaN */
    if (x0)
      *wi = fad_signed_zero(x); /* w(iy) is real for every y (as the MIT package): Im = +-0 */
  } else if (fad_nonfinite_bits(x) && fad_nonfinite_bits(y) && y < 0.0) {
    *wr = *wi = fad_opaque(x) - x; /* NaN */
  } else if (y >= 0.0 || fad_nonfinite_bits(x)) {
    *wr = 0.0;
    *wi = fad_signed_zero(x);
  } else if (x0) { /* y = -inf on the imaginary axis: w(-iy) = erfcx(-y) -> +inf
                    */
    *wr = as_f64(FAD_EXP_BITS);
    *wi = 0.0;
  } else {                                      /* y = -inf, x finite nonzero: |w| -> inf with an oscillating phase
                                                 */
    *wr = *wi = fad_opaque(y) + fad_opaque(-y); /* NaN (y * 0.0 would be folded to 0) */
  }
}

/* ------------------------------------------------------------- chunk ---- */

/* index lists of the points of each class, built in one pass, 8 lanes per step:
 * the low byte of the 8 codes is packed in one 64-bit word, and the lane mask
 * of class c is extracted with a multiply (bit c of every byte -> 8-bit mask)
 */
#define FAD_NCLASS FAD_SEL_NCLASS /* classes = code bits 0 .. 4 (wing, trap, weid, mac, E) */
typedef fad_selection selection;

FAD_INLINE unsigned int
popcount8(const unsigned int m0) {
  unsigned int m = m0 - ((m0 >> 1) & 0x55u);
  m              = (m & 0x33u) + ((m >> 2) & 0x33u);
  return (m + (m >> 4)) & 0x0Fu;
}

/* code[] must be zero past n up to a multiple of 8 */
void
fad_internal_sel_build(const uint64_t *FAD_RESTRICT code, const size_t n, const uint64_t used, fad_selection *s) {
  size_t       k[FAD_NCLASS] = {0, 0, 0, 0, 0}, l;
  unsigned int j, c;
  for (l = 0; l < n; l += 8) {
    uint64_t w = 0;
    FAD_UNROLL
    for (j = 0; j < 8; j++) w |= (code[l + j] & 0xFFu) << (8 * j);
    for (c = 0; c < FAD_NCLASS; c++) {
      const unsigned int m =
          (unsigned int)((((w >> c) & UINT64_C(0x0101010101010101)) * UINT64_C(0x0102040810204080)) >> 56);
      if ((used >> c) & 1u) {
#if defined(FAD_SEL_AVX512) || defined(FAD_SEL_AVX2)
        s[c].mk[l / 8] = (unsigned char)m;
#elif FAD_SEL_IDX8
        { /* 8 lane indices at once (vectorizable); past popcount: overwritten
             next */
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
  for (c = 0; c < FAD_NCLASS; c++) {
    s[c].count   = k[c];
    s[c].ngroups = (n + 7) / 8;
  }
}

#if defined(FAD_SEL_AVX512)
/* AVX-512: compress / expand in registers, masked loads and stores at the user
 * arrays */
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
/* AVX2: 4 lanes at a time; pack = left-pack permutation, unpack = its inverse,
 * both from 16-entry tables of 32-bit lane indices (vpermd), masked load /
 * store at the user arrays */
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
#define sel_pack fad_internal_sel_pack
#define sel_unpack fad_internal_sel_unpack

/* evaluate one class: gathered, or directly when it is the whole chunk */
typedef void (*fad_kernel)(const double *, const double *, size_t, double *, double *);

static void
run_class(const fad_kernel kern, const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n,
          const uint64_t used, const uint64_t all, const unsigned int c, const selection *s, double *FAD_RESTRICT px,
          double *FAD_RESTRICT py, double *FAD_RESTRICT pr, double *FAD_RESTRICT pi, double *FAD_RESTRICT wr,
          double *FAD_RESTRICT wi) {
  if (!((used >> c) & 1u))
    return;
  if ((all >> c) & 1u) {
    kern(x, y, n, wr, wi);
    return;
  }
  sel_pack(s, x, px);
  sel_pack(s, y, py);
  kern(px, py, s->count, pr, pi);
  sel_unpack(s, pr, wr);
  sel_unpack(s, pi, wi);
}

/* variants of the array path: high accuracy, Re w only (high accuracy), fast */
enum { FAD_V_FULL = 0, FAD_V_RE = 1, FAD_V_FAST = 2 };

/* one chunk: the classification stores a 64-bit code per point (and the OR of
 * all codes); one pass builds the index lists; the kernels read the original x,
 * y. Fast variant: the WEID class is all of 1 <= |z| < R (one Weideman pass, Im
 * z' < 0.1 on the real axis) and the TRAP class, a subset of it (Im z' < 0.1),
 * is the Taylor step on the D(x') left in wi; the E fix (y < 0) only for the
 * WEID points outside TRAP */
static void
eval_chunk(const double *FAD_RESTRICT x, const double *FAD_RESTRICT y, const size_t n, const int variant,
           double *FAD_RESTRICT wr, double *FAD_RESTRICT wi) {
  enum { B = FAD_CHUNK + 8 };
  const double R2 = FAD_RADIUS * FAD_RADIUS;
  uint64_t     cd[B] FAD_ALIGN64;
  double px[B] FAD_ALIGN64, py[B] FAD_ALIGN64, pa[B] FAD_ALIGN64, pb[B] FAD_ALIGN64, pr[B] FAD_ALIGN64, pi[B] FAD_ALIGN64;
  uint64_t       used = 0, all = ~(uint64_t)0, nonfin = 0;
  const uint64_t fm = FAD_MASK(variant == FAD_V_FAST);
  selection      sl[FAD_NCLASS];
  size_t         l, i;

  /* classification: 64-bit masks combined with & | ~, vectorizable everywhere
   */
  for (l = 0; l < n; l++) {
    /* only |x|, |y| and the sign of y matter here: ac = |x|, bc = |y| = Im z'
     * (capped) */
    const uint64_t neg = FAD_MASK(y[l] < 0.0);
    const double   ac = cap_arr(x[l]), bc = cap_arr(y[l]);
    const double   r2   = ac * ac + bc * bc;
    const uint64_t wing = FAD_MASK(r2 >= R2);
    const uint64_t near = FAD_MASK(bc < FAD_Y_AXIS);
    const uint64_t skip = wing & p_E_negligible(ac, bc, r2);
    const uint64_t mac  = FAD_MASK(r2 < FAD_MAC_R2);
    const uint64_t core = ~wing & ~mac;
    const uint64_t weid = core & (fm | FAD_MASK(bc >= FAD_TRAP_YMAX));
    const uint64_t trap = core & ((fm & near) | (~fm & ~weid)); /* fast: Taylor, inside weid */
    const uint64_t eon  = (wing & (neg | near) & ~skip) | (weid & neg & ~trap);
    const uint64_t flip = wing & neg & skip;
    cd[l]               = (wing & ((uint64_t)1 << FAD_SH_WING)) | (trap & ((uint64_t)1 << FAD_SH_TRAP)) |
                          (weid & ((uint64_t)1 << FAD_SH_WEID)) | (mac & ((uint64_t)1 << FAD_SH_MAC)) |
                          (eon & ((uint64_t)1 << FAD_SH_E)) | (flip & ((uint64_t)1 << FAD_SH_FLIP));
    used |= cd[l];
    all &= cd[l];
    /* inf, NaN and huge finite z (r2 >= 2^1000, inf or NaN; bit 63 of nonfin):
     * the non-finite points are fixed one by one below. With FAD_BIT_TESTS from
     * the bits: bit 63 of (bits >> 1) + 2^63 - (bits of 2^1000 >> 1) is set
     * exactly for bits >= those of 2^1000, any NaN included (a shift and an
     * add: no 64-bit compare, which would not vectorize on SSE2) */
#if FAD_BIT_TESTS
    nonfin |= (as_u64(r2) >> 1) + UINT64_C(0x40C8000000000000);
#else
    nonfin |= FAD_MASK(!(r2 < 0x1p1000));
#endif
  }
  for (l = n; l < ((n + 7) & ~(size_t)7); l++) cd[l] = 0;

  /* index lists only for the classes present in part of the chunk */
  if (used & ~all & (((uint64_t)1 << FAD_NCLASS) - 1u))
    fad_internal_sel_build(cd, n, used & ~all, sl);
  if (variant == FAD_V_FAST) {
    run_class(p_weid_axis, x, y, n, used, all, FAD_SH_WEID, &sl[FAD_SH_WEID], px, py, pr, pi, wr, wi);
    if ((all >> FAD_SH_TRAP) & 1u) {
      for (l = 0; l < n; l++) pb[l] = wi[l];
      p_taylor(x, y, pb, n, wr, wi);
    } else if ((used >> FAD_SH_TRAP) & 1u) {
      const selection *s = &sl[FAD_SH_TRAP];
      sel_pack(s, x, px);
      sel_pack(s, y, py);
      sel_pack(s, wi, pb);
      p_taylor(px, py, pb, s->count, pr, pi);
      sel_unpack(s, pr, wr);
      sel_unpack(s, pi, wi);
    }
  } else {
    run_class(variant == FAD_V_RE ? p_trap_re : p_trap, x, y, n, used, all, FAD_SH_TRAP, &sl[FAD_SH_TRAP], px, py, pr, pi,
              wr, wi);
    run_class(p_weid, x, y, n, used, all, FAD_SH_WEID, &sl[FAD_SH_WEID], px, py, pr, pi, wr, wi);
  }
  run_class(p_mac, x, y, n, used, all, FAD_SH_MAC, &sl[FAD_SH_MAC], px, py, pr, pi, wr, wi);
  run_class(p_wing, x, y, n, used, all, FAD_SH_WING, &sl[FAD_SH_WING], px, py, pr, pi, wr, wi);

  if ((used >> FAD_SH_FLIP) & 1u)
    for (l = 0; l < n; l++) {
      const double f = sel((uint64_t)0 - ((cd[l] >> FAD_SH_FLIP) & 1u), -1.0, 1.0);
      wr[l] *= f;
      wi[l] *= f;
    }

  if ((all >> FAD_SH_E) & 1u) {
    for (l = 0; l < n; l++) {
      pa[l] = wr[l];
      pb[l] = wi[l];
    }
    p_efix(x, y, pa, pb, n, wr, wi);
  } else if ((used >> FAD_SH_E) & 1u) {
    const selection *s = &sl[FAD_SH_E];
    size_t           m8;
    sel_pack(s, x, px);
    sel_pack(s, y, py);
    sel_pack(s, wr, pa);
    sel_pack(s, wi, pb);
    m8 = (s->count + 7) & ~(size_t)7;
    for (i = s->count; i < m8; i++) px[i] = py[i] = pa[i] = pb[i] = 0.0;
    p_efix(px, py, pa, pb, m8, pr, pi);
    sel_unpack(s, pr, wr);
    sel_unpack(s, pi, wi);
  }

  if (nonfin >> 63)
    for (l = 0; l < n; l++)
      if (fad_nonfinite_bits(x[l]) || fad_nonfinite_bits(y[l]))
        fix_nonfinite(x[l], y[l], wr + l, wi + l);
}

void
fad_any_z_eval(const double *x, const double *y, const size_t n, double *wr, double *wi) {
  size_t j;
  for (j = 0; j < n; j += FAD_CHUNK) {
    const size_t m = (n - j < FAD_CHUNK) ? (n - j) : FAD_CHUNK;
    eval_chunk(x + j, y + j, m, FAD_V_FULL, wr + j, wi + j);
  }
}

/* fast variant: in 1 <= |z| < R the 11/12 method, Weideman for |Im z| >=
 * FAD_Y_AXIS and Weideman on the real axis + Taylor in iy + E below; the other
 * regions as fad_any_z_eval */
void
fad_any_z_eval_fast(const double *x, const double *y, const size_t n, double *wr, double *wi) {
  size_t j;
  for (j = 0; j < n; j += FAD_CHUNK) {
    const size_t m = (n - j < FAD_CHUNK) ? (n - j) : FAD_CHUNK;
    eval_chunk(x + j, y + j, m, FAD_V_FAST, wr + j, wi + j);
  }
}

/* Re w only: same regions and kernels; in the trapezoidal region (the most
 * expensive one) the Im sums are not formed; elsewhere Im comes almost for free
 * and is discarded */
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

/* Weideman, one value: 4 independent Goertzel chains in W = Z^4. The chains are
 * written as plain a + t*u1 - q*u2: compiled with contraction
 * (-ffp-contract=fast) they become FMAs, and explicit fma() made GCC pack the
 * four chains into one vector, ~25% slower. Not inlined: inlined into
 * fad_any_z_one, GCC 13 on SSE2 (no FMA) stops pairing the chains in 2-wide
 * vectors and the call gets ~25% slower; no effect with AVX2 / AVX-512. */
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

/* inlined: one_g is expanded twice (w and Re w), a call here costs ~2 ns per
 * value */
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

/* Maclaurin series, one value: 4 Goertzel chains in W = zeta^4 (as weid_one) */
FAD_NOINLINE static void
mac_one(const double xj, const double yj, double *wr, double *wi) {
  /* 4 independent Goertzel chains in zeta = iz, each on a block of B
   * consecutive degrees (Q_r = sum_m c_{rB+m} zeta^m), w = Q_0 + zeta^B Q_1 +
   * zeta^2B (Q_2 + zeta^B Q_3). Chains on residues mod 4 (in zeta^4) cancel
   * among themselves near zeta = -1 (z near i y): the blocks of consecutive
   * degrees do not. */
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

/* Trapezoidal rule, one value, vectorized inside the call (the array kernel
 * vectorizes across points, here there is one point): the nodes go 4 per lane
 * group (padded with zero terms), the 4 denominators of a lane share one
 * division (as FAD_TRAP_DIVGROUP 4), and exp, sin, cos of E = exp(-z^2) and of
 * q = exp(2 pi i z / h) are evaluated together in 2 lanes. Fixed-size loops
 * over 2 or 4 lanes: the compiler maps them to SSE2 / AVX / NEON / SVE vectors
 * (128 or 256 bit, never the slow 512-bit division). KEEP: as p_E (two_sum) and
 * trap_lane_g (shifter, a/h - k, aa - t^2) */
FAD_INLINE void
trap_one_g(const double x, const double y, const int im, const uint64_t zm, double *wr, double *wi) {
  enum { G = FAD_TNP / 4 };
  const double  sy = fad_sign(y);
  const double  xp = sy * x, b = sy * y, a = fabs(xp);
  const double  sx = as_f64(as_u64(1.0) | (as_u64(xp) & UINT64_C(0x8000000000000000))); /* +-1, also -0 */
  double        te[2], tp[2], me[2], sn[2], cs[2], gw[FAD_TNP], D[G][4], dd[G][4];
  double        p1, e1, p2, e2, ph, ph_lo, ex, bb, ex_lo, fi, modE, Er, Ei, qr, qi, Pr, Pi, dr, di, id, cr, ci;
  double        aa, ae2, b2, lm, lp, B2, r2, ah, ae, k, r, sr, ir, ii, sre, sim;
  uint64_t      live, okph, mt, negm;
  const double *T2, *C;
  int           g, l;
  /* E = exp(-z'^2), phase and exponent in double-double (as p_E) */
  two_prod(b, b, zm, &p1, &e1);
  two_prod(a, a, zm, &p2, &e2);
  two_prod(2.0 * a, b, zm, &ph, &ph_lo);
  ex    = KEEP(p1 - p2);
  bb    = KEEP(ex - p1);
  ex_lo = (KEEP(p1 - KEEP(ex - bb)) + KEEP(-p2 - bb)) + (e1 - e2);
  live  = FAD_MASK(ex >= -745.0) & FAD_MASK(ex <= 710.0);
  okph  = live & FAD_MASK(fabs(ph) < 1e300);
  ex_lo = sel(live, ex_lo, 0.0);
  ph    = sel(okph, ph, 0.0);
  ph_lo = sel(okph, ph_lo, 0.0);
  /* a/h = k + r, |r| <= 1/2 */
  two_prod(a, FAD_TINVH_HI, zm, &ah, &ae);
  k  = KEEP(KEEP(ah + fad_shifter) - fad_shifter);
  r  = (KEEP(ah - k) + ae) + a * FAD_TINVH_LO;
  mt = FAD_MASK(b < a) & FAD_MASK(fabs(r) >= 0.25);
  sr = sel(mt, 1.0, -1.0);
  /* lane 0: E, lane 1: q */
  te[0] = ex;
  te[1] = -FAD_T2PI_H * b;
  tp[0] = ph;
  tp[1] = FAD_TWO_PI * r;
  for (l = 0; l < 2; l++) me[l] = exp_bf(te[l], zm);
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
  /* a^2 = aa + ae2 exactly: a^2 - t^2 is then exact near a node (Sterbenz),
   * where the weights and Im w (sum of g (r^2 - t^2)) would otherwise lose the
   * rounding of a^2 */
  two_prod(a, a, zm, &aa, &ae2);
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
  /* 1/D for 4 groups with one division per lane: 1/D_g = (product of the other
   * 3) / (D_0 D_1 D_2 D_3) */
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

/* one value; re != 0: only *wr is needed (Re w), the trapezoidal region skips
 * the Im sums */
FAD_INLINE void
one_g(const double a, const double b, const int re, double *wr, double *wi) {
  const int    neg = b < 0.0;
  const double xp  = neg ? -a : a;
  const double yp  = neg ? -b : b;
  /* |x| or |y| >= 2^500, inf or NaN (rare): wings or non-finite; below, |z|^2
   * cannot overflow. With FAD_BIT_TESTS integer tests on the bits (|v| as
   * unsigned, NaN above inf) */
#if FAD_BIT_TESTS
  const uint64_t b500 = UINT64_C(0x5F30000000000000); /* bits of 2^500 */
  const int      big  = (as_u64(xp) & ~FAD_SIGN_BIT) >= b500 || (as_u64(yp) & ~FAD_SIGN_BIT) >= b500;
#else
  const int big = !(fabs(xp) < 0x1p500) || !(yp < 0x1p500);
#endif
  double ur, ui;
  if (big && (fad_nonfinite_bits(a) || fad_nonfinite_bits(b))) {
    fix_nonfinite(a, b, wr, wi);
    return;
  }
  if (!big) {
    const double r2 = xp * xp + yp * yp;
    if (r2 < FAD_MAC_R2) {
      mac_one(a, b, wr, wi); /* on z itself */
#if FAD_ZERO_SIGN_ONE
      if ((as_u64(a) << 1) == 0)
        *wi = fad_signed_zero(a); /* Im w(iy) = +-0 from the bits: also with
                                   * -fno-signed-zeros (here and not in mac_one,
                                   * whose vectorized code on SVE would change) */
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
        p_efix_one(xp, yp, -1.0, ur, ui, 0, fad_opaque_zero(), wr, wi);
      return;
    }
  }
  wing_one(xp, yp, &ur, &ui);
  if (!(neg || yp < FAD_Y_AXIS)) {
    *wr = ur;
    *wi = ui;
    return;
  }
  if (p_E_negligible(cap500(xp), cap500(yp), cap500(xp) * cap500(xp) + cap500(yp) * cap500(yp)) !=
      0) { /* E below 2^-60 of both components */
    *wr = neg ? -ur : ur;
    *wi = neg ? -ui : ui;
    return;
  }
  p_efix_one(xp, yp, neg ? -1.0 : 1.0, ur, ui, fabs(2.0 * xp * yp) > FAD_PHASE_MAX, fad_opaque_zero(), wr, wi);
}

void
fad_any_z_one(const double a, const double b, double *wr, double *wi) {
  one_g(a, b, 0, wr, wi);
}

double
fad_any_z_re_one(const double a, const double b) {
  double wr, wi;
  one_g(a, b, 1, &wr, &wi);
  return wr;
}
