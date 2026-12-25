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

/* Faddeeva w(x + i y) at constant y, pure C99 (also valid C++). See fad_fixed_y.h.
 * The Weideman and series kernels at fixed y are here; the trapezoidal rule, the
 * Maclaurin series, the Stokes term and the general path come from fad_any_z.c. */
#include "fad_compiler.h" /* first */

#include "fad_fixed_y.h"

#include <math.h>
#include <stdint.h>

#include "fad_any_z.h"
#include "fad_coeffs.h"
#include "fad_config.h"
#include "fad_internal.h"

#define FAD_INV_SQRT_PI 0.5641895835477562869480794515607725858
#define FAD_DBL_MAX 1.79769313486231570815e+308
/* beyond this |x| (or y) the unscaled wing kernel could overflow: general path */
#define FAD_FY_HUGE 1e150

/* variants of the array paths: high accuracy, Re w only (high accuracy), fast */
enum { FAD_FY_FULL = 0, FAD_FY_RE = 1, FAD_FY_FAST = 2 };

void
fad_fixed_y_init(const double y1, fad_fixed_y *f) {
  const double y = fad_arg(y1);
  const double L = FAD_L, R2 = FAD_RADIUS * FAD_RADIUS;
  const double yk = (fabs(y) <= FAD_FY_HUGE) ? y : 0.0; /* mode 2 uses only f->y: no overflow */
  f->y            = y;
  f->y2           = yk * yk;
  f->d_re         = L + yk;
  f->n_re         = L - yk;
  f->d_re2        = (L + yk) * (L + yk);
  f->n_re2        = (L - yk) * (L - yk);
  f->c0           = (L - yk) * (L + yk);
  f->xm = f->xw = f->xE = f->eq = 0.0;
  if (fad_isnan_bits(y) || !(y >= 0.0 && y <= FAD_FY_HUGE)) { /* y < 0, NaN, huge or inf */
    f->mode = 2;
    return;
  }
  if (y >= FAD_TRAP_YMAX) { /* Weideman for |z| < R, series beyond */
    f->mode = 0;
    f->xw   = (y < FAD_RADIUS) ? sqrt(R2 - y * y) : 0.0;
    return;
  }
  f->mode = 1;
  f->xm   = sqrt(FAD_MAC_R2 - y * y);
  f->xw   = sqrt(R2 - y * y);
  f->eq   = fad_internal_trap_eq(y);
  f->xE   = f->xw;
  if (y < FAD_Y_AXIS && !fad_internal_E_negligible(f->xw, y)) {
    /* smallest |x| beyond which exp(-z^2) is negligible in the wings (monotone up to
     * steps of the exponent field: a margin of 0.5 covers them; E is harmless there) */
    double lo = f->xw, hi = 40.0;
    int    i;
    for (i = 0; i < 60; i++) {
      const double mid = 0.5 * (lo + hi);
      if (fad_internal_E_negligible(mid, y))
        hi = mid;
      else
        lo = mid;
    }
    f->xE = hi + 0.5;
  }
}

double
fad_fixed_y_threshold(void) {
  return FAD_RADIUS;
}

/* first index with x[i] >= v */
static size_t
lower_bound(const double *x, const size_t n, const double v) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (x[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

/* Weideman at fixed y >= 1 (fast variant: y >= 0.1), blocked Goertzel recurrence */
static void
eval_core(const fad_fixed_y *f, const double *FAD_RESTRICT x, const size_t n, double *FAD_RESTRICT wr,
          double *FAD_RESTRICT wi) {
  enum { VL = FAD_BLOCK };
  const double dr = f->d_re, dr2 = f->d_re2, nr2 = f->n_re2, c0 = f->c0, tL = 2.0 * FAD_L;
  double       Zr[VL] FAD_ALIGN64, Zi[VL] FAD_ALIGN64, t[VL] FAD_ALIGN64, q[VL] FAD_ALIGN64, ir[VL] FAD_ALIGN64,
      ii[VL] FAD_ALIGN64, u1[VL] FAD_ALIGN64, u2[VL] FAD_ALIGN64;
  size_t j, l;

  for (j = 0; j < n; j += VL) {
    const size_t m = (n - j < (size_t)VL) ? (n - j) : (size_t)VL, m8 = (m + 7) & ~(size_t)7;
    for (l = 0; l < m; l++) {
      const double xj = x[j + l], xx = xj * xj, inv = 1.0 / (dr2 + xx);
      ir[l] = dr * inv;
      ii[l] = xj * inv;
      Zr[l] = (c0 - xx) * inv;
      Zi[l] = tL * xj * inv;
      t[l]  = 2.0 * Zr[l];
      q[l]  = (nr2 + xx) * inv;
      u1[l] = 0.0;
      u2[l] = 0.0;
    }
    for (l = m; l < m8; l++) t[l] = q[l] = u1[l] = u2[l] = 0.0;
    FAD_GOERTZEL_BLOCK(FAD_A_TAB, FAD_N); /* q u2 off the chain */
    for (l = 0; l < m; l++) {
      const double pr = u1[l] - Zr[l] * u2[l], pi = Zi[l] * u2[l];
      const double i2r = ir[l] * ir[l] - ii[l] * ii[l], i2i = 2.0 * ir[l] * ii[l];
      wr[j + l] = 2.0 * (pr * i2r - pi * i2i) + FAD_INV_SQRT_PI * ir[l];
      wi[j + l] = 2.0 * (pr * i2i + pi * i2r) + FAD_INV_SQRT_PI * ii[l];
    }
  }
}

/* asymptotic series at fixed y >= 0, |z| >= R */
static void
eval_wing(const fad_fixed_y *f, const double *FAD_RESTRICT x, const size_t n, double *FAD_RESTRICT wr,
          double *FAD_RESTRICT wi) {
  enum { VL = FAD_BLOCK };
  const double yv = f->y, yy = f->y2;
  double       sr[VL] FAD_ALIGN64, si[VL] FAD_ALIGN64, t[VL] FAD_ALIGN64, q[VL] FAD_ALIGN64, rr[VL] FAD_ALIGN64,
      ri[VL] FAD_ALIGN64, u1[VL] FAD_ALIGN64, u2[VL] FAD_ALIGN64;
  size_t j, l;

  for (j = 0; j < n; j += VL) {
    const size_t m = (n - j < (size_t)VL) ? (n - j) : (size_t)VL, m8 = (m + 7) & ~(size_t)7;
    for (l = 0; l < m; l++) {
      const double xj = x[j + l], inv2 = 1.0 / (xj * xj + yy);
      rr[l] = xj * inv2;
      ri[l] = -yv * inv2;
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

/* any order of x, or y < 0 / not finite: the fad_any_z array path with y broadcast
 * (fad_any_z_eval_fast for the fast variant) */
static void
eval_general(const double y, const int v, const double *x, const size_t n, double *wr, double *wi) {
  enum { C = 512 };
  double yb[C];
  size_t j, l;
  for (l = 0; l < (size_t)C; l++) yb[l] = y;
  for (j = 0; j < n; j += C) {
    const size_t m = (n - j < (size_t)C) ? (n - j) : (size_t)C;
    if (v == FAD_FY_FAST)
      fad_any_z_eval_fast(x + j, yb, m, wr + j, wi + j);
    else
      fad_any_z_eval(x + j, yb, m, wr + j, wi + j);
  }
}

void
fad_fixed_y_one(const fad_fixed_y *f, const double x, double *wr, double *wi) {
  fad_any_z_one(x, f->y, wr, wi);
}

/* one interval [i, j) of sorted x */
#define FAD_SPAN(i, j) (x + (i)), ((j) - (i)), (wr + (i)), (wi + (i))

/* sorted x with |x| < FAD_FY_HUGE, mode 0 or 1 */
/* 1 <= |z| < R at 0 <= y < 1: trapezoidal rule; v = FAD_FY_RE: Re w only (wi not written:
 * no E term is added on these spans); v = FAD_FY_FAST: the 11/12 method, Weideman at
 * fixed y for y >= 0.1, Weideman on the real axis + Taylor + E below */
static void
trap_span(const fad_fixed_y *f, const int v, const double *x, const size_t n, double *wr, double *wi) {
  if (v == FAD_FY_RE)
    fad_internal_trap_y_re(x, f->y, f->eq, n, wr);
  else if (v == FAD_FY_FAST) {
    if (f->y >= FAD_Y_AXIS)
      eval_core(f, x, n, wr, wi);
    else
      fad_internal_taylor_y(x, f->y, n, wr, wi);
  } else
    fad_internal_trap_y(x, f->y, f->eq, n, wr, wi);
}

static void
split_sorted_core(const fad_fixed_y *f, const int v, const double *x, const size_t n, double *wr, double *wi) {
  if (f->mode == 0) { /* y >= 1: Weideman for |z| < R, series beyond */
    const size_t i0 = lower_bound(x, n, -f->xw), i1 = lower_bound(x, n, +f->xw);
    if (i0 > 0)
      eval_wing(f, FAD_SPAN(0, i0));
    if (i1 > i0)
      eval_core(f, FAD_SPAN(i0, i1));
    if (n > i1)
      eval_wing(f, FAD_SPAN(i1, n));
    return;
  }
  { /* 0 <= y < 1: |z| < 1 Maclaurin, 1 <= |z| < R trapezoidal, series beyond, + E for |x| < xE */
    const size_t i0 = lower_bound(x, n, -f->xE), i1 = lower_bound(x, n, -f->xw), i2 = lower_bound(x, n, -f->xm);
    const size_t i3 = lower_bound(x, n, f->xm), i4 = lower_bound(x, n, f->xw), i5 = lower_bound(x, n, f->xE);
    if (i1 > 0)
      eval_wing(f, FAD_SPAN(0, i1));
    if (i1 > i0)
      fad_internal_add_E(x + i0, f->y, i1 - i0, wr + i0, wi + i0);
    if (i2 > i1)
      trap_span(f, v, FAD_SPAN(i1, i2));
    if (i3 > i2)
      fad_internal_mac_y(x + i2, f->y, i3 - i2, wr + i2, wi + i2);
    if (i4 > i3)
      trap_span(f, v, FAD_SPAN(i3, i4));
    if (n > i4)
      eval_wing(f, FAD_SPAN(i4, n));
    if (i5 > i4)
      fad_internal_add_E(x + i4, f->y, i5 - i4, wr + i4, wi + i4);
  }
}

/* sorted x: the points x = +-0 (if any) are contiguous from the first x >= 0, where Im w
 * is set to x (fad_zero_x_im); a binary search, no pass over the array */
static void
split_sorted_g(const fad_fixed_y *f, const int v, const double *x, const size_t n, double *wr, double *wi) {
  split_sorted_core(f, v, x, n, wr, wi);
  if (v != FAD_FY_RE) {
    size_t i = lower_bound(x, n, 0.0), j = i;
    while (j < n && x[j] == 0.0) j++;
    if (j > i)
      fad_zero_x_im(x + i, j - i, wi + i);
  }
}

static void
eval_g(const fad_fixed_y *f, const int v, const double *x, const size_t n, double *wr, double *wi);

/* interval split for x sorted (v = FAD_FY_FULL or FAD_FY_FAST; FAD_FY_RE only from
 * eval_chunk on a sorted chunk, with wi a scratch buffer) */
static void
split_g(const fad_fixed_y *f, const int v, const double *x, const size_t n, double *wr, double *wi) {
  size_t h0, h1;
  if (f->mode == 2) {
    eval_general(f->y, v, x, n, wr, wi);
    return;
  }
  { /* always checked (one vectorizable pass): x not non decreasing, or with NaN, goes to
     * the any-order path instead of giving wrong values. With FAD_BIT_TESTS NaN also
     * from the bits (bit 63 of fad_nan_bit63): the comparison alone misses it with
     * -ffinite-math-only */
    size_t   j;
    uint64_t unsorted = 0, nan = 0;
#if FAD_BIT_TESTS
    nan = n ? fad_nan_bit63(x[0]) : 0;
    for (j = 1; j < n; j++) {
      unsorted |= (uint64_t)!(x[j - 1] <= x[j]);
      nan |= fad_nan_bit63(x[j]);
    }
#else
    for (j = 1; j < n; j++) unsorted |= (uint64_t)!(x[j - 1] <= x[j]);
    if (n == 1 && x[0] != x[0])
      nan = ~(uint64_t)0; /* a single NaN */
#endif
    if (unsorted | (nan >> 63)) { /* (the any-order path sends only sorted chunks without
                                   * NaN back here: no loop) */
      eval_g(f, v, x, n, wr, wi);
      return;
    }
  }
  h0 = lower_bound(x, n, -FAD_FY_HUGE);
  h1 = lower_bound(x, n, +FAD_FY_HUGE);
  if (h0 > 0)
    eval_general(f->y, v, x, h0, wr, wi);
  if (h1 > h0)
    split_sorted_g(f, v, FAD_SPAN(h0, h1));
  if (n > h1)
    eval_general(f->y, v, FAD_SPAN(h1, n));
}

void
fad_fixed_y_eval_split(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi) {
  split_g(f, FAD_FY_FULL, x, n, wr, wi);
}

void
fad_fixed_y_eval_split_fast(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi) {
  split_g(f, FAD_FY_FAST, x, n, wr, wi);
}

/* x in any order: per chunk, sorted chunks go to the interval split; the others are
 * classified per point with 64-bit masks (bit 0 wing, 1 trapezoidal or Weideman,
 * 2 Maclaurin, 3 Stokes term on a wing point, 4 general path for |x| >= FAD_FY_HUGE or
 * NaN); each class is gathered, evaluated with its fixed-y kernel and scattered back */
#define FAD_FY_MASK(c) ((uint64_t)0 - (uint64_t)((c) != 0))
enum { FAD_FY_CHUNK = FAD_SEL_MAX };

#define sel_pack fad_internal_sel_pack
#define sel_unpack fad_internal_sel_unpack

static void
run_class(const fad_fixed_y *f, const int v, const int k, const double *x, const size_t n, double *wr, double *wi) {
  switch (k) {
    case 0:
      eval_wing(f, x, n, wr, wi);
      break;
    case 1:
      if (f->mode == 0)
        eval_core(f, x, n, wr, wi);
      else {
        trap_span(f, v, x, n, wr, wi);
        if (v == FAD_FY_RE) {
          size_t l;
          for (l = 0; l < n; l++) wi[l] = 0.0;
        }
      }
      break;
    case 2:
      fad_internal_mac_y(x, f->y, n, wr, wi);
      break;
    case 3:
      fad_internal_add_E(x, f->y, n, wr, wi);
      break; /* in/out */
    default:
      eval_general(f->y, v, x, n, wr, wi);
      break;
  }
}

static void
eval_chunk(const fad_fixed_y *f, const int v, const double *x, const size_t m, double *wr, double *wi) {
  enum { B = FAD_FY_CHUNK + 8 };
  const double  xm = (f->mode == 0) ? -1.0 : f->xm, xw = f->xw, xE = (f->mode == 0) ? -1.0 : f->xE;
  uint64_t      code[B] FAD_ALIGN64, used = 0, all = ~(uint64_t)0, unsorted = 0, nan, nwing = 0, base = 0, zx = 0;
  double        xs[B] FAD_ALIGN64, tr[B] FAD_ALIGN64, ti[B] FAD_ALIGN64;
  fad_selection sl[FAD_SEL_NCLASS];
  size_t        l;
  int           k;

#if FAD_BIT_TESTS
  nan = m ? fad_nan_bit63(x[0]) : 0;
  for (l = 1; l < m; l++) {
    unsorted |= (uint64_t)!(x[l - 1] <= x[l]);
    nan |= fad_nan_bit63(x[l]);
  }
#else
  for (l = 1; l < m; l++) unsorted |= (uint64_t)!(x[l - 1] <= x[l]);
  nan = (m == 1 && x[0] != x[0]) ? ~(uint64_t)0 : 0;
#endif
  if (!(unsorted | (nan >> 63))) {
    if (m > 0 && x[0] > -FAD_FY_HUGE && x[m - 1] < FAD_FY_HUGE)
      split_sorted_g(f, v, x, m, wr, wi);
    else
      split_g(f, v, x, m, wr, wi);
    return;
  }
  for (l = 0; l < m; l++) {
    const double   ax   = fabs(x[l]);
#if FAD_BIT_TESTS
    const uint64_t gen = FAD_FY_MASK(!(ax < FAD_FY_HUGE)) | ((uint64_t)0 - (fad_nan_bit63(x[l]) >> 63));
#else
    const uint64_t gen = FAD_FY_MASK(!(ax < FAD_FY_HUGE));
#endif
    const uint64_t mac  = FAD_FY_MASK(ax < xm);
    const uint64_t mid  = FAD_FY_MASK(ax < xw) & ~mac;
    const uint64_t wing = ~mid & ~mac & ~gen;
    const uint64_t e    = wing & FAD_FY_MASK(ax < xE);
    code[l]             = (wing & 1u) | (mid & 2u) | (mac & 4u) | (e & 8u) | (gen & 16u);
    used |= code[l];
    all &= code[l];
    nwing += code[l] & 1u;
    zx |= fad_zero_bit63(x[l]); /* some x = +-0: Im w = x, set at the end */
  }
  for (l = m; l < ((m + 7) & ~(size_t)7); l++) code[l] = 0;
  /* mostly wing points: the (cheap) series runs on the whole chunk and the other classes
   * overwrite their points, which saves gathering and scattering the wing class */
  if (2 * nwing >= m)
    base = 1u;
  if (used & ~all & ~base)
    fad_internal_sel_build(code, m, used & ~all & ~base, sl);
  for (k = 0; k < FAD_SEL_NCLASS; k++) {
    const fad_selection *s = &sl[k];
    if (!((used >> k) & 1u))
      continue;
    if (((all | base) >> k) & 1u) {
      run_class(f, v, k, x, m, wr, wi);
      continue;
    }
    sel_pack(s, x, xs);
    if (k == 3) { /* the Stokes term adds to the wing values */
      sel_pack(s, wr, tr);
      sel_pack(s, wi, ti);
    }
    run_class(f, v, k, xs, s->count, tr, ti);
    sel_unpack(s, tr, wr);
    sel_unpack(s, ti, wi);
  }
  if ((zx >> 63) && v != FAD_FY_RE)
    fad_zero_x_im(x, m, wi);
}

static void
eval_g(const fad_fixed_y *f, const int v, const double *x, const size_t n, double *wr, double *wi) {
  size_t j;
  if (f->mode == 2) {
    eval_general(f->y, v, x, n, wr, wi);
    return;
  }
  for (j = 0; j < n; j += FAD_FY_CHUNK)
    eval_chunk(f, v, x + j, (n - j < (size_t)FAD_FY_CHUNK) ? (n - j) : (size_t)FAD_FY_CHUNK, wr + j, wi + j);
}

void
fad_fixed_y_eval(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi) {
  eval_g(f, FAD_FY_FULL, x, n, wr, wi);
}

void
fad_fixed_y_eval_fast(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi) {
  eval_g(f, FAD_FY_FAST, x, n, wr, wi);
}

/* Re w only, x in any order (sorted chunks take the interval split) */
void
fad_fixed_y_re_eval(const fad_fixed_y *f, const double *x, const size_t n, double *wr) {
  double wi[FAD_FY_CHUNK] FAD_ALIGN64;
  size_t j;
  if (f->mode == 2) {
    enum { C = 512 };
    double yb[C];
    size_t l;
    for (l = 0; l < (size_t)C; l++) yb[l] = f->y;
    for (j = 0; j < n; j += C) fad_any_z_re_eval(x + j, yb, (n - j < (size_t)C) ? (n - j) : (size_t)C, wr + j);
    return;
  }
  for (j = 0; j < n; j += FAD_FY_CHUNK)
    eval_chunk(f, FAD_FY_RE, x + j, (n - j < (size_t)FAD_FY_CHUNK) ? (n - j) : (size_t)FAD_FY_CHUNK, wr + j, wi);
}

double
fad_fixed_y_re_one(const fad_fixed_y *f, const double x) {
  return fad_any_z_re_one(x, f->y);
}
