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

/* fad_selftest: see fad_selftest.h. The references are bits and every test for inf, NaN and zero
 * is on the bits, so that the check itself does not depend on the floating point flags. */
#include "fad_compiler.h" /* first */

#include "fad_selftest.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

#include "fad_any_z.h"
#include "fad_fixed_y.h"
#include "fad_internal.h"
#include "fad_selftest_ref.h"

#define FAD_ST_UP (sizeof fad_selftest_up / sizeof fad_selftest_up[0])
#define FAD_ST_LOW (sizeof fad_selftest_low / sizeof fad_selftest_low[0])
#define FAD_ST_N (FAD_ST_UP + FAD_ST_LOW)
#define FAD_ST_COPIES 5
#define FAD_ST_LEN (FAD_ST_COPIES * FAD_ST_N) /* full and partial blocks of the array functions */

/* tolerances: well above the errors of a correct build (a few 1e-16; fast variant: Re w up to
 * ~1e-12 near the real axis), well below those of a broken one (1e-8 .. 1e3) */
#define FAD_ST_TOL 1e-14
#define FAD_ST_TOL_FAST_RE 1e-11
/* components below this are not compared (flush-to-zero may be active) */
#define FAD_ST_FLOOR 1e-290

/* from the bits, hidden from the compiler: inf and NaN survive any flag */
static double
fad_opaque_f64(const uint64_t u) {
  return fad_as_f64(u ^ fad_opaque_zero_x());
}

/* one component against its reference, relative to scale */
static int
bad_value(const double v1, const uint64_t ref, const double scale, const double tol) {
  const double v = fad_opaque(v1), r = fad_opaque_f64(ref);
  if (fad_nonfinite_bits(r) || fad_nonfinite_bits(v))
    return fad_as_u64(v) != ref; /* the same infinity */
  return !(fabs(v - r) <= tol * scale + FAD_ST_FLOOR);
}

/* point k (< FAD_ST_N) of the tables; tol_re: tolerance of Re w for Im z >= 0 */
static int
bad_point(const size_t k, const double wr, const double *wi, const double tol_re) {
  if (k < FAD_ST_UP) {
    const uint64_t *q = fad_selftest_up[k];
    return bad_value(wr, q[2], fabs(fad_as_f64(q[2])), tol_re) ||
           (wi && bad_value(*wi, q[3], fabs(fad_as_f64(q[3])), FAD_ST_TOL));
  } else {
    const uint64_t *q = fad_selftest_low[k - FAD_ST_UP];
    const double    r = fabs(fad_as_f64(q[2])), i = fabs(fad_as_f64(q[3]));
    /* |w|; a finite component next to an infinite one is compared with itself */
    const double s = fad_nonfinite_bits(r) ? i : fad_nonfinite_bits(i) ? r : (r > i ? r : i);
    return bad_value(wr, q[2], s, FAD_ST_TOL) || (wi && bad_value(*wi, q[3], s, FAD_ST_TOL));
  }
}

/* w = (r, i) on the bits: exact zeros and infinities, any NaN */
static int
bad_special(const uint64_t x_bits, const uint64_t y_bits, const uint64_t r, const uint64_t i, const int nan) {
  const double x = fad_opaque_f64(x_bits), y = fad_opaque_f64(y_bits);
  double       w[4];
  int          k, bad = 0;
  fad_any_z_one(x, y, w, w + 1);
  fad_any_z_eval(&x, &y, 1, w + 2, w + 3);
  for (k = 0; k < 4; k += 2)
    bad |= nan ? !(fad_isnan_bits(w[k]) && fad_isnan_bits(w[k + 1]))
               : (fad_as_u64(w[k]) != r || fad_as_u64(w[k + 1]) != i);
  return bad;
}

int
fad_selftest(void) {
  double x[FAD_ST_LEN], y[FAD_ST_LEN], wr[FAD_ST_LEN], wi[FAD_ST_LEN], re[FAD_ST_LEN];
  size_t k;
  int    res = 0;

  { /* rounding mode, on values the compiler cannot know */
    const volatile double one = 1.0, tiny = 0x1p-80;
    const volatile double a = one + tiny, b = -one - tiny, c = one - tiny;
    if (fad_as_u64(a) != fad_as_u64(1.0) || fad_as_u64(b) != fad_as_u64(-1.0) || fad_as_u64(c) != fad_as_u64(1.0))
      res |= FAD_SELFTEST_ROUNDING;
  }
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD == 2
  res |= FAD_SELFTEST_X87;
#endif

  for (k = 0; k < FAD_ST_LEN; k++) {
    const size_t    j = k % FAD_ST_N;
    const uint64_t *q = j < FAD_ST_UP ? fad_selftest_up[j] : fad_selftest_low[j - FAD_ST_UP];
    x[k] = fad_as_f64(q[0]);
    y[k] = fad_as_f64(q[1]);
  }
  /* arrays, complete and Re w only */
  fad_any_z_eval(x, y, FAD_ST_LEN, wr, wi);
  fad_any_z_re_eval(x, y, FAD_ST_LEN, re);
  for (k = 0; k < FAD_ST_LEN; k++) {
    if (bad_point(k % FAD_ST_N, wr[k], wi + k, FAD_ST_TOL))
      res |= FAD_SELFTEST_ACCURACY;
    if (fad_as_u64(re[k]) != fad_as_u64(wr[k]))
      res |= FAD_SELFTEST_REAL_PART;
  }
  fad_any_z_eval_fast(x, y, FAD_ST_LEN, wr, wi);
  for (k = 0; k < FAD_ST_LEN; k++)
    if (bad_point(k % FAD_ST_N, wr[k], wi + k, FAD_ST_TOL_FAST_RE))
      res |= FAD_SELFTEST_ACCURACY;
  for (k = 0; k < FAD_ST_N; k++) {
    double      xs[9], r[9], i[9], r1, i1;
    fad_fixed_y f;
    int         j;
    /* single values */
    fad_any_z_one(x[k], y[k], &r1, &i1);
    if (bad_point(k, r1, &i1, FAD_ST_TOL))
      res |= FAD_SELFTEST_ACCURACY;
    if (fad_as_u64(fad_any_z_re_one(x[k], y[k])) != fad_as_u64(r1))
      res |= FAD_SELFTEST_REAL_PART;
    /* fixed y: 9 copies of the point (vector loop and remainder) */
    for (j = 0; j < 9; j++) xs[j] = x[k];
    fad_fixed_y_init(y[k], &f);
    fad_fixed_y_eval(&f, xs, 9, r, i);
    for (j = 0; j < 9; j++)
      if (bad_point(k, r[j], i + j, FAD_ST_TOL))
        res |= FAD_SELFTEST_ACCURACY;
    fad_fixed_y_eval_fast(&f, xs, 9, r, i);
    for (j = 0; j < 9; j++)
      if (bad_point(k, r[j], i + j, FAD_ST_TOL_FAST_RE))
        res |= FAD_SELFTEST_ACCURACY;
  }
  { /* limits, NaN, signed zeros */
    const uint64_t inf = FAD_EXP_BITS, minf = FAD_EXP_BITS | FAD_SIGN_BIT, nan = UINT64_C(0x7FF8000000000000);
    const uint64_t one = fad_as_u64(1.0), three = fad_as_u64(3.0), neg0 = FAD_SIGN_BIT;
    int            bad = 0;
    bad |= bad_special(0, 0, one, 0, 0);
    bad |= bad_special(neg0, 0, one, neg0, 0);
    bad |= bad_special(inf, one, 0, 0, 0);
    bad |= bad_special(minf, 0, 0, neg0, 0);
    bad |= bad_special(one, inf, 0, 0, 0);
    bad |= bad_special(0, minf, FAD_EXP_BITS, 0, 0);
    bad |= bad_special(one, minf, 0, 0, 1);
    bad |= bad_special(nan, one, 0, 0, 1);
    bad |= bad_special(three, nan, 0, 0, 1);
    if (bad)
      res |= FAD_SELFTEST_SPECIAL;
  }
  return res;
}
