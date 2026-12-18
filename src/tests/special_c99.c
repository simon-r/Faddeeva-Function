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

/* special_c99: special values of the C99 functions.
 * Expected values: limits of w for infinite arguments, NaN where the limit does not
 * exist (as the MIT Faddeeva package), signed zeros, overflow and underflow; the finite
 * ones from mpmath at 400 digits (tools/mkref_sets.py method), rounded to double.
 * Every input goes through fad_any_z_one, fad_any_z_eval, the fixed-y functions, the
 * Re-only functions (_re_one, _re_eval) and the fast variants (_fast). */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "fad_any_z.h"
#include "fad_fixed_y.h"

typedef struct {
  double x, y, r, i;
} sval;

static int failures = 0;

/* exact for NaN, infinities and zeros (sign included), else relative 1e-14 with an
 * absolute floor of a few subnormal ulps */
static int
same(const double got, const double want) {
  if (want != want) return got != got;
  if (want == 0.0 || isinf(want)) return got == want && signbit(got) == signbit(want);
  return fabs(got - want) <= 1e-14 * fabs(want) + 4.0 * 0x1p-1074;
}

static void
check(const char *fn, const sval *v, const double wr, const double wi) {
  const int ok = same(wr, v->r) && same(wi, v->i);
  if (!ok) {
    printf("  FAIL %-24s w(%.17g %+.17gi) = %.17g %+.17gi, expected %.17g %+.17gi\n", fn, v->x, v->y, wr, wi, v->r,
           v->i);
    failures++;
  }
}

int
main(void) {
  const double inf = HUGE_VAL, qnan = HUGE_VAL - HUGE_VAL, dmax = DBL_MAX;
  const sval   v[] = {
      /* zeros: w(0) = 1, Im w odd in x */
      {0.0, 0.0, 1.0, 0.0},
      {-0.0, 0.0, 1.0, -0.0},
      {0.0, -0.0, 1.0, 0.0},
      {-0.0, -0.0, 1.0, -0.0},
      /* infinities: w -> 0 in the closed upper half plane and for x -> +-inf at finite y */
      {inf, 0.0, 0.0, 0.0},
      {-inf, 0.0, 0.0, -0.0},
      {0.0, inf, 0.0, 0.0},
      {inf, inf, 0.0, 0.0},
      {-inf, inf, 0.0, -0.0},
      {1.0, inf, 0.0, 0.0},
      {inf, 1.0, 0.0, 0.0},
      {inf, -1.0, 0.0, 0.0},
      {-inf, -1.0, 0.0, -0.0},
      /* z -> -i inf: w(-iy) = erfcx(-y) -> +inf; elsewhere below the axis no limit */
      {0.0, -inf, inf, 0.0},
      {1.0, -inf, qnan, qnan},
      {inf, -inf, qnan, qnan},
      {-inf, -inf, qnan, qnan},
      /* NaN in, NaN out (Im w(iy) = 0 also for y = NaN, as MIT) */
      {qnan, 0.0, qnan, qnan},
      {0.0, qnan, qnan, 0.0},
      {qnan, qnan, qnan, qnan},
      {1.0, qnan, qnan, qnan},
      {qnan, 1.0, qnan, qnan},
      /* largest and smallest arguments (no spurious overflow / underflow) */
      {dmax, 0.0, 0.0, 3.138408733985445e-309},
      {0.0, dmax, 3.138408733985445e-309, 0.0},
      {dmax, dmax, 1.56920436699272e-309, 1.56920436699272e-309},
      {-dmax, 1e-300, 0.0, -3.138408733985445e-309},
      {5e-324, 5e-324, 1.0, 5e-324},
      {-5e-324, 0.0, 1.0, -5e-324},
      {1e-200, 1e-200, 1.0, 1.1283791670955125e-200},
      {0.0, 1e-320, 1.0, 0.0},
      {1e-08, 0.0, 0.9999999999999999, 1.1283791670955125e-08},
      {1e+154, 1e+154, 2.8209479177387815e-155, 2.8209479177387815e-155},
      {1e15, 1e-300, 0.0, 5.641895835477563e-16},
      {300000000.0, -1e-300, -6.268774e-318, 1.880631945159188e-09},
      {1e+16, -1e-17, -5.6418958354775635e-50, 5.641895835477562e-17},
      /* real axis: Re w = exp(-x^2) down to underflow */
      {8.0, 0.0, 1.603810890548638e-28, 0.07108811174448088},
      {-8.0, 1e-300, 1.603810890548638e-28, -0.07108811174448088},
      {26.0, 0.0, 2.6117417612840555e-294, 0.021715685113052375},
      {27.5, 0.0, 0.0, 0.020529576137516412},
      {0.5, -0.0, 0.7788007830714049, 0.47892517290104347},
      {-0.5, 0.0, 0.7788007830714049, -0.47892517290104347},
      /* lower half plane: w = 2 exp(-z^2) - w(-z), up to overflow */
      {27.3, -26.5, -0.010332350282551889, 0.010636919187366506},
      {30.0, -29.9, -0.014356398574882922, 0.0086807111760937},
      {100000.0, -0.001, -5.641895836323847e-14, 5.641895835759657e-06},
      {100000000.0, -1e-09, -5.641895835477564e-26, 5.641895835477563e-09},
      {6.0, -26.0, -9.859625761100506e+277, -1.4774502951855778e+278},
      {0.0, -26.6, 3.894337719605585e+307, 0.0},
      {0.0, -27.5, inf, 0.0},
  };
  const size_t n = sizeof v / sizeof v[0];
  size_t       k;
  for (k = 0; k < n; k++) {
    double wr, wi;
    fad_fixed_y fy;
    fad_any_z_one(v[k].x, v[k].y, &wr, &wi);
    check("fad_any_z_one", &v[k], wr, wi);
    fad_any_z_eval(&v[k].x, &v[k].y, 1, &wr, &wi);
    check("fad_any_z_eval", &v[k], wr, wi);
    fad_fixed_y_init(v[k].y, &fy);
    fad_fixed_y_one(&fy, v[k].x, &wr, &wi);
    check("fad_fixed_y_one", &v[k], wr, wi);
    fad_fixed_y_eval(&fy, &v[k].x, 1, &wr, &wi);
    check("fad_fixed_y_eval", &v[k], wr, wi);
    /* Re w only: the real part of the same result (imaginary part not checked) */
    wi = v[k].i;
    check("fad_any_z_re_one", &v[k], fad_any_z_re_one(v[k].x, v[k].y), wi);
    fad_any_z_re_eval(&v[k].x, &v[k].y, 1, &wr);
    check("fad_any_z_re_eval", &v[k], wr, wi);
    check("fad_fixed_y_re_one", &v[k], fad_fixed_y_re_one(&fy, v[k].x), wi);
    fad_fixed_y_re_eval(&fy, &v[k].x, 1, &wr);
    check("fad_fixed_y_re_eval", &v[k], wr, wi);
    fad_fixed_y_eval_split(&fy, &v[k].x, 1, &wr, &wi); /* NaN x: detected, as fad_fixed_y_eval */
    check("fad_fixed_y_eval_split", &v[k], wr, wi);
    /* fast variants (they differ only in 1 <= |z| < 8, |Im z| < 1: none of these inputs) */
    fad_any_z_eval_fast(&v[k].x, &v[k].y, 1, &wr, &wi);
    check("fad_any_z_eval_fast", &v[k], wr, wi);
    fad_fixed_y_eval_fast(&fy, &v[k].x, 1, &wr, &wi);
    check("fad_fixed_y_eval_fast", &v[k], wr, wi);
    fad_fixed_y_eval_split_fast(&fy, &v[k].x, 1, &wr, &wi);
    check("fad_fixed_y_eval_split_fast", &v[k], wr, wi);
  }
  /* whole sorted lines with infinite ends, y = 0 and y = 1e-300 (wings, Stokes term) */
  {
    const double ys[] = {0.0, 1e-300, 0.5, 2.0};
    double       x[] = {-inf, -1e300, -30.0, -8.0, -1.0, -0.0, 0.0, 1e-300, 1.0, 8.0, 30.0, 1e300, inf};
    const size_t m   = sizeof x / sizeof x[0];
    size_t       j, l;
    for (j = 0; j < sizeof ys / sizeof ys[0]; j++) {
      double      r1[sizeof x / sizeof x[0]], i1[sizeof x / sizeof x[0]], r2[sizeof x / sizeof x[0]],
                  i2[sizeof x / sizeof x[0]];
      fad_fixed_y fy;
      double      r3[sizeof x / sizeof x[0]], i3[sizeof x / sizeof x[0]], r4[sizeof x / sizeof x[0]],
                  i4[sizeof x / sizeof x[0]];
      fad_fixed_y_init(ys[j], &fy);
      fad_fixed_y_eval_split(&fy, x, m, r1, i1);
      fad_fixed_y_eval(&fy, x, m, r2, i2);
      fad_fixed_y_eval_split_fast(&fy, x, m, r3, i3); /* x = +-1 at y < 1: the fast method */
      fad_fixed_y_eval_fast(&fy, x, m, r4, i4);
      for (l = 0; l < m; l++) {
        double ar, ai;
        sval   s;
        fad_any_z_one(x[l], ys[j], &ar, &ai);
        s.x = x[l];
        s.y = ys[j];
        s.r = ar;
        s.i = ai;
        check("fixed_y split vs any_z", &s, r1[l], i1[l]);
        check("fixed_y eval vs any_z", &s, r2[l], i2[l]);
        check("split_fast vs any_z", &s, r3[l], i3[l]);
        check("eval_fast vs any_z", &s, r4[l], i4[l]);
      }
    }
  }
  printf("special values: %zu inputs x 12 functions + 4 lines with infinite ends: %s (%d failure%s)\n", n,
         failures ? "FAILED" : "ok", failures, failures == 1 ? "" : "s");
  return failures;
}
