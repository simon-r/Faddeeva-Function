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

/* lower_c99: accuracy for Im z < 0 where E(z) = exp(-z^2) is hard to compute, against
 * data/lower_half_plane.txt.gz (tools/mkref_lower.py): |x| ~ |y| up to DBL_MAX, border of overflow,
 * overflowed results, x down to the smallest subnormal.
 *
 *   lower_c99 <lower_half_plane.txt>
 *
 * The input is taken as an exact float64 pair, and the errors are relative, not scaled by the
 * condition number: for large |z| kappa u exceeds 1 and a scaled bound accepts any value.
 *   - both components finite: |w - ref| <= TOL c |ref|, c = (|2E(z)| + |w(-z)|) / |w(z)| (large only
 *     near the zeros of w);
 *   - a component beyond the float64 range: exactly +-inf with the sign of w, and the other
 *     component, when finite, within TOL of its reference.
 * Where the program flushes subnormal numbers, the points with a subnormal x are skipped (they are
 * x = 0 for the processor). No NaN is accepted. On the points with a finite result it checks the
 * floating point flags too (as acc_c99). Exit code = number of checks that fail. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fad_any_z.h"
#include "fad_config.h" /* FAD_CAP_HUGE: which floating point flags are checked */
#include "fad_fixed_y.h"

#define TOL 3e-15
/* absolute floor: a few subnormal steps, or DBL_MIN where the program flushes subnormals */
static double floor_abs = 4.0 * 4.9406564584124654e-324;

typedef struct {
  double x, y, r, i, c;
} point;

/* flush-to-zero or denormals-are-zero active (executable linked with -ffast-math on x86) */
static int
flushes_subnormals(void) {
  volatile double tiny = DBL_MIN, half = 0.5;
  volatile double r = tiny * half;
  r = r * 4.0;
  return !(r > 0.0);
}

/* 0 finite, +1 +inf, -1 -inf, 2 NaN: from the bits, valid also with -ffinite-math-only */
static int
kind(const double *v) {
  uint64_t u;
  memcpy(&u, v, sizeof u);
  if (((u >> 52) & 0x7ff) != 0x7ff) return 0;
  if (u << 12) return 2;
  return (u >> 63) ? -1 : 1;
}

static int
report(const char *fn, const point *p, const double *wr, const double *wi, const size_t n) {
  size_t k, nan = 0, sign = 0, acc = 0, shown = 0;
  double worst = 0.0, worst_z = 0.0;
  for (k = 0; k < n; k++) {
    const int kr = kind(&p[k].r), ki = kind(&p[k].i), gr = kind(&wr[k]), gi = wi ? kind(&wi[k]) : ki;
    double    e = 0.0;
    int       bad = 0;
    if (gr == 2 || gi == 2) {
      nan++;
      bad = 1;
    } else if (gr != kr || gi != ki) {
      sign++;
      bad = 1;
    } else {
      const double dr = kr ? 0.0 : fabs(wr[k] - p[k].r), di = (ki || !wi) ? 0.0 : fabs(wi[k] - p[k].i);
      if (kr || ki || !wi) { /* one component overflows, or Re w only (then relative to |w|) */
        const double s = (kr || ki) ? (kr ? fabs(p[k].i) : fabs(p[k].r)) : hypot(p[k].r, p[k].i);
        const double d = kr ? di : dr;
        e = (kr && ki) || d <= floor_abs ? 0.0 : d / (s * p[k].c);
      } else {
        const double d = hypot(dr, di); /* scaled inside hypot: no overflow */
        e = d <= floor_abs ? 0.0 : d / hypot(p[k].r, p[k].i) / p[k].c;
      }
      if (e > worst) {
        worst   = e;
        worst_z = hypot(p[k].x, p[k].y);
      }
      if (!(e <= TOL)) {
        acc++;
        bad = 1;
      }
    }
    if (bad && getenv("FADDEEVA_TEST_VERBOSE") && shown++ < 12)
      printf("    w(%.17g %+.17gi) = %.17g %+.17gi, expected %.17g %+.17gi (%.1e)\n", p[k].x, p[k].y, wr[k],
             wi ? wi[k] : 0.0, p[k].r, p[k].i, e);
  }
  printf("  %-22s max relative error %.1e (|z| = %.1e)  above %.0e: %zu  NaN: %zu  wrong inf or sign: %zu  %s\n", fn,
         worst, worst_z, TOL, acc, nan, sign, nan + sign + acc ? "FAIL" : "ok");
  return nan + sign + acc != 0;
}

/* finite results: no INVALID or DIVBYZERO; no OVERFLOW (squares of |z| > 1e154 where the method is
 * chosen) from the single-value function, from the arrays only with FAD_CAP_HUGE=1 */
static int
flags(const point *p, const size_t n) {
  const int all = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
  const int chk = FAD_CAP_HUGE ? all : (FE_INVALID | FE_DIVBYZERO);
  double   *x = (double *)malloc(n * sizeof *x), *y = (double *)malloc(n * sizeof *y);
  double   *wr = (double *)malloc(n * sizeof *wr), *wi = (double *)malloc(n * sizeof *wi);
  size_t    k, m = 0;
  int       ra, rf, ro, fl;
  for (k = 0; k < n; k++)
    if (!kind(&p[k].r) && !kind(&p[k].i)) {
      x[m]   = p[k].x;
      y[m++] = p[k].y;
    }
  feclearexcept(FE_ALL_EXCEPT);
  fad_any_z_eval(x, y, m, wr, wi);
  ra = fetestexcept(all);
  feclearexcept(FE_ALL_EXCEPT);
  fad_any_z_eval_fast(x, y, m, wr, wi);
  rf = fetestexcept(all);
  feclearexcept(FE_ALL_EXCEPT);
  for (k = 0; k < m; k++) fad_any_z_one(x[k], y[k], wr + k, wi + k);
  ro = fetestexcept(all);
  fl = ((ra | rf) & chk) | ro;
  printf("  %-22s %s (%zu points, INVALID DIVBYZERO OVERFLOW: eval %d %d %d, eval_fast %d %d %d%s, one %d %d %d)\n",
         "fp exceptions", fl ? "FAIL" : "ok", m, !!(ra & FE_INVALID), !!(ra & FE_DIVBYZERO), !!(ra & FE_OVERFLOW),
         !!(rf & FE_INVALID), !!(rf & FE_DIVBYZERO), !!(rf & FE_OVERFLOW),
         FAD_CAP_HUGE ? "" : " [OVERFLOW not checked: FAD_CAP_HUGE=0]", !!(ro & FE_INVALID), !!(ro & FE_DIVBYZERO),
         !!(ro & FE_OVERFLOW));
  free(x);
  free(y);
  free(wr);
  free(wi);
  return fl != 0;
}

int
main(int argc, char **argv) {
  size_t  n = 0, cap = 1 << 15, k;
  point  *p = (point *)malloc(cap * sizeof *p);
  double *x, *y, *wr, *wi;
  char    a[5][80];
  int     failures = 0, skipped = 0;
  const int flush = flushes_subnormals();
  uint64_t  u;
  FILE   *f = argc > 1 ? fopen(argv[1], "r") : NULL;
  if (!f) {
    fprintf(stderr, "usage: %s lower_half_plane.txt\n", argv[0]);
    return 100;
  }
  while (fscanf(f, "%79s %79s %79s %79s %79s", a[0], a[1], a[2], a[3], a[4]) == 5) {
    if (n == cap) p = (point *)realloc(p, (cap *= 2) * sizeof *p);
    p[n].x = strtod(a[0], NULL);
    p[n].y = strtod(a[1], NULL);
    p[n].r = strtod(a[2], NULL);
    p[n].i = strtod(a[3], NULL);
    p[n].c = strtod(a[4], NULL);
    memcpy(&u, &p[n].x, sizeof u);
    if (flush && ((u >> 52) & 0x7ff) == 0 && (u << 12) != 0)
      skipped++;
    else
      n++;
  }
  fclose(f);
  if (flush) {
    floor_abs = 2.0 * DBL_MIN;
    printf("subnormal numbers are flushed to zero in this program: %d points with a subnormal x skipped\n", skipped);
  }
  x  = (double *)malloc(n * sizeof *x);
  y  = (double *)malloc(n * sizeof *y);
  wr = (double *)malloc(n * sizeof *wr);
  wi = (double *)malloc(n * sizeof *wi);
  for (k = 0; k < n; k++) {
    x[k] = p[k].x;
    y[k] = p[k].y;
  }
  printf("lower half-plane, large |z| and overflow: %zu points\n", n);
  for (k = 0; k < n; k++) fad_any_z_one(x[k], y[k], wr + k, wi + k);
  failures += report("fad_any_z_one", p, wr, wi, n);
  fad_any_z_eval(x, y, n, wr, wi);
  failures += report("fad_any_z_eval", p, wr, wi, n);
  fad_any_z_eval_fast(x, y, n, wr, wi);
  failures += report("fad_any_z_eval_fast", p, wr, wi, n);
  for (k = 0; k < n; k++) wr[k] = fad_any_z_re_one(x[k], y[k]);
  failures += report("fad_any_z_re_one", p, wr, NULL, n);
  fad_any_z_re_eval(x, y, n, wr);
  failures += report("fad_any_z_re_eval", p, wr, NULL, n);
  for (k = 0; k < n; k++) {
    fad_fixed_y fy;
    fad_fixed_y_init(y[k], &fy);
    fad_fixed_y_eval(&fy, x + k, 1, wr + k, wi + k);
  }
  failures += report("fad_fixed_y_eval", p, wr, wi, n);
  failures += flags(p, n);
  free(p);
  free(x);
  free(y);
  free(wr);
  free(wi);
  return failures;
}
