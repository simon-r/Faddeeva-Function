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

/* acc_c99: accuracy of the C99 functions against a componentwise-accurate mpmath
 * reference (data/ref_<set>.txt.gz, see tools/mkref_sets.py).
 *
 *   acc_c99 <ref.txt> <label> [lines]
 *
 * For every function: max normwise error |w - ref| / |ref| (raw and in units of kappa_N u,
 * kappa_N = 1 + |z| |w'| / |w|), max componentwise relative error of Re w and Im w, and the
 * same componentwise errors in units of kappa u, where kappa is the condition number of the
 * component with respect to x and y (w' = -2 z w + 2i/sqrt(pi)) and u = 2^-53: an error of a
 * few kappa u is what any double precision algorithm can reach. Thresholds are in units of
 * kappa u; the raw normwise threshold applies only where kappa_N <= 10 (well conditioned
 * points; near the zeros of w kappa_N is huge and only the scaled error is meaningful).
 * With "lines" the file holds lines of constant y (x sorted) and the fixed-y functions are
 * checked too. Exit code = number of failures. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fad_any_z.h"
#include "fad_fixed_y.h"
#include "fad_config.h" /* FAD_CAP_HUGE: which floating point flags are checked */

/* targets (any CPU, with and without FMA); second review of 2026-12-12: kappa-scaled */
#define TOL_KN    10.0  /* normwise, units of kappa_N u */
#define TOL_W     3e-15 /* normwise, raw, only where kappa_N <= KN_WELL */
#define KN_WELL   10.0
#define TOL_KRE   10.0  /* Re w, units of kappa u */
#define TOL_KIM   20.0  /* Im w, units of kappa u */
/* fast variants: 1.5 x the largest error measured on these sets over 8 builds (AVX-512,
 * AVX2, SSE2 without FMA, clang, FAD_NO_EXTENSIONS, FAD_USE_FMA=0, NEON, SVE2; 2026-12-13:
 * 11.1 kNu, 2.42e-15, Re 167.6 ku, Im 19.7 ku), rounded up */
#define FAST_KN  16.7
#define FAST_W   3.7e-15
#define FAST_KRE 252.0
#define FAST_KIM 29.6

typedef struct {
  double kn, w, kre, kim;
} tolerance;

/* high-accuracy functions */
static const tolerance tol_hp = {TOL_KN, TOL_W, TOL_KRE, TOL_KIM};
/* fast variants (*_fast, the 11/12 method in 1 <= |z| < 8, |Im z| < 1) */
static const tolerance tol_fast = {FAST_KN, FAST_W, FAST_KRE, FAST_KIM};

typedef struct {
  double x, y, r, i;
} point;

static int failures = 0;

/* inf or NaN, read from the bits: with -ffinite-math-only the compiler may reduce isfinite()
 * to 1, and a NaN result would pass, because every comparison with it is false. A pointer,
 * because clang then assumes that a double passed by value is neither inf nor NaN. */
static int
nonfinite(const double *v) {
  uint64_t u;
  memcpy(&u, v, sizeof u);
  return ((u >> 52) & 0x7ff) == 0x7ff;
}

static void
report_t(const char *fn, const char *label, const point *p, const double *wr, const double *wi, const size_t n,
         const tolerance *t) {
  const double u    = 0x1p-53, two_over_sqrt_pi = 1.1283791670955125739;
  double       maxw = 0, maxwell = 0, kn = 0, maxr = 0, maxi = 0, kre = 0, kim = 0;
  size_t       bad = 0, k, worst = 0, worstk = 0;
  int          ok;
  for (k = 0; k < n; k++) {
    const double R = p[k].r, Q = p[k].i, x = p[k].x, y = p[k].y; /* (I: macro of complex.h) */
    double       a, e;
    if (nonfinite(&wr[k]) || nonfinite(&wi[k])) {
      if (++bad <= 3) fprintf(stderr, "  non-finite at %.17g %+.17gi\n", x, y);
      continue;
    }
    a = hypot(R, Q);
    e = hypot(wr[k] - R, wi[k] - Q) / a;
    if (e > maxw) maxw = e;
    {
      const double dR = -2.0 * (x * R - y * Q), dI = -2.0 * (x * Q + y * R) + two_over_sqrt_pi;
      const double cn = 1.0 + hypot(x, y) * (hypot(dR, dI) / a);
      const double cr = 1.0 + (fabs(x * dR) + fabs(y * dI)) / fabs(R);
      if (isfinite(cn) && e / (cn * u) > kn) {
        kn     = e / (cn * u);
        worstk = k;
      }
      if (!(cn > KN_WELL) && e > maxwell) {
        maxwell = e;
        worst   = k;
      }
      const double ci = 1.0 + (fabs(x * dI) + fabs(y * dR)) / fabs(Q);
      if (fabs(R) >= DBL_MIN) {
        const double er = fabs(wr[k] - R) / fabs(R);
        if (er > maxr) maxr = er;
        if (isfinite(cr) && er / (cr * u) > kre) kre = er / (cr * u);
      }
      if (fabs(Q) >= DBL_MIN) {
        const double ei = fabs(wi[k] - Q) / fabs(Q);
        if (ei > maxi) maxi = ei;
        if (isfinite(ci) && ei / (ci * u) > kim) kim = ei / (ci * u);
      }
    }
  }
  ok = bad == 0 && kn <= t->kn && maxwell <= t->w && kre <= t->kre && kim <= t->kim;
  printf("  %-22s %-10s |w| %.1e %4.1f kNu  Re %.1e %4.1f ku  Im %.1e %4.1f ku  nonfin %zu  %s\n", fn, label, maxw,
         kn, maxr, kre, maxi, kim, bad, ok ? "ok" : "FAIL");
  if (getenv("FADDEEVA_TEST_WELL")) printf("    |w| where kappa_N <= %g: %.2e\n", KN_WELL, maxwell);
  if (!ok || getenv("FADDEEVA_TEST_VERBOSE")) {
    printf("    largest |w| error where kappa_N <= %g: %.1e at z = %.17g %+.17gi\n", KN_WELL, maxwell, p[worst].x,
           p[worst].y);
    printf("    largest |w| error in kappa_N u: %.1f at z = %.17g %+.17gi\n", kn, p[worstk].x, p[worstk].y);
  }
  failures += !ok;
}

static void
report(const char *fn, const char *label, const point *p, const double *wr, const double *wi, const size_t n) {
  report_t(fn, label, p, wr, wi, n, &tol_hp);
}

int
main(int argc, char **argv) {
  FILE   *f;
  point  *p;
  double *x, *y, *wr, *wi, *xs, *rs, *is;
  size_t  cap = 1 << 16, n = 0, k;
  int     lines;
  char    a[80], b[80], c[80], d[80];
  if (argc < 3) {
    fprintf(stderr, "usage: %s ref.txt label [lines]\n", argv[0]);
    return 2;
  }
  lines = argc > 3 && !strcmp(argv[3], "lines");
  f     = fopen(argv[1], "r");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", argv[1]);
    return 2;
  }
  p = (point *)malloc(cap * sizeof *p);
  while (fscanf(f, "%79s %79s %79s %79s", a, b, c, d) == 4) {
    if (n == cap) p = (point *)realloc(p, (cap *= 2) * sizeof *p);
    p[n].x = strtod(a, NULL);
    p[n].y = strtod(b, NULL);
    p[n].r = strtod(c, NULL);
    p[n].i = strtod(d, NULL);
    n++;
  }
  fclose(f);
  x  = (double *)malloc(n * sizeof *x);
  y  = (double *)malloc(n * sizeof *y);
  wr = (double *)malloc(n * sizeof *wr);
  wi = (double *)malloc(n * sizeof *wi);
  xs = (double *)malloc(n * sizeof *xs);
  rs = (double *)malloc(n * sizeof *rs);
  is = (double *)malloc(n * sizeof *is);
  for (k = 0; k < n; k++) {
    x[k] = p[k].x;
    y[k] = p[k].y;
  }

  { /* finite inputs with finite results (|w| < 1e300 in the sets): no INVALID or DIVBYZERO;
     * no OVERFLOW (squares of |z| > 1e154 where the region is decided) in the single-value
     * function, in the array function only with FAD_CAP_HUGE=1 (see fad_config.h) */
    const int all = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    const int chk = FAD_CAP_HUGE ? all : (FE_INVALID | FE_DIVBYZERO);
    int       ra, ro, fl;
    feclearexcept(FE_ALL_EXCEPT);
    fad_any_z_eval(x, y, n, wr, wi);
    ra = fetestexcept(all);
    feclearexcept(FE_ALL_EXCEPT);
    for (k = 0; k < n; k++) fad_any_z_one(x[k], y[k], rs + k, is + k);
    ro = fetestexcept(all);
    fl = (ra & chk) | ro;
    printf("  %-22s %-10s %s (array: INVALID %d DIVBYZERO %d OVERFLOW %d%s; one: %d %d %d)\n", "fp exceptions",
           argv[2], fl ? "FAIL" : "ok", !!(ra & FE_INVALID), !!(ra & FE_DIVBYZERO), !!(ra & FE_OVERFLOW),
           FAD_CAP_HUGE ? "" : " [not checked: FAD_CAP_HUGE=0]", !!(ro & FE_INVALID), !!(ro & FE_DIVBYZERO),
           !!(ro & FE_OVERFLOW));
    failures += fl != 0;
  }
  report("fad_any_z_eval", argv[2], p, wr, wi, n);
  { /* Re-only functions: bit-identical to the real part of the full ones */
    size_t      bad = 0;
    fad_fixed_y fy;
    fad_any_z_re_eval(x, y, n, rs);
    for (k = 0; k < n; k++) bad += memcmp(&rs[k], &wr[k], sizeof(double)) != 0;
    for (k = 0; k < n; k++) {
      double r, i, q = fad_any_z_re_one(x[k], y[k]);
      fad_any_z_one(x[k], y[k], &r, &i);
      bad += memcmp(&q, &r, sizeof(double)) != 0;
      fad_fixed_y_init(y[k], &fy);
      q = fad_fixed_y_re_one(&fy, x[k]);
      bad += memcmp(&q, &r, sizeof(double)) != 0;
    }
    printf("  %-22s %-10s %s (%zu differences from the full functions)\n", "Re-only (_re_*)", argv[2],
           bad ? "FAIL" : "ok", bad);
    failures += bad != 0;
  }
  for (k = 0; k < n; k++) fad_any_z_one(x[k], y[k], wr + k, wi + k);
  report("fad_any_z_one", argv[2], p, wr, wi, n);
  { /* fast variant: own thresholds; no INVALID or DIVBYZERO (OVERFLOW as fad_any_z_eval) */
    const int chk = FAD_CAP_HUGE ? (FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW) : (FE_INVALID | FE_DIVBYZERO);
    int       ra;
    feclearexcept(FE_ALL_EXCEPT);
    fad_any_z_eval_fast(x, y, n, wr, wi);
    ra = fetestexcept(chk);
    report_t("fad_any_z_eval_fast", argv[2], p, wr, wi, n, &tol_fast);
    if (ra) {
      printf("  %-22s %-10s FAIL (fp exceptions: INVALID %d DIVBYZERO %d OVERFLOW %d)\n", "fad_any_z_eval_fast",
             argv[2], !!(ra & FE_INVALID), !!(ra & FE_DIVBYZERO), !!(ra & FE_OVERFLOW));
      failures++;
    }
  }

  if (lines) { /* groups of constant y, x sorted */
    size_t s, e, j;
    for (s = 0; s < n; s = e) {
      fad_fixed_y fy;
      for (e = s; e < n && y[e] == y[s]; e++) {
      }
      fad_fixed_y_init(y[s], &fy);
      fad_fixed_y_eval_split(&fy, x + s, e - s, wr + s, wi + s);
    }
    report("fad_fixed_y_eval_split", argv[2], p, wr, wi, n);
    for (s = 0; s < n; s = e) { /* unsorted: x reversed in every other block of 64 */
      fad_fixed_y fy;
      for (e = s; e < n && y[e] == y[s]; e++) {
      }
      for (j = s; j < e; j++) {
        const size_t b0 = s + ((j - s) / 64) * 64, b1 = (b0 + 64 < e) ? b0 + 64 : e;
        xs[j] = (((j - s) / 64) % 2) ? x[b1 - 1 - (j - b0)] : x[j];
      }
      fad_fixed_y_init(y[s], &fy);
      fad_fixed_y_eval(&fy, xs + s, e - s, rs + s, is + s);
      for (j = s; j < e; j++) {
        const size_t b0 = s + ((j - s) / 64) * 64, b1 = (b0 + 64 < e) ? b0 + 64 : e;
        const size_t jj = (((j - s) / 64) % 2) ? b1 - 1 - (j - b0) : j;
        wr[jj]          = rs[j];
        wi[jj]          = is[j];
      }
    }
    report("fad_fixed_y_eval", argv[2], p, wr, wi, n);
    { /* fad_fixed_y_re_eval, same unsorted order: bit-identical to Re of fad_fixed_y_eval */
      size_t bad = 0;
      for (s = 0; s < n; s = e) {
        fad_fixed_y fy;
        for (e = s; e < n && y[e] == y[s]; e++) {
        }
        fad_fixed_y_init(y[s], &fy);
        fad_fixed_y_eval(&fy, xs + s, e - s, rs + s, is + s);
        fad_fixed_y_re_eval(&fy, xs + s, e - s, is + s);
        for (j = s; j < e; j++) bad += memcmp(&rs[j], &is[j], sizeof(double)) != 0;
        /* eval_split on the unsorted x: detected, same values as fad_fixed_y_eval */
        fad_fixed_y_eval_split(&fy, xs + s, e - s, is + s, wi + s);
        for (j = s; j < e; j++) bad += memcmp(&rs[j], &is[j], sizeof(double)) != 0;
      }
      printf("  %-22s %-10s %s (%zu differences; also eval_split on unsorted x)\n", "fad_fixed_y_re_eval", argv[2],
             bad ? "FAIL" : "ok", bad);
      failures += bad != 0;
    }
    /* fast variants: sorted (split) and the same unsorted order; eval_split_fast on the
     * unsorted x must give the values of eval_fast */
    for (s = 0; s < n; s = e) {
      fad_fixed_y fy;
      for (e = s; e < n && y[e] == y[s]; e++) {
      }
      fad_fixed_y_init(y[s], &fy);
      fad_fixed_y_eval_split_fast(&fy, x + s, e - s, wr + s, wi + s);
    }
    report_t("fad_fixed_y_eval_split_fast", argv[2], p, wr, wi, n, &tol_fast);
    {
      size_t bad = 0;
      for (s = 0; s < n; s = e) {
        fad_fixed_y fy;
        for (e = s; e < n && y[e] == y[s]; e++) {
        }
        fad_fixed_y_init(y[s], &fy);
        fad_fixed_y_eval_fast(&fy, xs + s, e - s, rs + s, is + s);
        for (j = s; j < e; j++) {
          const size_t b0 = s + ((j - s) / 64) * 64, b1 = (b0 + 64 < e) ? b0 + 64 : e;
          const size_t jj = (((j - s) / 64) % 2) ? b1 - 1 - (j - b0) : j;
          wr[jj]          = rs[j];
          wi[jj]          = is[j];
        }
        fad_fixed_y_eval_split_fast(&fy, xs + s, e - s, rs + s, is + s);
        for (j = s; j < e; j++) {
          const size_t b0 = s + ((j - s) / 64) * 64, b1 = (b0 + 64 < e) ? b0 + 64 : e;
          const size_t jj = (((j - s) / 64) % 2) ? b1 - 1 - (j - b0) : j;
          bad += memcmp(&rs[j], &wr[jj], sizeof(double)) != 0 || memcmp(&is[j], &wi[jj], sizeof(double)) != 0;
        }
      }
      report_t("fad_fixed_y_eval_fast", argv[2], p, wr, wi, n, &tol_fast);
      printf("  %-22s %-10s %s (%zu differences from fad_fixed_y_eval_fast)\n", "split_fast, unsorted x", argv[2],
             bad ? "FAIL" : "ok", bad);
      failures += bad != 0;
    }
    for (s = 0; s < n; s = e) {
      fad_fixed_y fy;
      for (e = s; e < n && y[e] == y[s]; e++) {
      }
      fad_fixed_y_init(y[s], &fy);
      for (j = s; j < e; j++) fad_fixed_y_one(&fy, x[j], wr + j, wi + j);
    }
    report("fad_fixed_y_one", argv[2], p, wr, wi, n);
  }
  free(p);
  free(x);
  free(y);
  free(wr);
  free(wi);
  free(xs);
  free(rs);
  free(is);
  return failures;
}
