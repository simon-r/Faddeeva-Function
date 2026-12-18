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

/* bench_c99: ns per value of the C99 functions on the distributions of the critical
 * review (2026-12-12), n = 4096, best of 7 runs of >= 50 ms each. */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "fad_any_z.h"
#include "fad_fixed_y.h"

enum { N = 4096 };
static double x[N], y[N], wr[N], wi[N];
static unsigned long long s;

static double
U(void) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (double)(s >> 11) * 0x1p-53;
}
static double
now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static int
cmp(const void *a, const void *b) {
  const double u = *(const double *)a, v = *(const double *)b;
  return u < v ? -1 : u > v;
}

static fad_fixed_y fy;
static void
f_any(void) {
  fad_any_z_eval(x, y, N, wr, wi);
}
static void
f_fast(void) {
  fad_any_z_eval_fast(x, y, N, wr, wi);
}
static void
f_re(void) {
  fad_any_z_re_eval(x, y, N, wr);
}
static void
f_re1(void) {
  int i;
  for (i = 0; i < N; i++) wr[i] = fad_any_z_re_one(x[i], y[i]);
}
static void
f_one(void) {
  size_t i;
  for (i = 0; i < N; i++) fad_any_z_one(x[i], y[i], wr + i, wi + i);
}
static void
f_split(void) {
  fad_fixed_y_eval_split(&fy, x, N, wr, wi);
}
static void
f_eval(void) {
  fad_fixed_y_eval(&fy, x, N, wr, wi);
}
static void
f_split_fast(void) {
  fad_fixed_y_eval_split_fast(&fy, x, N, wr, wi);
}
static void
f_eval_fast(void) {
  fad_fixed_y_eval_fast(&fy, x, N, wr, wi);
}
static void
f_fone(void) {
  size_t i;
  for (i = 0; i < N; i++) fad_fixed_y_one(&fy, x[i], wr + i, wi + i);
}

static double
timeit(void (*f)(void)) {
  double best = 1e30;
  int    r;
  for (r = 0; r < 7; r++) {
    int    reps = 0;
    double t0 = now(), t;
    do {
      f();
      reps++;
      t = now() - t0;
    } while (t < 0.05);
    t = t / reps / N * 1e9;
    if (t < best) best = t;
  }
  return best;
}

int
main(void) {
  const char *names[] = {"core  x[-10,10] y[0,10]",   "near  x[-30,30] y 1e-14..0.1", "mixed x[-60,60] y 1e-6..1e3",
                         "wide  |x|,y 1e-6..1e6",     "neg   x[-10,10] y[-5,5]",      "line  y=1e-3, x sorted",
                         "line  y=1,    x sorted",    "line  y=100,  x sorted",       "line  y=1e-8, x sorted",
                         "line  y=1e-3, x unsorted",  "line  y=1,    x unsorted",   "disk  |z| < 1",
                         "trap  1<=|z|<8, |y|<1",     "box5  x[-10,10] y[0,5]",       "line  y=0.3,  x sorted"};
  int         d, i;
  printf("ns per value, n = %d (best of 7)\n\n", N);
  printf("%-30s %9s %9s %9s %9s %9s | %9s %9s %9s %9s %9s\n", "input", "any eval", "any fast", "any one", "re eval",
         "re one", "fy split", "split f", "fy eval", "eval f", "fy one");
  for (d = 0; d < 15; d++) {
    const int line = (d >= 5 && d < 11) || d == 14, sorted = (line && d < 9) || d == 14;
    s              = 88172645463325252ULL + (unsigned long long)d;
    for (i = 0; i < N; i++) {
      switch (d) {
      case 0: x[i] = -10 + 20 * U(); y[i] = 10 * U(); break;
      case 1: x[i] = -30 + 60 * U(); y[i] = pow(10, -14 + 13 * U()); break;
      case 2: x[i] = -60 + 120 * U(); y[i] = pow(10, -6 + 9 * U()); break;
      case 3: x[i] = (U() < 0.5 ? -1 : 1) * pow(10, -6 + 12 * U()); y[i] = pow(10, -6 + 12 * U()); break;
      case 4: x[i] = -10 + 20 * U(); y[i] = -5 + 10 * U(); break;
      case 11: do { x[i] = -1 + 2 * U(); y[i] = -1 + 2 * U(); } while (x[i] * x[i] + y[i] * y[i] >= 1); break;
      case 12:
        do { x[i] = -8 + 16 * U(); y[i] = -1 + 2 * U(); } while (x[i] * x[i] + y[i] * y[i] < 1 || x[i] * x[i] + y[i] * y[i] >= 64);
        break;
      case 13: x[i] = -10 + 20 * U(); y[i] = 5 * U(); break;
      default:
        x[i] = -60 + 120 * U();
        y[i] = (d == 5 || d == 9) ? 1e-3 : (d == 6 || d == 10) ? 1 : d == 7 ? 100 : d == 14 ? 0.3 : 1e-8;
      }
    }
    if (sorted) qsort(x, N, sizeof x[0], cmp);
    printf("%-30s %9.2f %9.2f %9.2f %9.2f %9.2f", names[d], timeit(f_any), timeit(f_fast), timeit(f_one), timeit(f_re),
           timeit(f_re1));
    if (line) {
      fad_fixed_y_init(y[0], &fy);
      if (sorted)
        printf(" | %9.2f %9.2f", timeit(f_split), timeit(f_split_fast));
      else
        printf(" | %9s %9s", "-", "-");
      printf(" %9.2f %9.2f %9.2f", timeit(f_eval), timeit(f_eval_fast), timeit(f_fone));
    }
    printf("\n");
    fflush(stdout);
  }
  printf("\nany = fad_any_z_eval (arrays, high accuracy) / _eval_fast (fast variant) / _one (one call per value);\n"
         "re = Re w only (_re_eval / _re_one); fy = fad_fixed_y: eval_split (x sorted), split f = eval_split_fast,\n"
         "eval (any order), eval f = eval_fast, one.\n");
  return 0;
}
