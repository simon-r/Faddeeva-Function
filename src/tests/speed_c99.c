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

/* speed_c99: are the array functions vectorized? For the three regions with a vector kernel it
 * prints ns per value of the arrays and of the single-value call, and their ratio. A scalar kernel
 * makes the array as slow as the single call or slower (ratio 1.0-1.5), a vectorized one takes
 * 0.2-0.86 of it (AVX-512 .. SSE2). The ratio does not depend on the clock and little on the load.
 *   speed_c99           prints a warning if a ratio is above the limit
 *   speed_c99 strict    the same, and exits with 1 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "fad_any_z.h"

enum { N = 2048, RUNS = 15 };
#define LIMIT 0.95

static double x[N], y[N], wr[N], wi[N];

static double
now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

/* best ns per value over RUNS runs, alternating the two functions */
static void
measure(double *array, double *one) {
  volatile double sink = 0;
  int             r, k;
  *array = *one = 1e30;
  for (r = 0; r < RUNS; r++) {
    double t0, t1, t2;
    t0 = now();
    for (k = 0; k < 4; k++) {
      fad_any_z_eval(x, y, N, wr, wi);
      sink += wr[k];
    }
    t1 = now();
    for (k = 0; k < N; k++) fad_any_z_one(x[k], y[k], wr + k, wi + k);
    t2 = now();
    sink += wr[1];
    *array = fmin(*array, (t1 - t0) / (4.0 * N));
    *one = fmin(*one, (t2 - t1) / N);
  }
  (void)sink;
}

int
main(int argc, char **argv) {
  /* r0 <= |z| < r1, y0 <= Im z < y1 */
  static const struct {
    const char *name;
    double      r0, r1, y0, y1;
  } region[3] = {{"trapezoidal, 1 <= |z| < 8, |y| < 1", 1.0, 8.0, 0.0, 1.0},
                 {"Weideman, |z| < 8, y >= 1", 1.0, 8.0, 1.0, 8.0},
                 {"trapezoidal, y < 0", 1.0, 8.0, -1.0, 0.0}};
  const int          strict = argc > 1 && strcmp(argv[1], "strict") == 0;
  unsigned long long s = 88172645463325252ull;
  int                i, bad = 0;
  printf("%-36s %10s %10s %8s\n", "ns per value", "array", "one value", "ratio");
  for (i = 0; i < 3; i++) {
    double a, o;
    int    k = 0;
    while (k < N) {
      double u, v, r;
      s ^= s << 13, s ^= s >> 7, s ^= s << 17;
      u = (double)(s >> 11) * 0x1p-53;
      s ^= s << 13, s ^= s >> 7, s ^= s << 17;
      v = (double)(s >> 11) * 0x1p-53;
      u = region[i].r1 * (2.0 * u - 1.0);
      v = region[i].y0 + (region[i].y1 - region[i].y0) * v;
      r = sqrt(u * u + v * v);
      if (r >= region[i].r0 && r < region[i].r1) {
        x[k] = u;
        y[k++] = v;
      }
    }
    measure(&a, &o);
    printf("%-36s %10.1f %10.1f %8.2f%s\n", region[i].name, a, o, a / o, a > LIMIT * o ? "  <-- not vectorized?" : "");
    bad |= a > LIMIT * o;
  }
  if (bad)
    printf("WARNING: an array function costs about as much as one call per value: probably the compiler does not\n"
           "vectorize the kernels. Use GCC or clang with -O2 or -O3 and -march=native, without\n"
           "FAD_NO_EXTENSIONS and FAD_NO_PRAGMAS, and see \"Speed and vectorization\" in the README.\n");
  return strict && bad;
}
