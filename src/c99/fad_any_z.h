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

/* Faddeeva function w(z) = exp(-z^2) erfc(-iz) for arbitrary complex z, pure C99
 * (also valid C++). Methods, by region (z' = z for Im z >= 0, -z for Im z < 0):
 *   |z|^2 < 1        : Maclaurin series sum (iz)^n / Gamma(n/2 + 1), 40 terms, on z
 *                      itself (no reflection);
 *   1 <= |z| < R = 8, |Im z| < 1 : modified trapezoidal rule with 14 nodes (Al Azah and
 *                      Chandler-Wilde 2021), reflection and pole term inside the kernel
 *                      (fad_any_z_eval_fast: Weideman, and for |Im z| < 0.1 Weideman on the
 *                      real axis + Taylor in i Im z + E, the 11/12 method);
 *   |z| < R, |Im z| >= 1 : Weideman (1994) N = 44 on z', then w = 2E - w(-z) for Im z < 0;
 *   |z| >= R         : Laplace asymptotic series (17 terms, scaled against overflow),
 *                      plus the Stokes term E = exp(-z^2) for Im z' < 0.1 where it is not
 *                      negligible; Im z < 0: 2E - w(-z).
 * Both components keep their relative accuracy where they are well conditioned, also
 * near the real axis where Re w = exp(-x^2) is tiny compared with Im w. Non-finite
 * inputs give the limits of w (or NaN, as the MIT Faddeeva package).
 * The array version classifies each chunk of 512 points, packs every class into
 * contiguous buffers and runs vectorizable kernels on them; plain C99, no intrinsics,
 * for any target (x86 SSE2 .. AVX-512, ARM NEON / SVE / SVE2, ...).
 * Arrays: wr and wi must not alias x or y. */
#ifndef FADDEEVA_C99_ANY_Z_H
#define FADDEEVA_C99_ANY_Z_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** w(a + i b), single value, a and b arbitrary */
void
fad_any_z_one(const double a, const double b, double *wr, double *wi);

/** w(x_j + i y_j), j < n, any order, any sign of y_j (high-accuracy variant) */
void
fad_any_z_eval(const double *x, const double *y, const size_t n, double *wr, double *wi);

/** w(x_j + i y_j), j < n, fast variant: as fad_any_z_eval except in 1 <= |z| < 8,
 *  |Im z| < 1, where the 11/12 method is used (Weideman for |Im z| >= 0.1; below, Weideman
 *  on the real axis + Taylor in i Im z + exp(-z^2)). Faster there, but Re w loses accuracy
 *  near the real axis (up to ~1e2 kappa u instead of <= 10); see README */
void
fad_any_z_eval_fast(const double *x, const double *y, const size_t n, double *wr, double *wi);

/** Re w(a + ib) only (Voigt function K(a, b) for b > 0), with the componentwise accuracy of
 *  fad_any_z_one; same regions, the Im part is not formed in the trapezoidal region */
double
fad_any_z_re_one(const double a, const double b);

/** Re w(x_j + i y_j), j < n (as fad_any_z_eval without the Im output) */
void
fad_any_z_re_eval(const double *x, const double *y, const size_t n, double *wr);

#ifdef __cplusplus
}
#endif

/* C99 complex convenience, only for C callers */
#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L && !defined(__STDC_NO_COMPLEX__)
#include <complex.h>
static inline double complex
fad_any_z_w(double complex z) {
  double wr, wi;
  fad_any_z_one(creal(z), cimag(z), &wr, &wi);
  return wr + I * wi;
}
#endif

#endif
