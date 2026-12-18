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

/* Faddeeva function w(x + i y) on a line of constant y, pure C99 (also valid C++).
 *
 * The values agree with fad_any_z (same methods); the evaluator precomputes what depends
 * on y only, and fad_fixed_y_eval_split() exploits sorted x by splitting it into intervals:
 *   y >= 1 (FAD_TRAP_YMAX): Weideman (1994) for |z| < R = 8, Laplace asymptotic series beyond;
 *   0 <= y < 1: Maclaurin series for |z| < 1, modified trapezoidal rule (Al Azah &
 *     Chandler-Wilde 2021) for 1 <= |z| < R, series beyond, plus the Stokes term
 *     exp(-z^2) for y < 0.1 where it is not negligible;
 *   y < 0, y > 1e150, NaN, inf, and |x| >= 1e150: the general fad_any_z path.
 * The *_fast functions use the 11/12 method in 1 <= |z| < R for 0 <= y < 1 (faster, Re w
 * less accurate near the real axis), as fad_any_z_eval_fast.
 * Re w and Im w are computed with relative accuracy also for y -> 0 (where Re w is
 * exponentially small compared with |w| in the wings): measured <= 2e-15 on the test lines.
 * fad_fixed_y_eval_split() is the fast path for x non decreasing and without NaN; any
 * other x is detected (one comparison pass) and evaluated as fad_fixed_y_eval(), which
 * takes any x.
 * Arrays: in-place evaluation (wr or wi aliasing x) is not allowed. */
#ifndef FADDEEVA_C99_FIXED_Y_H
#define FADDEEVA_C99_FIXED_Y_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  double y, y2;
  double d_re, n_re;   /* L + y, L - y              (Weideman, y >= 1; fast: y >= 0.1) */
  double d_re2, n_re2; /* (L + y)^2, (L - y)^2 */
  double c0;           /* L^2 - y^2 */
  double xm;           /* 0 <= y < 1: Maclaurin series for |x| < xm = sqrt(1 - y^2) */
  double xw;           /* wings for |x| >= xw = sqrt(R^2 - y^2) */
  double xE;           /* Stokes term exp(-z^2) added in the wings for |x| < xE */
  double eq;           /* exp(-2 pi y / h) of the trapezoidal rule */
  int    mode;         /* 0: y >= 1; 1: 0 <= y < 1; 2: y < 0 or not finite (general path) */
} fad_fixed_y;

/** prepare the evaluator for the given y (any value) */
void
fad_fixed_y_init(const double y, fad_fixed_y *f);

/** |z| at and above which the asymptotic series is used (R = 8) */
double
fad_fixed_y_threshold(void);

/** w(x + i y), single value */
void
fad_fixed_y_one(const fad_fixed_y *f, const double x, double *wr, double *wi);

/** w(x_j + i y), j < n, any order of x */
void
fad_fixed_y_eval(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi);

/** same, fast path for x non decreasing without NaN (always checked: otherwise as fad_fixed_y_eval) */
void
fad_fixed_y_eval_split(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi);

/** fast variants of fad_fixed_y_eval and fad_fixed_y_eval_split: for 0 <= y < 1 and
 *  1 <= |z| < 8 the 11/12 method (Weideman at fixed y for y >= 0.1; below, Weideman on the
 *  real axis + Taylor in iy + exp(-z^2)) instead of the trapezoidal rule; y >= 1 and the
 *  other regions as the high-accuracy functions; y < 0 / not finite: fad_any_z_eval_fast.
 *  Re w loses accuracy near the real axis (see README) */
void
fad_fixed_y_eval_fast(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi);
void
fad_fixed_y_eval_split_fast(const fad_fixed_y *f, const double *x, const size_t n, double *wr, double *wi);

/** Re w(x + i y) only, single value */
double
fad_fixed_y_re_one(const fad_fixed_y *f, const double x);

/** Re w(x_j + i y), j < n, any order of x (sorted chunks take the interval split) */
void
fad_fixed_y_re_eval(const fad_fixed_y *f, const double *x, const size_t n, double *wr);

#ifdef __cplusplus
}
#endif

#endif
