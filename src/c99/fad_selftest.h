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

/* Check of the Faddeeva functions in the program that uses them. */
#ifndef FADDEEVA_C99_SELFTEST_H
#define FADDEEVA_C99_SELFTEST_H

#ifdef __cplusplus
extern "C" {
#endif

/* bits of the result of fad_selftest */
#define FAD_SELFTEST_ACCURACY 1  /* a value is not within its tolerance (or NaN) */
#define FAD_SELFTEST_SPECIAL 2   /* inf, NaN or signed zero not as documented */
#define FAD_SELFTEST_REAL_PART 4 /* the Re w functions differ in bits from the complete ones */
#define FAD_SELFTEST_ROUNDING 8  /* the rounding mode is not round-to-nearest */
#define FAD_SELFTEST_X87 16      /* compiled for extended precision (FLT_EVAL_METHOD = 2) */

/** 0 if the functions work in this executable, with its compiler, options, linking and current
 *  floating point environment; otherwise the OR of the bits above. It evaluates every function
 *  on 47 reference points of all the regions (about 0.1 ms): meant to be called once, at the
 *  start of the program or in its tests, above all when the sources are compiled with
 *  -ffast-math or with a compiler not listed in the README. */
int
fad_selftest(void);

#ifdef __cplusplus
}
#endif

#endif
