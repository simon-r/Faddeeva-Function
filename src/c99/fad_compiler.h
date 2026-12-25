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

/* Compiler settings of the C99 sources: the first header included by every .c file, before any
 * other. It acts on these files only, not on the program that uses them.
 *
 * 1. IEEE arithmetic. With -ffast-math and similar options the exact products, two_sum, the
 *    rounding by a shifter and the tests for NaN would be simplified away. The pragmas below
 *    restore the IEEE semantics inside these files, whatever the options of the project. They are
 *    the first of three protections, and not a complete one: the GCC manual advises against the
 *    optimize pragma in production code, and with GCC 13 comparisons with NaN stay wrong. The
 *    second are the value barriers and the tests on the bits of fad_internal.h, which do not
 *    depend on the pragmas and are active in every build that declares fast-math
 *    (FAD_FAST_MATH_DECLARED, read before the pragmas change the macros). The third is
 *    fad_selftest() (fad_selftest.h), which checks the results in the final program.
 * 2. Vectorization. GCC at -O2 vectorizes only loops with a very cheap model, which leaves most of
 *    the kernels scalar (up to 6 times slower): the kernels ask for -O3 with the dynamic cost
 *    model. Not at -O0, -Og, -Os. clang vectorizes at -O2 by itself, icx needs -O3.
 *
 * FAD_NO_PRAGMAS disables this header, FAD_NO_EXTENSIONS too (plain ISO C99): then the value
 * barriers alone protect from fast-math, and the speed needs -O3. */
#ifndef FADDEEVA_C99_COMPILER_H
#define FADDEEVA_C99_COMPILER_H

/* icx: value-unsafe optimizations by default, and it does not declare them */
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || defined(__INTEL_LLVM_COMPILER)
#define FAD_FAST_MATH_DECLARED 1
#elif defined(__FINITE_MATH_ONLY__)
#if __FINITE_MATH_ONLY__
#define FAD_FAST_MATH_DECLARED 1
#endif
#endif
#ifndef FAD_FAST_MATH_DECLARED
#define FAD_FAST_MATH_DECLARED 0
#endif

/* clang implements __arithmetic_fence on these targets only (elsewhere it is an error, although
 * __has_builtin says yes) */
#if defined(__clang__) && !defined(FAD_NO_EXTENSIONS) && defined(__has_builtin) && \
    (defined(__x86_64__) || defined(__i386__) || defined(__aarch64__))
#if __has_builtin(__arithmetic_fence)
#define FAD_HAS_FENCE 1
#endif
#endif

#if !defined(FAD_NO_PRAGMAS) && !defined(FAD_NO_EXTENSIONS)
#define FAD_PRAGMAS_ACTIVE 1
#if defined(__clang__) /* also icx */
#pragma float_control(precise, on)
#pragma clang fp reassociate(off)
#if __clang_major__ >= 11
#if defined(FAD_USE_FMA) && !FAD_USE_FMA
#pragma clang fp contract(off) /* Dekker products */
#else
#pragma clang fp contract(fast) /* as -ffp-contract=fast; float_control sets it to "on" */
#endif
#endif
#elif defined(__GNUC__) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER)
#if defined(__OPTIMIZE__) && !defined(__OPTIMIZE_SIZE__)
#pragma GCC optimize("O3", "vect-cost-model=dynamic")
#endif
#pragma GCC optimize("no-fast-math", "no-unsafe-math-optimizations", "no-associative-math", "no-reciprocal-math", \
                     "no-finite-math-only", "signed-zeros", "trapping-math")
#if defined(FAD_USE_FMA) && !FAD_USE_FMA
#pragma GCC optimize("fp-contract=off") /* Dekker products */
#endif
#elif defined(_MSC_VER)
#pragma float_control(precise, on) /* not tested */
#endif
#endif

/* extended precision (x87, FLT_EVAL_METHOD = 2): the exact products and the shifter are wrong when
 * the compiler keeps the intermediate results in 80 bits (-fexcess-precision=fast, the default of
 * GCC outside -std=c99) */
#include <float.h>
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD == 2 && defined(__GNUC__)
#pragma GCC warning "Faddeeva C99: extended precision arithmetic (x87); use SSE2 (-msse2 -mfpmath=sse)"
#endif

#endif
