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

/* Build-time configuration of the C99 Faddeeva kernels.
 *   FAD_N : Weideman order, core with |Im z| >= 1 (24, 32 or 44; default 44)
 *   FAD_M : asymptotic order in the wings (11, 13, 17 or 23; default 17)
 *   FAD_BLOCK : lanes of the blocked recurrence (default 64; 32 is better with
 *               256-bit vectors)
 *   FAD_USE_FMA=0|1 : force the FMA decision (default: detected, see below)
 *   FAD_NO_EXTENSIONS : no compiler extension (attributes, pragmas, intrinsics): plain ISO C99
 *               (GCC does not vectorize the trapezoidal kernel then: ~6 times slower there)
 *   FAD_NO_PRAGMAS : without the pragmas of fad_compiler.h (IEEE arithmetic and -O3 for these
 *               files); the value barriers and the tests on the bits stay
 *   FAD_LANES=4|8 : points per vector in the trapezoidal kernel of the arrays (default: by
 *               target, see below)
 *   FAD_SEL_INTRINSICS: x86 intrinsics (AVX-512 or AVX2) for the selection of the points of
 *                       each region in the arrays at fixed y (opt-in, see below)
 *   FAD_SEL_IDX8=0|1 : arrays at fixed y: index lists 8 at a time or per lane (default: by
 *               target, see below)
 *   FAD_CAP_HUGE=0|1 : array functions only (the single-value ones never raise it): 1 = no
 *               spurious FE_OVERFLOW for |z| > ~1e154 (|x|, |y| capped at 2^500 where only
 *               the region is decided), 3-9% slower (VM Xeon, AVX-512 and AVX2); 0 (default)
 *               = faster, FE_OVERFLOW may be raised for |z| > ~1e154. Same results.
 *   FAD_TRAP_DIVGROUP=1|4 : nodes of the trapezoidal rule per shared division (default
 *               4, or 1 on x86 without AVX-512); see fad_internal.h for the other
 *               region parameters (FAD_TRAP_N, FAD_TRAP_YMAX, FAD_MAC_N)
 *   FAD_NO_FLAG_CHECK : accepted for compatibility, no effect: the sources no longer refuse
 *               -ffast-math and the other value-unsafe flags (see fad_internal.h)
 *   FAD_VALUE_BARRIER=0|1 : overrides the automatic choice of the value barriers that keep
 *               the results right under floating point reassociation (fad_internal.h):
 *               1 = XOR barriers (any compiler, any flags), 0 = none (only for flags that
 *               do not reassociate)
 *   FAD_BIT_TESTS=0|1 : overrides the automatic choice of the inf/NaN tests on the hot
 *               paths (fad_internal.h): 1 = on the bits (needed with -ffinite-math-only),
 *               0 = floating point comparisons (only for flags that keep NaN)
 *   FAD_ZERO_SIGN_ONE=0|1 : overrides the automatic choice (fad_internal.h): 1 = the
 *               single-value calls set the sign of Im w(+-0 + iy) for |z| < 1 also with
 *               -fno-signed-zeros (on by default only with -ffast-math and similar)
 * Pass them with -D when compiling the .c files.
 *
 * The sources are C99 and also valid C++ (C++11 .. C++17 and later, compiled as C++ with
 * e.g. g++ -x c++): `restrict` goes through FAD_RESTRICT, there are no VLAs, compound
 * literals, designated initializers or implicit void* conversions.
 *
 * The C99 sources contain no intrinsics and no target-specific code: x86 (SSE2 ..
 * AVX-512), ARM (NEON, SVE, SVE2), POWER, RISC-V are all served by the same loops,
 * written so that GCC and Clang auto-vectorize them also on targets without masked
 * instructions (selects are bitwise, no data-dependent control flow in the kernels). */
#ifndef FADDEEVA_C99_CONFIG_H
#define FADDEEVA_C99_CONFIG_H

#ifndef FAD_N
#define FAD_N 44
#endif
#ifndef FAD_M
#define FAD_M 17
#endif
#ifndef FAD_BLOCK
#define FAD_BLOCK 64
#endif

#define FAD_CAT3_(a, b, c) a##b##c
#define FAD_CAT3(a, b, c) FAD_CAT3_(a, b, c)
#define FAD_A_TAB FAD_CAT3(fad_w, FAD_N, _A)
#define FAD_L FAD_CAT3(FAD_W, FAD_N, _L)
#define FAD_C_TAB FAD_CAT3(fad_a, FAD_M, _C)
#define FAD_THRESHOLD FAD_CAT3(FAD_A, FAD_M, _THRESHOLD)

/* fma() only where the hardware has it: FP_FAST_FMA (C99, math.h) or the compilers'
 * target macros. Otherwise fma() would be a slow library call: FAD_FMA falls back to
 * a*b+c and the exact products use Dekker's splitting (same accuracy, more flops).
 * The hot loops call FAD_FMA explicitly, so FMA is used also in ISO mode, where GCC
 * does not contract a*b+c by itself (-ffp-contract=off is the default of -std=c99).
 * With FAD_USE_FMA=0 on a machine with FMA also pass -ffp-contract=off (Dekker): fad_compiler.h asks
 * for it, but clang's code generation follows the option. */
#include <math.h>
#if defined(FAD_USE_FMA)
#define FAD_HAVE_FMA FAD_USE_FMA
#elif defined(FP_FAST_FMA) || defined(__FP_FAST_FMA) || defined(__FMA__) || defined(__ARM_FEATURE_FMA) || \
    defined(__aarch64__) || defined(_M_ARM64) || (defined(_MSC_VER) && defined(__AVX2__))
#define FAD_HAVE_FMA 1
#else
#define FAD_HAVE_FMA 0
#endif

/* clang gives the calls of fma the fast-math flags of the command line, not those of the pragmas of
 * fad_compiler.h (checked in the LLVM code of clang 18), and then rewrites them. The argument of
 * __arithmetic_fence follows the pragmas; with reassociation off the fence itself is not emitted. */
#if FAD_HAVE_FMA && defined(FAD_HAS_FENCE) && defined(FAD_PRAGMAS_ACTIVE)
#define FAD_FMA(a, b, c) __arithmetic_fence(fma((a), (b), (c)))
#elif FAD_HAVE_FMA
#define FAD_FMA(a, b, c) fma((a), (b), (c))
#else
#define FAD_FMA(a, b, c) ((a) * (b) + (c))
#endif

/* restrict: keyword in C99, extension in C++ (GCC, Clang, MSVC, Intel) */
#if defined(__cplusplus)
#if !defined(FAD_NO_EXTENSIONS) && (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define FAD_RESTRICT __restrict
#else
#define FAD_RESTRICT
#endif
#else
#define FAD_RESTRICT restrict
#endif

/* compile-time check, valid in C99 and C++ (no _Static_assert / static_assert needed):
 * a negative array size when cond is false */
#define FAD_CAT2_(a, b) a##b
#define FAD_CAT2(a, b) FAD_CAT2_(a, b)
#define FAD_STATIC_ASSERT(cond, tag) typedef char FAD_CAT2(fad_static_assert_, tag)[(cond) ? 1 : -1]

/* always-inline, 64-byte stack alignment and unroll hints: compiler extensions, empty
 * for strict ISO C99 compilers (they are performance hints only) */
#if !defined(FAD_NO_EXTENSIONS) && (defined(__GNUC__) || defined(__clang__))
#define FAD_INLINE static inline __attribute__((always_inline))
#define FAD_NOINLINE __attribute__((noinline))
#define FAD_ALIGN64 __attribute__((aligned(64)))
#if defined(__clang__)
#define FAD_UNROLL _Pragma("clang loop unroll(full)")
#else
#define FAD_UNROLL _Pragma("GCC unroll 16")
#endif
#elif !defined(FAD_NO_EXTENSIONS) && defined(_MSC_VER)
#define FAD_INLINE static __forceinline
#define FAD_NOINLINE __declspec(noinline)
#define FAD_ALIGN64
#define FAD_UNROLL
#else
#define FAD_INLINE static inline
#define FAD_NOINLINE
#define FAD_ALIGN64
#define FAD_UNROLL
#endif

/* the lanes of a loop are independent: without it the Intel compiler (icx) at -O2 leaves the
 * trapezoidal kernel scalar, 6 times slower */
#if defined(__INTEL_LLVM_COMPILER) && !defined(FAD_NO_EXTENSIONS)
#define FAD_IVDEP _Pragma("ivdep")
#else
#define FAD_IVDEP
#endif

/* FAD_LANES: points in one vector of the trapezoidal kernel of the arrays, 4 or 8. The tables of
 * its nodes (fad_trap_coeffs.h) hold every value once per lane, and its last points are evaluated
 * in a vector, or half of it, filled with padding. Default: 8 with AVX-512 and where the length of
 * the vectors is not known to the compiler (SVE, RISC-V: the loops over 8 points take whole vectors
 * up to 512 bits); 4 elsewhere, also with 128-bit vectors (SSE2, NEON), because clang leaves a loop
 * over 2 points scalar. The other value costs time, not accuracy */
#ifndef FAD_LANES
#if defined(__AVX512F__) || defined(__ARM_FEATURE_SVE) || defined(__riscv_vector)
#define FAD_LANES 8
#else
#define FAD_LANES 4
#endif
#endif

/* index lists of the selection (arrays at fixed y): 8 indices per vector store, or one per
 * lane. The 8-wide form needs a byte -> 32-bit widening instruction (SSE4.1 pmovzxbd, AVX2,
 * NEON, SVE); on x86 without SSE4.1 (baseline SSE2) the per-lane loop was 5-13% faster on
 * mixed input, with AVX-512 the 8-wide form up to 14% faster (VM Xeon; ARM not measured).
 * -DFAD_SEL_IDX8=0|1 forces the choice. */
#ifndef FAD_SEL_IDX8
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && !defined(__SSE4_1__) && \
    !defined(__AVX__)
#define FAD_SEL_IDX8 0
#else
#define FAD_SEL_IDX8 1
#endif
#endif

#ifndef FAD_CAP_HUGE
#define FAD_CAP_HUGE 0
#endif

/* opt-in (-DFAD_SEL_INTRINSICS), x86 only: AVX-512 (compress / expand) or AVX2 (permutation
 * tables) for the selection of the points of each region in the arrays at fixed y. Off by
 * default: on the test machine (Xeon, AVX-512) both were slower than the portable index
 * lists (e.g. 8.3 -> 9.8 ns per value on mixed input). Every other CPU: portable C99. */
#if defined(FAD_SEL_INTRINSICS) && !defined(FAD_NO_EXTENSIONS) && (defined(__x86_64__) || defined(_M_X64))
#if defined(__AVX512F__)
#define FAD_SEL_AVX512 1
#elif defined(__AVX2__)
#define FAD_SEL_AVX2 1
#endif
#endif

/* single-value kernels vectorize inside one call over 2 or 4 lanes: on x86 with AVX-512,
 * GCC would otherwise widen them to 512 bits (slow 512-bit division, wasted lanes) */
#if !defined(FAD_NO_EXTENSIONS) && defined(__GNUC__) && !defined(__clang__) && defined(__AVX512F__) && \
    (defined(__x86_64__) || defined(__i386__))
#define FAD_ONE_VEC __attribute__((target("prefer-vector-width=256")))
#else
#define FAD_ONE_VEC
#endif

#endif
