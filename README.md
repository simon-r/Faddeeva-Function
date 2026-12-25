# Faddeeva w(z)




![Faddeeva function w(z) on the complex plane: domain colouring, log10|w|, Re w, Im w and Voigt profiles](src/docs/faddeeva_colormap.png)

## fixed-y and any-z kernels (C99 and C++)

**Contents**

- [C99 accuracy on one reference set](#c99-accuracy-on-one-reference-set-per-component-in-units-of-κu-and-floating-point-flags)
- [Usage](#usage)
- [MIT-compatible C++ signatures](README_MIT_Faddeeva.md)
- [Compilation flags and fast-math](#compilation-flags-and-fast-math)
- [Speed and vectorization](#speed-and-vectorization)
- [Self-test in your program](#self-test-in-your-program)
- [C99 method](#c99-method)
- [Measured results](#measured-results)
  - [`bench_rand N [points_per_line] [seed]`](#bench_rand-n-point_per_line-seed)
- [Python (`python/fastwofz`)](#python-pythonfastwofz)
- [Portability (x86, ARM, pure C++17)](#portability-x86-arm-pure-c17)
- [Known limitations](#known-limitations)
- [Files](#files)

Output of `python/demo_colormap.py`. The timings in the figure title were measured on a Core i7-9750H (AVX2), not on the Xeon used for the other measurements in this file.

Vectorizable kernels for $w(z)=e^{-z^2}\mathrm{erfc}(-iz)$: one family for constant $y=\Im z$ (x on a grid, Voigt profiles) and one for arbitrary $z$. The core is the **pure C99** code in `c99/`, which also compiles as C++17. The C++17 headers in `cpp/` are only an interface: every call goes to the C99 functions, so results and timings are the same. The package includes benchmarks and tests against mpmath references. The MIT Faddeeva package, used only for comparison, is downloaded by `make`.

**Python:** to install and use the package `fastwofz`, see [README_py.md](README_py.md).

The code is in [src/](src/): all the paths and commands in this file are relative to that folder.

| | C99 (`c99/`) | C++ (`cpp/`, calls the C99 code) |
|---|---|---|
| constant y, x on a grid | `fad_fixed_y_init(y, &f)`, `fad_fixed_y_eval / _eval_split / _one(&f, ...)`; fast: `fad_fixed_y_eval_fast / _eval_split_fast(&f, ...)` | `w_fixed_y(y).eval / eval_split / operator()` |
| any z, arrays | `fad_any_z_eval(x, y, n, wr, wi)` (high accuracy), `fad_any_z_eval_fast(x, y, n, wr, wi)` (fast) | `w_any_z::eval(x, y, n, wr, wi)` |
| any z, one value | `fad_any_z_one(a, b, &wr, &wi)`, `fad_any_z_w(double complex)` | `faddeeva_any_z::w(a, b)`, `w(std::complex)` |
| $\Re w$ only: Voigt $K(x,y)=\Re w(x+iy)$ | `fad_any_z_re_one(a, b)`, `fad_any_z_re_eval(x, y, n, wr)`, `fad_fixed_y_re_one(&f, x)`, `fad_fixed_y_re_eval(&f, x, n, wr)` | – |

C99 signature convention: inputs first (all `const`), then outputs. The only API difference from the 2026-12-11 version is the argument order of `fad_fixed_y_init(const double y, fad_fixed_y *f)`. Output arrays must not overlap input arrays. `fad_fixed_y` accepts any real y, including 0, negative values, inf and NaN. `fad_fixed_y_eval_split` accepts any x: if x is not in non-decreasing order or contains NaN, it detects this (one vectorized pass of comparisons) and computes as `fad_fixed_y_eval`.

**Two variants for arrays (since 2026-12-13).** The functions without a suffix are the high-accuracy variant (the version of the evening of 2026-12-12). The `_fast` functions (`fad_any_z_eval_fast`, `fad_fixed_y_eval_fast`, `fad_fixed_y_eval_split_fast`) have the same signature and differ only in the region $1\le\lvert z\rvert\lt8$, $\lvert\Im z\rvert\lt1$, where they use the array method of 2026-12-11 (Weideman; for $\lvert\Im z\rvert\lt0.1$, Weideman on the real axis + Taylor in $i\Im z$ + $e^{-z^2}$). They are faster there, but $\Re w$ loses accuracy near the real axis: up to about 170 κu instead of 10 (tables in "Measured results"). The disk $\lvert z\rvert\lt1$ (Maclaurin), the wings, the special values and the flags are the same as in the accurate variant. The one-value call and the $\Re w$-only functions (Voigt) exist only in high accuracy.

The `_re_` functions give the same $\Re w$ as the full functions, bit for bit (checked by `make test` on all the sets and on the special values), for any y. They are faster only in the trapezoidal region, where the sums for $\Im w$ are skipped.

## Usage

```
cd src
make             # build the library and all the programs in build/, without running them
                 # (downloads the MIT sources: needs curl and a network connection)
make test        # run all the checks (accuracy on the 16 reference sets, relative error for Im z < 0,
                 # special values, C++ interface, C99 sources as C++17, self-test, the same with
                 # -ffast-math); no MIT sources needed, works with -j
make compare     # comparison with MIT on data/ref_mpmath.txt
make clean       # remove build/
```

`make test` runs `cxx_check`, `selftest`, `special`, `lower`, `test_cpp`, `acc` and `check_fastmath`, which are also separate targets, and prints a warning if the array functions are not vectorized (`make check_speed` is the same check with an error); `make -k test` goes on after a failure.

The programs can also be run by hand, from `src/`:

```
build/example_c99                    # pure C99 usage example
build/example_cpp                    # usage example of the C++ interface (tests/example_cpp.cpp)
build/test data/ref_mpmath.txt       # accuracy against mpmath (C++ and C99)
build/special_c99                    # special values (Inf, NaN, signed zeros, overflow, underflow)
build/selftest_c99                   # fad_selftest(), with the flags of the library
build/speed_c99                      # are the array functions vectorized?

# Im z < 0 with |x| ~ |y| up to DBL_MAX and near overflow: relative error, signs, infinities
zcat data/lower_half_plane.txt.gz > build/lower_half_plane.txt
build/lower_c99 build/lower_half_plane.txt

# C99 accuracy on one reference set, per component in units of κu, and floating point flags
zcat data/ref_core.txt.gz > build/ref_core.txt
build/acc_c99 build/ref_core.txt core          # for lines, lines0, stokes, lines2: add "lines" at the end

build/bench                          # simple benchmark (C99)
build/bench_c99                      # C99 functions on the distributions of the 2026-12-12 reviews
build/bench_rand 1e6                 # N random values: timings of the C99 functions and MIT, differences
build/compare data/ref_mpmath.txt    # comparison with MIT; more (decompressed) sets as extra arguments

python3 python/test_fastwofz.py  # test of the Python binding
python3 python/demo_colormap.py --out faddeeva_colormap.png   # colour map of w(z)
python3 tools/mkref_sets.py fresh 7 20000 build/ref_fresh_7.txt   # new random set (needs mpmath)
```

Variables are set on the command line, for example `make CXX=icpx CC=icx`, `make VEC=` (compiler's default vector width), `make ARCH=` (without `-march=native`), `make OPT="-O3 -DFAD_...=..."` (configuration macros) or `make BUILD=dir` (folder for the binaries). Make does not notice when only the variables change: run `make clean` first, or use a different `BUILD`.

Nothing needs to change for another CPU: on ARM, `VEC` is empty automatically. Example of cross-compilation for ARM SVE2, with one program run under an emulator:

```
make CXX=aarch64-linux-gnu-g++ CC=aarch64-linux-gnu-gcc ARCH=-march=armv9-a+sve2 BUILD=build-sve2
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max,sve-default-vector-length=64 build-sve2/special_c99
```

## Compilation flags and fast-math

| flags for `c99/*.c` | status |
|---|---|
| `-O2` or `-O3`, `-march=<cpu> -ffp-contract=fast` | recommended; `-O2` and `-O3` give the same results and the same speed |
| the same with `-ffast-math`, `-Ofast`, `-funsafe-math-optimizations` | supported: same results, bit for bit with GCC; no faster |
| Intel icx | `-O2` or `-O3`, as above |
| rounding mode other than round-to-nearest | not supported: the results are wrong |
| x87 extended precision (`-mfpmath=387`, 32-bit x86 without SSE2) | not supported: warning from GCC at compile time |

`make test` passes with GCC 13.3, 14.4, 15.3 and 16.2, Clang 18.1 and 23.1 and icx 2026.3 on x86-64 (AVX-512, AVX2, SSE2 without FMA), with and without `-ffast-math`, and the main tests with GCC 13 for aarch64 (NEON, SVE2) under qemu. With `-DFAD_USE_FMA=0` on a machine with FMA also pass `-ffp-contract=off`.

The choice of the flags is left to the user. The kernels contain operations that a compiler under `-ffast-math` would simplify away (rounding by adding $1.5\cdot2^{52}$, exact products, two_sum, tests for NaN). They are protected in three independent ways:

1. `c99/fad_compiler.h`, the first header of every `.c` file, asks the compiler for IEEE arithmetic **in these files only**, whatever the flags of the project (`#pragma GCC optimize`, `#pragma float_control`, `#pragma clang fp`). The GCC manual advises against the `optimize` pragma in production code, and with GCC 13 it does not restore the comparisons with NaN, so it is not the only protection.
2. Value barriers (an XOR with a zero that the compiler cannot know) and tests on the bits, in `c99/fad_internal.h`, active in every build that declares fast-math. They are enough by themselves for the accuracy (checked with `-DFAD_NO_PRAGMAS`); without the pragmas only the bit-for-bit identity between the $\Re w$-only and the full functions is lost. They cost about 15% on arrays in the trapezoidal region, 10% where the arrays add $e^{-z^2}$ for $\Im z\lt0$ (4–5% on average over $[-10,10]^2$), and 6–10% on the one-value call in the trapezoidal region (GCC 13 and 16); `-DFAD_VALUE_BARRIER=0` removes them, and then the protection is the pragmas and the bit tests.
3. `fad_selftest()` checks the results in the final program (see below).

What remains with `-ffast-math`:

- **Subnormal numbers** (FTZ/DAZ): *linking* the executable with `-ffast-math` sets flush-to-zero and denormals-are-zero for the **whole program** on x86, even if `c99/*.c` were compiled without it. Subnormal inputs and results become 0. For $\Im z\ge0$ this affects only $\lvert z\rvert\gtrsim10^{291}$ and $\Re w$ where it is itself subnormal; for $\Im z\lt0$ also inputs with a subnormal $x$.
- **Inf and NaN in your own code**: the functions return the documented inf and NaN, but code compiled with `-ffinite-math-only` cannot test for them, and with Clang it must not pass a constant inf or NaN by value.

With LTO the flags of different files can mix: call `fad_selftest()` in the final program.

## Speed and vectorization

The array functions are written for automatic vectorization: with AVX-512 they are up to 6 times faster than the same code compiled as scalar. They need GCC or Clang and the instruction set of the machine (`-march=native` or, for example, `-march=x86-64-v3`). `c99/fad_compiler.h` asks GCC for `-O3` in these files, because at `-O2` GCC vectorizes only the simplest loops; at `-O0`, `-Og` and `-Os` the request is not made. With `-DFAD_NO_EXTENSIONS` or `-DFAD_NO_PRAGMAS` the speed depends on the flags, and in the trapezoidal region it can be lost with GCC also at `-O3`.

`make check_speed` measures the arrays against one call per value and fails if the arrays are not clearly faster; run it with every new compiler. A compiler that is not in the list of the tested ones can lose the vectorization without any message.

## Self-test in your program

```c
#include "fad_selftest.h"

if (fad_selftest() != 0) { /* the Faddeeva functions do not work in this build */ }
```

It evaluates all the functions on 47 reference points of all the regions (about 0.1 ms) and returns 0, or the OR of `FAD_SELFTEST_ACCURACY`, `_SPECIAL` (inf, NaN, signed zeros), `_REAL_PART`, `_ROUNDING` (rounding mode other than round-to-nearest) and `_X87`. It sees the program as it is: compiler, flags, link step, floating point environment. It needs `c99/fad_selftest.c` in the build.

## C99 method

Regions, with $z'=z$ for $\Im z\ge0$ and $z'=-z$ for $\Im z\lt0$:

| region | method |
|---|---|
| $\lvert z\rvert\lt1$ | Maclaurin series $\sum_n (iz)^n/\Gamma(n/2+1)$, 40 terms, Goertzel on $iz$, evaluated at $z$ itself (no reflection) |
| $1\le\lvert z\rvert\lt8$, $\lvert\Im z\rvert\lt1$ | modified trapezoidal rule with 14 nodes (Al Azah and Chandler-Wilde 2021, [arXiv:2010.05659](https://arxiv.org/abs/2010.05659)); reflection and pole term inside the kernel, sums term by term |
| $\lvert z\rvert\lt8$, $\lvert\Im z\rvert\ge1$ | Weideman (1994) $N=44$ at $z'$, then $w(z)=2e^{-z^2}-w(-z)$ for $\Im z\lt0$ |
| same, `_fast` variant | $\lvert\Im z'\rvert\ge0.1$: Weideman $N=44$; $\lvert\Im z'\rvert\lt0.1$: Weideman on the real axis for $D(x')=\Im w(x')$, then Taylor in $iy'$ with $e_{k+1}=-(a e_k+b e_{k-1})/(k+1)$, $a=2x'y'$, $b=2y'^2$, 15 terms, plus $e^{-z^2}$ (method of 2026-12-11); a single Weideman pass for the whole region |
| $\lvert z\rvert\ge8$ | Laplace asymptotic series $M=17$ (scaled against overflow; the one-value call sums 7 terms from $\lvert z\rvert^2=925$ and 3 from $7.9\cdot10^5$) plus the Stokes term $e^{-z^2}$ for $\Im z'\lt0.1$ where it is not negligible; $\Im z\lt0$: $2e^{-z^2}-w(-z)$ |

- The main change from 2026-12-11 is the trapezoidal rule near the axis in place of Weideman + Taylor in $iy$: that formula computed $\Re w$ as the difference $2/\sqrt\pi-2xD(x)$ and lost up to 160 κu on $\Re w$.
- **Trapezoidal rule, differences from the nodes:** $a^2$ is computed exactly (`two_prod`, i.e. FMA or Dekker) and the difference $a^2-t_k^2$ is formed before adding the remainder. Near a node the subtraction is exact, whereas previously the rounding of $a^2+b^2$ carried over up to 11.7 κu into $\Im w$; now the maximum is 7.6 κu (arrays) and 5.7 κu (one value).
- **$e^{-z^2}$ in the arrays:** for $\lvert z\rvert^2\le690$, that is nearly always, $e^{y^2-x^2}$ and its factor $2^k$ are normal numbers, and the same operations run without limits and masks. In the wings the term is left out where $2\lvert e^{-z^2}\rvert\lt2^{-55}$ times both components of $w$ (one value and fixed y: $2^{-60}$).
- **$e^{-z^2}$ for $\Im z\lt0$:** up to $\lvert z\rvert^2=2^{24}$ (65536 without FMA) exponent and phase are carried in double-double. Beyond, where $e^{-z^2}$ is near overflow or $2xy$ is subnormal, the exponent is $(y-\lvert x\rvert)(y+\lvert x\rvert)$ with the rounding errors of the factors and of the product, the phase $2xy$ is reduced modulo $2\pi$ in integer arithmetic with 256 bits of $2/\pi$ (Payne and Hanek 1983), and the modulus is applied in four steps, so that a component becomes infinite, with its sign, only if its own value is out of range.
- **Arrays with any z:** one vectorized pass writes a 64-bit code per point, from the sign bits of differences. A chunk of 512 points of one class, and one in the wings, is evaluated in place; otherwise the points are moved once, sorted by class (a counting sort), to aligned work arrays, evaluated and moved back.
- **Trapezoidal rule in the arrays:** the points are taken `FAD_LANES` at a time (8 with AVX-512, SVE and RISC-V vectors, 4 elsewhere); nodes and weights are read from tables that hold every value once per lane, so that no constant has to be broadcast; the last points of an array fill a vector, or half of one, completed with padding.
- **Series in the arrays:** blocked Goertzel recurrence on 64 points; on the last, incomplete block 8 steps per pass over the points, up to 2.5 times faster than one step per pass on short arrays.
- **fixed_y:** the init function computes the thresholds on $\lvert x\rvert$ (Maclaurin, trapezoidal, wings, Stokes). `eval_split` splits the array into intervals by binary search, after checking the order (vectorized reduction, 0.1–0.2 ns per value); `eval` (any order) uses the search for sorted blocks and a per-point selection for the others; in the wings, if they are the majority of the block, the series runs on the whole block and the other classes overwrite their points. For y < 0, y > 1e150, |x| ≥ 1e150, inf or NaN, the general `fad_any_z` path is used.
- **One-value call:** same methods. In the trapezoidal region the kernel is vectorized over the nodes inside the single call: 4 lanes, node tables padded to 16 with zeros (`FAD_T13_P2`, `FAD_T13_PC`), one division per lane every 4 nodes (product of the denominators), $e^{-z^2}$ and the phase factor computed together in 2 lanes. With GCC and AVX-512 these functions have the attribute `prefer-vector-width=256` (macro `FAD_ONE_VEC`), because at 512 bits GCC widened the loops to 16 lanes and the zmm division slowed the call down (96 ns against 48). Maclaurin uses 4 Goertzel chains on blocks of consecutive degrees, Weideman 4 chains in $Z^4$.
- **$\Re w$ only:** same code as the full functions. In the trapezoidal region the sums for $\Im w$ are not computed; elsewhere the cost is the same. To keep the result bit-for-bit identical even when the compiler inlines the two versions differently (for example with `FAD_NO_EXTENSIONS`, where they used to differ by up to 1.5e-14 relative at ill-conditioned points), the expressions of the trapezoidal kernel that enter $\Re w$ have their FMAs written explicitly: `-ffp-contract` has no choice left to make.
- Experiments measured and discarded:
  - a single reciprocal (Montgomery) for the trapezoidal nodes on SSE2 too: division is not the bottleneck on this CPU;
  - Laplace continued fraction for $5\le\lvert z\rvert\lt8$: it needs at least 20 terms at $\lvert z\rvert=7$ and more than 320 near the axis at $\lvert z\rvert=5$–6, each with a complex division;
  - trapezoidal rule only for $\lvert\Im z\rvert\lt0.5$ (see "Known limitations");
  - $M=15$ in the wings with radius 8: $\Re w$ reaches 14–15 κu near $\lvert z\rvert=8$ (sets near_axis, boundaries, ring8, stokes), above the threshold of 10;
  - $N=12$ trapezoidal nodes: passes the tests, but with no measurable gain (±3%) and with $\Im w$ going from 5.7 to 6.3 κu in the one-value call;
  - one-value Weideman with 8 chains (41 ns against 36.5, worse $\Re w$) and one-value wings with 4 chains (no gain);
  - selection with AVX-512 (compress/expand) or AVX2 (table permutations) intrinsics: slower than the portable index lists, for example from 9.2 to 9.8 ns and from 11.7 to 14.3 ns on mixed inputs with AVX-512, from 13.3 to 17.6 ns with AVX2. Still available with `-DFAD_SEL_INTRINSICS`, only for the arrays at fixed y, for anyone who wants to try it on another CPU.

## Measured results

Xeon (Sapphire Rapids) AVX-512 VM at 2.1 GHz, GCC 13, Makefile flags. **These measurements were not made on the target machine, nor on ARM.** The VM is noisy (±5% between runs even with the process pinned to a core): comparisons are made in the same session and take the minimum of 3 alternating runs.

**Accuracy** against the mpmath references (`make test`). There are two measures. Normwise: $\lvert\Delta w\rvert/\lvert w\rvert$ in units of $\kappa_N u$, with $\kappa_N=1+\lvert z\rvert\lvert w'(z)\rvert/\lvert w\rvert$. Componentwise: relative error of $\Re w$ and of $\Im w$ in units of $\kappa u$, where κ is the condition number of the component with respect to x and y. A few κu is the best a double precision algorithm can do. Each cell gives $\kappa_N u$ / Re κu / Im κu, as the maximum over the set. "Before" is the version delivered on 2026-12-12 (with the reviewer's `_re_` functions), measured with the same test.

| set | points | array now | one value now | array before | one value before | MIT: Re / Im κu |
|---|---|---|---|---|---|---|
| core | 10000 | 5.3 / 5.3 / 3.8 | 4.1 / 4.0 / 3.7 | 5.3 / 5.3 / 3.8 | 4.1 / 4.0 / 3.7 | 51 / 394 |
| near_axis | 12000 | 4.2 / 1.6 / 6.6 | 2.8 / 1.9 / 4.1 | 4.2 / 1.6 / 6.7 | 4.2 / 1.9 / 6.7 | 79 / 161 |
| wide_log | 10000 | 4.5 / 4.5 / 4.6 | 3.2 / 3.2 / 3.1 | 4.5 / 4.5 / 5.5 | 3.4 / 3.2 / 5.5 | 53 / 1095 |
| negative_y | 8000 | 4.1 / 2.7 / 5.6 | 2.8 / 2.8 / 4.6 | 4.1 / 2.9 / 5.6 | 4.1 / 2.9 / 5.6 | 59 / 108 |
| boundaries | 9000 | 3.7 / 3.9 / 5.9 | 3.2 / 5.3 / 4.8 | 4.0 / 4.3 / 6.1 | 4.0 / 5.3 / 6.1 | 263 / 117 |
| huge | 2000 | 2.0 / 1.9 / 2.0 | 2.0 / 1.9 / 2.0 | 2.0 / 1.9 / 2.0 | 2.0 / 1.9 / 2.0 | 21 / 31 |
| tiny | 1000 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 6 / 3 |
| mac | 20000 | 5.8 / 5.7 / 7.6 | 5.1 / 5.0 / 5.7 | 5.9 / 5.7 / 11.7 | 5.9 / 5.0 / 11.7 | 11 / 1824 |
| trapb | 11937 | 6.6 / 6.5 / 6.3 | 4.1 / 7.7 / 5.0 | 6.6 / 6.5 / 6.6 | 4.1 / 7.7 / 6.6 | 176 / 122 |
| fresh | 20000 | 4.1 / 4.1 / 5.2 | 3.7 / 4.6 / 4.1 | 4.5 / 4.1 / 6.6 | 4.5 / 4.6 / 6.6 | 71 / 1370 |
| zeros | 3000 | 0.6 / 0.5 / 0.8 | 0.5 / 0.5 / 0.6 | 0.6 / 0.5 / 0.8 | 0.5 / 0.5 / 0.6 | 2 / 2 |
| ring8 | 4000 | 2.0 / 2.4 / 2.0 | 2.6 / 2.4 / 2.6 | 2.0 / 2.4 / 2.0 | 2.6 / 2.4 / 2.6 | 65 / 130 |
| lines | 102619 | 6.4 / 6.4 / 5.0 | 4.3 / 5.3 / 3.8 | 6.4 / 6.4 / 7.5 | 4.3 / 5.3 / 7.5 | 222 / 1675 |
| lines0 (y = 0 .. 7) | 26970 | 3.6 / 3.6 / 7.1 | 2.9 / 2.9 / 5.4 | 4.3 / 4.3 / 7.1 | 4.3 / 4.3 / 5.4 | 68 / 1467 |
| stokes | 1203 | 2.0 / 1.5 / 2.0 | 2.0 / 1.9 / 2.0 | 2.0 / 1.5 / 2.0 | 2.0 / 1.9 / 2.0 | 79 / 160 |
| lines2 | 15323 | 6.4 / 6.4 / 6.3 | 4.3 / 7.2 / 4.4 | 6.4 / 6.4 / 10.1 | 4.8 / 7.2 / 10.1 | 67 / 1351 |

- mac, trapb, fresh, zeros and lines2 are the independent sets of the second review; ring8 (4000 points with $8\le\lvert z\rvert\lt8.01$, half of them near the axis) checks the border between the trapezoidal region and the wings; `make fresh SEED=...` generates a new one.
- On the lines, the `fad_fixed_y` functions (eval, eval_split, one) have the same errors as `fad_any_z_eval` and `fad_any_z_one`.
- Thresholds of `make test`: $\kappa_N u\le10$, Re ≤ 10 κu, Im ≤ 20 κu; in addition $\lvert\Delta w\rvert/\lvert w\rvert\le3\cdot10^{-15}$ where $\kappa_N\le10$. Near the zeros of $w$ (set zeros, raw relative error 1.2e-7) only the κ-scaled measure matters. On the lines the fixed relative threshold 5e-15 is gone: it failed on lines2, even for the earlier version, where $\Re w$ is ill-conditioned.
- `make test` also checks the floating point flags for finite inputs with a finite result: no function may raise `FE_INVALID` or `FE_DIVBYZERO`; `fad_any_z_one` must not raise `FE_OVERFLOW`, and neither must `fad_any_z_eval` if compiled with `-DFAD_CAP_HUGE=1`. The same holds on `data/lower_half_plane.txt.gz` (`lower_c99`). Previously the sets huge and lines2 raised `FE_OVERFLOW` in the one-value call too (squares of $\lvert z\rvert\gt10^{154}$ in the choice of the region); with the default `FAD_CAP_HUGE=0` the arrays still raise it, and the test prints it without counting it as an error.
- The MIT column comes from `make compare` (table 2). The old C99 code of 2026-12-11 had Re up to 158 κu (near_axis); the old `fad_fixed_y` gave a relative error on $\Re w$ of up to 3e-3 (y = 1e-12) and 0.64 on the set stokes.

**Fast variant** (`fad_any_z_eval_fast`; on the lines also `fad_fixed_y_eval_fast` and `eval_split_fast`, with the same maxima except for stokes, 1.9 / 1.9 / 1.9), AVX-512, same measure, next to the high-accuracy array:

| set | high-accuracy array | fast array |
|---|---|---|
| core | 5.3 / 5.3 / 3.8 | 6.9 / 90 / 12.5 |
| near_axis | 4.2 / 1.6 / 6.6 | 6.5 / **158** / 11.1 |
| wide_log | 4.5 / 4.5 / 4.6 | 6.3 / 116 / 12.3 |
| negative_y | 4.1 / 2.7 / 5.6 | 5.7 / 138 / 10.8 |
| boundaries | 3.7 / 3.9 / 5.9 | 7.6 / 93 / 14.3 |
| huge, tiny, zeros, ring8, stokes | as in the table above | same as high accuracy (no points in the region) |
| mac | 5.8 / 5.7 / 7.6 | 10.0 / 7.1 / 18.1 |
| trapb | 6.6 / 6.5 / 6.3 | 6.6 / 137 / 10.5 |
| fresh | 4.1 / 4.1 / 5.2 | 7.4 / 141 / 15.0 |
| lines | 6.4 / 6.4 / 5.0 | 6.4 / 108 / 9.6 |
| lines0 (y = 0 .. 7) | 3.6 / 3.6 / 7.1 | 7.1 / 69 / 8.5 |
| lines2 | 6.4 / 6.4 / 6.3 | 9.1 / 155 / 19.0 |

- Normwise, the fast variant stays close to high accuracy ($\kappa_N u\le11.1$ on all builds, $\lvert\Delta w\rvert/\lvert w\rvert\le2.4\cdot10^{-15}$ where $\kappa_N\le10$). It loses accuracy on $\Re w$ near the real axis, where $\Re w\approx e^{-x^2}$ is small compared with $\Im w$: up to 158–168 κu, i.e. a relative error on $\Re w$ of up to 1.2e-12 (lines2) and 5.8e-13 (trapb). This is the error of the 2026-12-11 method (Taylor: the difference $2/\sqrt\pi-2xD(x)$ gives $\Re w$), unchanged. $\Im w$ reaches 19.7 κu.
- In the disk $\lvert z\rvert\lt1$ the fast variant uses Maclaurin, like high accuracy: there the 2026-12-11 version gave 20.4 / 20.4 / 18.1 κu and was slower (measured in `any_z/piano_fast.md` of the project files).
- Thresholds of `make test` for the `_fast` functions: 1.5 times the maximum measured on 8 builds (AVX-512, AVX2, SSE2 without FMA, clang, `FAD_NO_EXTENSIONS`, `FAD_USE_FMA=0`, NEON, SVE2), rounded up: $\kappa_N u\le16.7$, $\lvert\Delta w\rvert/\lvert w\rvert\le3.7\cdot10^{-15}$ where $\kappa_N\le10$, Re ≤ 252 κu, Im ≤ 29.6 κu. Measured maxima: 11.1, 2.42e-15, 167.6 (SSE2 and `FAD_USE_FMA=0`, lines2), 19.7. `make test` also checks that `eval_split_fast` on unsorted x gives the same values as `eval_fast`, and checks the special values and the `FE_INVALID`/`FE_DIVBYZERO` flags of the fast functions.

`make test` passes (final sources) on: AVX-512 (Makefile default), AVX2 (`ARCH=-march=haswell VEC=`), SSE2 without FMA (`ARCH= VEC=`), clang 18, `FAD_NO_EXTENSIONS`, `FAD_USE_FMA=0` with `-ffp-contract=off`, `FAD_SEL_INTRINSICS` with AVX-512 and with AVX2, `FAD_SEL_IDX8=1` on SSE2, `FAD_CAP_HUGE=1` (also with clang), aarch64 NEON and SVE2 under qemu with 128-, 512- and 2048-bit vectors (rerun on 2026-12-13 with the fast variant on all these builds). The flag check passes everywhere, ARM included. The C99 sources compile as C++17 with `-pedantic-errors` (g++ and clang++). Python (`make python`), `make example`, `make demo`, `make compare` and `make bench_rand` run.

**Timings** in ns per value (`make bench_c99`, n = 4096, minimum of 3 alternating runs), version delivered on 2026-12-12 → version of the evening of 2026-12-12, i.e. the current high-accuracy code (default, `FAD_CAP_HUGE=0`; measured on 2026-12-12):

| input | AVX-512 array | AVX-512 one value | AVX2 array | AVX2 one value | SSE2 without FMA array | SSE2 one value |
|---|---|---|---|---|---|---|
| core x∈[-10,10], y∈[0,10] | 8.3 → 7.9 | 31 → 29 | 12.5 → 11.8 | 29 → 29 | 24.1 → 22.4 | 43 → 39 |
| near x∈[-30,30], y 1e-14..0.1 | 9.6 → 9.2 | 37 → 34 | 12.6 → 12.4 | 36 → 34 | 25.3 → 26.3 | 48 → 44 |
| mixed x∈[-60,60], y 1e-6..1e3 | 8.0 → 8.2 | 30 → 30 | 10.9 → 10.3 | 30 → 29 | 19.9 → 20.4 | 41 → 37 |
| wide \|x\|, y 1e-6..1e6 | 8.2 → 7.9 | 25 → 26 | 11.7 → 10.8 | 26 → 24 | 19.8 → 19.7 | 34 → 33 |
| neg x∈[-10,10], y∈[-5,5] | 11.5 → 11.3 | 41 → 39 | 17.9 → 17.1 | 41 → 37 | 35.4 → 36.0 | 57 → 56 |
| disk \|z\| < 1 | 6.2 → 6.4 | 17.5 → 18.7 | 10.0 → 9.2 | 17.9 → 18.0 | 19.6 → 19.6 | 26 → 26 |
| **trap** 1 ≤ \|z\| < 8, \|y\| < 1 | 14.0 → 14.5 | **67 → 51–54** | 21.7 → 20.6 | **65 → 55** | 50.7 → 51.5 | **84 → 71** |
| box5 x∈[-10,10], y∈[0,5] | 9.3 → 9.0 | 33 → 32 | 14.6 → 13.8 | 34 → 33 | 29.9 → 27.8 | 50 → 43 |

| fixed_y (same distributions) | AVX-512 | AVX2 | SSE2 without FMA |
|---|---|---|---|
| eval_split, sorted x, y = 1e-3 / 1 / 100 | 3.26 / 2.13 / 1.94 → 3.28 / 2.13 / 1.95 | 5.8 / 4.5 / 4.0 → 5.9 / 4.4 / 4.0 | 12.8 / 10.5 / 8.6 → 13.1 / 10.1 / 8.3 |
| eval, unsorted x, y = 1e-3 / 1 | 5.5 / 4.0 → 5.4 / 3.8 | 8.6 / 7.1 → 8.5 / 6.8 | 16.3 / 13.6 → 16.7 / 13.7 |
| one, y = 1e-3 | 32 → 31 | 32 → 30 | 45 → 40 |

- Differences below 5% are within the noise of the VM. The clear gain is the one-value call in the trapezoidal region (−15…−24%); the arrays stay where they were, a few percent faster on AVX2.
- **Re w only**, trapezoidal region, AVX-512: `fad_any_z_re_one` 62 → 41–44 ns, `fad_any_z_re_eval` 12.8 → 13.2–13.8 ns (the earlier version is the reviewer's). Outside that region `_re_` costs the same as the full function.
- The "before" column of `eval_split` is compiled without `NDEBUG`, i.e. with the order check of the `assert`: the check that is now always active costs the same as that one, and about 4–8% (0.1–0.2 ns) more than the old build with `NDEBUG`, which however gave wrong results on unsorted x.
- `-DFAD_CAP_HUGE=1` (clean flags also on arrays for $\lvert z\rvert\gtrsim10^{154}$) costs the arrays 3–7% with AVX-512 and 4–9% with AVX2, for example core 7.9 → 8.2 and 11.8 → 12.4 ns.
- MIT in the same session (`make compare`, table 3, n = 20000): 85–147 ns per value, against 5–12 ns for the C99 arrays and 26–44 ns for the one-value call.

**Timings of the fast variant (2026-12-13)**, ns per value, `make bench_c99` (minimum of 3 alternating runs), high-accuracy array → fast. The VM was noisier than usual in this session (up to ±30% between rows that run the same code, for example "disk", where the two variants are identical): differences below 15–20% should not be read as meaningful.

| input | AVX-512 | AVX2 | SSE2 without FMA |
|---|---|---|---|
| **trap** 1 ≤ \|z\| < 8, \|y\| < 1 | **10.4 → 6.4** | **20.3 → 11.3** | **47.3 → 30.2** |
| core x∈[-10,10], y∈[0,10] | 6.0 → 7.0 | 8.7 → 8.2 | 16.9 → 15.3 |
| near x∈[-30,30], y 1e-14..0.1 | 8.8 → 8.6 | 9.4 → 9.4 | 19.0 → 18.5 |
| neg x∈[-10,10], y∈[-5,5] | 10.7 → 9.7 | 12.5 → 11.7 | 25.9 → 29.0 |
| box5 x∈[-10,10], y∈[0,5] | 8.7 → 7.4 | 10.3 → 12.0 | 20.6 → 16.8 |
| fixed_y `eval_split` → `eval_split_fast`, x∈[-60,60] sorted, y = 0.3 / 1e-3 / 1e-8 | 3.1 / 3.2 / 2.5 → 2.1 / 2.8 / 2.2 | 4.3 / 4.3 / 4.4 → 3.3 / 4.1 / 4.3 | 9.3 / 9.4 / 12.0 → 7.3 / 9.6 / 9.7 |

- In the trapezoidal region alone, with a more targeted benchmark (minimum of 6 alternating runs, same session), the fast variant performs like the 2026-12-11 array: AVX-512 6.4 against 6.9 ns with y of mixed sign and 4.4 against 4.3 with y ≥ 0; AVX2 11.5 against 11.7; SSE2 25.5 against 25.7. In the same measurement the high-accuracy variant takes 10.2 / 16.1 / 39 ns, the same (within the noise) as the one delivered on the evening of 2026-12-12.
- Outside the trapezoidal region the two variants run the same code; the differences in the table are noise.
- In fixed_y the gain only shows on the points with $1\le\lvert x\rvert\lt8$: on the lines over $[-60,60]$ they are about 12%, so the total difference is small.
- The first version of the fast variant had Weideman and Weideman-on-the-axis + Taylor as two separate classes, each with its own selection: with y of mixed sign it cost 10.1 ns against 6.8 for the 2026-12-11 version. Now, as in the 2026-12-11 version, a single Weideman pass covers the whole region (on the real axis for the points with $\lvert\Im z\rvert\lt0.1$) and the Taylor step works only on the points near the axis, taking $D(x')$ from that pass.

**Timings after the final review (2026-12-25)**, ns per value, before → after its last step, which leaves the values unchanged (see "Position in the array" for GCC 15 and 16). Mean over 2500 tiles of side 0.1 in $[-10,10]^2$, 100×100 points each, on another virtual machine (Ice Lake, AVX-512); the clock varies by 10–15%.

| build | array | fast array | one value |
|---|---|---|---|
| GCC 16.2, `-O3 -ffast-math` | 8.3 → 6.5 | 7.5 → 5.9 | 51 → 41 |
| GCC 16.2, `-O3` | 7.5 → 6.0 | 6.9 → 5.5 | 43 → 39 |
| GCC 13.3, `-O3` | 7.7 → 6.2 | 7.2 → 5.7 | 46 → 43 |
| Clang 18.1, `-O3` | 8.1 → 6.8 | 7.7 → 6.3 | 49 → 43 |
| GCC 13.3, `-O3`, AVX2 | 11.8 → 8.9 | 11.2 → 8.4 | 48 → 45 |

- Long arrays: 18 regions, 16 builds (GCC 13–16, Clang 18 and 23, icx; AVX-512, AVX2, SSE2): time after / before from 0.14 (icx `-O2`, trapezoidal region, scalar before) to 0.98.
- Arrays of 1 to 512 points: median 0.52–0.86 of the time before. Slower only in a few cases of short arrays: in the trapezoidal region n = 1 and 2 (Clang without `-march`, 9–15%), n = 2 (GCC 13 without `-march`, 4–7%), n = 4 (GCC 14, 4–8%), n = 8 and 16 (Clang 23, 3–9%); in the disk n = 12 to 48 (Clang without `-march`, 5–7%).

**Where high accuracy is slower.** In the region $1\le\lvert z\rvert\lt8$, $\lvert\Im z\rvert\lt1$ the trapezoidal rule on arrays costs 10–14 ns per point with AVX-512, against about 6.5 ns for Weideman + Taylor (2026-12-11 version and fast variant), which however loses accuracy on $\Re w$ near the axis. If you do not need an accurate $\Re w$ near the axis, you can use the `_fast` functions. With `-DFAD_TRAP_YMAX=0.5` high accuracy gets a little faster on those cases, but Re rises to 10.6 κu (arrays) and 16.6 κu (one value) on the lines, above the threshold of `make test`.

### `bench_rand N [points_per_line] [seed]`

Run it with `build/bench_rand N P seed`. It uses the downloaded MIT sources, like `compare`.

- **A. Lines of constant y:** N points on N/P lines (P=1000 by default) with $y$ log-uniform in $[10^{-4},10]$ and $x$ uniform in $[-30,30]$, sorted. MIT, fixed_y (`eval_split`, `eval`, `one`) and any_z (arrays and one call per value) run on the same points; apart from MIT, all are C99.
- **B1. Plane:** N points uniform in $\lvert x\rvert\lt30$, $\lvert y\rvert\lt10$, in both half planes and unsorted.
- **B2. Log-polar:** N points with $\lvert z\rvert$ in $[10^{-4},10^3]$, all angles, chosen so that $w$ stays finite.

B1 and B2 use only any_z and MIT.

For each implementation it prints ns per value, the speedup over MIT and the relative difference from `fad_any_z_eval` (C99) on $w$, $\Re w$ and $\Im w$ (mean, p50, p99, p99.99, maximum, worst point). The reference is C99 and not MIT, because `make compare` shows that C99 is more accurate: the MIT row therefore shows mostly MIT's own error (up to ~1e-11 in the log-polar set). This is not a measured error: mpmath is too slow for N ~ 1e6, and the true error is measured by `make test` and `make compare`. The memory needed is about $96\cdot N$ bytes.

## Python (`python/fastwofz`)

`ctypes` + numpy binding of the C99 kernels. `pip install .` in `src/` compiles the library and installs the package (options in the [README_py.md](README_py.md)). To use it from the source tree without installing, `make` builds `build/libfaddeeva_c99.so`, `python3 python/test_fastwofz.py` runs the test. The module looks for the library in its own folder, then in `../../build/`; another path can be given with the environment variable `FADDEEVA_C99_LIB`. On macOS the module looks for a `.dylib`, so there `FADDEEVA_C99_LIB` must point to the `.so` file. numpy is required, and matplotlib for the demo; scipy is optional (only for the comparison with `scipy.special.wofz`, which is the MIT code).

```python
import sys; sys.path.insert(0, "python")
import numpy as np, fastwofz as fw

fw.w(1 + 0.5j)                 # any z, scalar -> complex (fad_any_z_one)
fw.w(Z)                        # complex array of any shape (fad_any_z_eval)
wr, wi = fw.w_reim(x, y)       # same computation on real arrays with broadcasting, no complex copies
fw.w_re(x, y)                  # Re w only (Voigt), scalar or array (fad_any_z_re_one / _re_eval)
fw.w_fixed_y(x, 0.1)           # constant y (any real), x in any order (eval_split)
f = fw.FixedY(0.1); f(x)       # reusable evaluator; f(x, split=False) = eval; f.re(x) = Re w only
fw.w_reim(x, y, fast=True)     # fast variant (also w(Z, fast=True), w_fixed_y(..., fast=True),
                               # f(x, fast=True)); default fast=False, i.e. high accuracy
```

With `fast=True` a scalar also goes through the fast array function (`fad_any_z_eval_fast` with n = 1), because the one-value call exists only in high accuracy.

`FixedY` calls `eval_split` by default: with sorted x it splits into intervals, otherwise the C code detects it and computes as `eval` (previously, with `split=True` on unsorted x, the binding raised an error). The `fad_fixed_y` struct is replicated in `ctypes` (fields `y .. eq` and `mode`): if it changes in C, it must be updated there too.

Timings measured here (Xeon AVX-512 VM, 1200×1200 grid over [-6,6]²): `w_reim` about 10 ns/point, the same as the C kernel; `w(Z)` about 20 ns/point because of the copies between complex arrays and real parts. `python/test_fastwofz.py` checks the accuracy against `data/ref_mpmath.txt` (|w| ≤ 3e-15), the fixed-y lines (y ≤ 0 included, sorted and unsorted) and, per component, `data/ref_lines0.txt.gz` (y = 0, subnormal y, y close to 1); it checks that `w_re` and `FixedY.re` match the real part of the full functions bit for bit; if SciPy is available it also compares with `wofz` on 2e5 random points (difference 8e-14, MIT's error).

**Demo** (`python3 python/demo_colormap.py --extent 6 --n 1200 --out file.png`): (a) domain colouring, with hue = arg w and bands at every factor of 2 in |w|; (b) log10|w| with contour lines; (c) Re w and (d) Im w on a diverging symlog scale; (e) Voigt profiles Re w(x+iy) from the fixed-y evaluator. It prints the timings on the grid and, if SciPy is available, the maximum difference from `wofz`. The figure at the top of this file is its output with the default parameters.

## Portability (x86, ARM, pure C++17)

- **Intrinsics only on x86 and only on request.** Intrinsics are used only with `-DFAD_SEL_INTRINSICS` (opt-in, x86 with AVX-512 or AVX2), always with portable C as the alternative. Every other target, i.e. ARM NEON/SVE/SVE2, POWER, RISC-V or x86 without those extensions, uses portable code.
- **Vectorization without masked instructions.** GCC does not if-convert `c ? a : b` on doubles when the target has no masks (SSE, AVX2, NEON), and in that case the whole loop stays scalar. For this reason the selections are bitwise (64-bit masks) and the classification uses only subtractions, shifts and `& | ~`. Checked with `-fopt-info-vec` on x86-64, x86-64-v3, AVX-512, armv8-a (NEON) and armv9-a+sve2: all the compute loops are vectorized.
- **FMA.** The macro `FAD_FMA(a,b,c)` becomes `fma` only if the target has hardware FMA. Detection uses `FP_FAST_FMA`, `__FP_FAST_FMA`, `__FMA__`, `__ARM_FEATURE_FMA`, aarch64 or MSVC with `/arch:AVX2`. Otherwise it becomes `a*b+c`, because `fma` would be a slow library call. The choice can be forced with `-DFAD_USE_FMA=0|1`.
- **Without FMA:** the exact products in $e^{-z^2}$ (exponent $y^2-x^2$ and phase $2xy$), in the phase of the trapezoidal rule ($a/h=k+r$) and in $a^2$ use Dekker splitting. The accuracy is the same as with FMA (the thresholds of `make test` are the same).
- **ISO only.** `-DFAD_NO_EXTENSIONS` removes every compiler extension from the C99 sources: `__restrict`, `always_inline`, target attributes, unroll pragmas and intrinsics. The code becomes pure C99. In C, `restrict` goes through the macro `FAD_RESTRICT`, which in C++ becomes `__restrict` (GCC, Clang, MSVC) or nothing with `FAD_NO_EXTENSIONS`. The C++ headers write `__restrict__`; for MSVC `faddeeva_fixed_y.h` redefines it as `__restrict`. MSVC has not been tried.
- **ARM not timed.** On ARM, correctness was checked under an emulator (qemu), but performance was not measured on real hardware. The target-dependent choices (`FAD_SEL_IDX8`, `FAD_TRAP_DIVGROUP`, `FAD_LANES`) on ARM follow those measured with AVX-512, without confirmation. An SVE-specific compaction (`svcompact`) was not written for the same reason.

## Known limitations

- Near the zeros of $w$ (or of one of its components) the relative error is not bounded. This holds for any method.
- **Accuracy for $\Im z\lt0$:** away from the zeros of $w$, $\lvert\Delta w\rvert/\lvert w\rvert\le8\cdot10^{-16}$ on the 12932 points of `data/lower_half_plane.txt.gz` ($\lvert x\rvert\approx\lvert y\rvert$ up to `DBL_MAX`, border of overflow, subnormal $x$), for the input taken as an exact pair of doubles. An input that carries its own rounding error is another matter: for large $\lvert z\rvert$ the condition number of $e^{-z^2}$ is about $2\lvert z\rvert^2$. The relative accuracy of a *single component* near its zeros is not guaranteed.
- **Rounding:** round-to-nearest is assumed.
- **$\Im z\lt0$ with large $e^{-z^2}$:** $w=2e^{-z^2}-w(-z)$ is ill-conditioned where the two terms cancel; the error stays within a few κu (set negative_y), but the one-value call and the array can differ by up to ~1e-14 relative at points such as $z\approx-1.99-1.35i$. A double-double variant is out of scope for now.
- **Trapezoidal rule and speed:** see "Where high accuracy is slower". `FAD_TRAP_YMAX` moves the border with Weideman: 1.0 (default) meets the accuracy thresholds, 0.5 is faster and less accurate on Re w.
- **Fast variant:** $\Re w$ up to ~170 κu (relative error up to ~1e-12) near the real axis in the region $1\le\lvert z\rvert\lt8$; do not use it where $\Re w$ (Voigt) is needed at full accuracy. It exists only for arrays; `make compare` and `make bench_rand` measure only the high-accuracy functions.
- **Floating point flags:** for finite inputs with a finite result the functions raise neither `FE_INVALID` nor `FE_DIVBYZERO`, and the one-value call does not raise `FE_OVERFLOW` (checked on all the sets, those for $\Im z\lt0$ with $\lvert x\rvert\approx\lvert y\rvert$ up to `DBL_MAX` included, with GCC, Clang, icx and on ARM under qemu). The arrays can raise `FE_OVERFLOW` for $\lvert z\rvert\gtrsim10^{154}$, unless compiled with `-DFAD_CAP_HUGE=1`; code that runs with floating point exceptions enabled as traps (`feenableexcept`) must use that option. Clang assumes by default that the flags do not matter and could speculate computations: with Clang 18 and 23 the check passes (also with `FAD_CAP_HUGE=1` and with `-ffast-math`), but this is not guaranteed on other versions. `FE_UNDERFLOW` and `FE_INEXACT` are not checked.
- **Position in the array:** with GCC 13 and 14 and with Clang on x86-64 the value of a point does not depend on its position, on n or on the other points (200,000 points in five arrangements, bit for bit). GCC 15 and 16, and GCC 13 on NEON, choose differently in vector and in scalar code which product of a sum is fused (`-ffp-contract=fast`), so that the last bits can change: not by reordering the points (in the fast variant 30 of 200,000, by 1e-16), but for the last points of an array, which can be computed in scalar code (5 of 200,000 in pieces of 1 to 90 points, 202 in the fast variant), and for points passed one at a time to the array functions (9% and 27%, up to 3e-15 of $\lvert w\rvert$). With `-ffp-contract=off -DFAD_USE_FMA=0` there is no dependence. `make test` accepts differences up to 1e-15 and prints the count.
- In C, `fad_any_z.h` includes `<complex.h>` for `fad_any_z_w`: the macro `I` stays defined in the code that includes it.
- ARM: correctness only, under qemu; no timings on real hardware.

## Files

```
c99/   fad_any_z.[ch]  fad_fixed_y.[ch]  fad_config.h  fad_internal.h   (C99, also C++17; high-accuracy
                                                                         and _fast variants)
       fad_compiler.h                                                    (compiler settings, first include)
       fad_selftest.[ch]                                                 (check callable by the program)
       fad_coeffs.h  fad_trap_coeffs.h  fad_lanes.h  fad_two_over_pi.h  fad_selftest_ref.h
                                                                         (generated tables)
cpp/   faddeeva_fixed_y.h  faddeeva_any_z.h                              (C++17, interface to the C99 functions)
tests/ test.cpp  acc_c99.c  special_c99.c  compare.cpp  bench.cpp  bench_c99.c  bench_rand.cpp  common.hpp
       lower_c99.c  selftest_c99.c  speed_c99.c  example_c99.c  example_cpp.cpp
data/  ref_mpmath.txt                       (x y Re Im, mpmath 40 digits, 12111 points)
       ref_<set>.txt.gz                     (componentwise references: core near_axis wide_log negative_y
                                             boundaries huge tiny lines lines0 stokes; mac trapb fresh
                                             zeros lines2 from the second review; ring8)
       lower_half_plane.txt.gz              (Im z < 0, large |z| and overflow: x y Re Im and the
                                             amplification near the zeros of w)
tools/ mkref.py  mkref_sets.py              (regenerate the references, need mpmath; mkref_sets.py
                                             fresh SEED N file, ring8)
       mktrap.py                            (regenerates c99/fad_trap_coeffs.h: nodes, weights, padded tables
                                             for the one-value call, Maclaurin)
       mklanes.py                           (regenerates c99/fad_lanes.h)
       mkref_lower.py                       (regenerates data/lower_half_plane.txt.gz)
       mkselftest.py  mk2opi.py             (regenerate c99/fad_selftest_ref.h, c99/fad_two_over_pi.h)
python/fastwofz/__init__.py                 (ctypes + numpy binding)
python/ test_fastwofz.py  demo_colormap.py
docs/  faddeeva_colormap.png                (output of demo_colormap.py, shown in this file)
```

References: J. A. C. Weideman, SIAM J. Numer. Anal. 31 (1994) 1497–1518 (not read: the scheme is reconstructed from the formulas); M. Al Azah, S. N. Chandler-Wilde, SIAM J. Numer. Anal. 59 (2021), arXiv:2010.05659 (text read, without the figures). The reference sets, the metrics in κu and the $\Re w$-only function come from the two critical reviews of 2026-12-12.

License of the MIT Faddeeva sources: MIT. The Makefile downloads them.
