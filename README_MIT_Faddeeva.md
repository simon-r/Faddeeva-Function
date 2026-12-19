# MIT-compatible C++ signatures

To replace an include of the MIT `Faddeeva.hh` with this package without changing existing C++ call sites, copy the following block into a header (for example `Faddeeva.hh`) that is first in the include path for the project:

```cpp
#ifndef FADDEEVA_HH
#define FADDEEVA_HH

#include <cmath>
#include <complex>

#include "fad_any_z.h"

namespace Faddeeva {

inline std::complex<double>
w(std::complex<double> z, double relerr = 0.0) {
    (void)relerr;
    double wr, wi;
    fad_any_z_one(z.real(), z.imag(), &wr, &wi);
    return std::complex<double>(wr, wi);
}

inline double
w_im(double x) {
    double wr, wi;
    fad_any_z_one(x, 0.0, &wr, &wi);
    return wi;
}

inline std::complex<double>
erfcx(std::complex<double> z, double relerr = 0.0) {
    (void)relerr;
    return w(std::complex<double>(-z.imag(), z.real()));
}

inline double
erfcx(double x) {
    double wr, wi;
    fad_any_z_one(0.0, x, &wr, &wi);
    return wr;
}

inline std::complex<double>
erfc(std::complex<double> z, double relerr = 0.0) {
    (void)relerr;
    const std::complex<double> iz(-z.imag(), z.real());
    return std::exp(-(z * z)) * w(iz);
}

inline std::complex<double>
erf(std::complex<double> z, double relerr = 0.0) {
    return 1.0 - erfc(z, relerr);
}

inline double
erfc(double x) {
    return std::exp(-x * x) * erfcx(x);
}

inline double
erf(double x) {
    return 1.0 - erfc(x);
}

inline std::complex<double>
erfi(std::complex<double> z, double relerr = 0.0) {
    const std::complex<double> iz(-z.imag(), z.real());
    return -std::complex<double>(0.0, 1.0) * erf(iz, relerr);
}

inline double
erfi(double x) {
    return std::exp(x * x) * w_im(x);
}

inline std::complex<double>
Dawson(std::complex<double> z, double relerr = 0.0) {
    (void)relerr;
    const double pi_over_2 = 8.8622692545275801369e-1; // sqrt(pi)/2
    return std::complex<double>(0.0, pi_over_2)
         * (w(-z) - std::exp(-(z * z)));
}

inline double
Dawson(double x) {
    const double pi_over_2 = 8.8622692545275801369e-1; // sqrt(pi)/2
    return pi_over_2 * w_im(x);
}

} // namespace Faddeeva

#endif // FADDEEVA_HH
```

The public names and overload signatures match the MIT header. `relerr` is accepted for source compatibility and ignored by this package. The wrapper is header-only and calls `fad_any_z_one` through `fad_any_z.h`; it does not add or replace the C99 implementation.

From `src/`, build the C99 objects and add their include and object paths to the existing project:

```sh
cd src
make build/fad_any_z.o build/fad_fixed_y.o
g++ -std=c++17 -Ic99 -Icpp your_program.cpp \
    build/fad_any_z.o build/fad_fixed_y.o -lm
```

For the shared-library build, link `build/libfaddeeva_c99.so` instead and use `-Wl,-rpath,build` if the executable is run from `src/`. The MIT package, including `Faddeeva.cc`, is not needed.

In [README.md](README.md), `make bench_c99`, `make bench_rand`, `make fresh`, `make example`, `make demo` and `make python` refer to the targets of the previous Makefile, which was used for the measurements. Now those programs are run by hand, as shown above.

- **MIT sources:** `Faddeeva.cc` and `Faddeeva.hh` (version of 12 May 2015, MIT license) are downloaded from `http://ab-initio.mit.edu` into `build/mit/`, so every build after `make clean` fetches them again. The Makefile checks their SHA-256 before compiling them and stops if it differs. Only `compare` and `bench_rand` need them: without a network connection, `make -k` builds everything else.
- **C99:** compiled with `-std=c99 -pedantic`. In ISO mode GCC does not contract `a*b+c` into FMA; the kernels call `fma()` explicitly (macro `FAD_FMA`), but the one-value calls benefit from contraction, so the Makefile uses `-ffp-contract=fast`.
- **C99 configuration macros** (`-D...` when compiling the `.c` files):
  - `FAD_N=24|32|44` (Weideman, default 44), `FAD_M=11|13|17|23` (asymptotic series, default 17; with 13 and 23 the radius of the wings changes too), `FAD_BLOCK` (lanes per block, default 64);
  - `FAD_TRAP_DIVGROUP=1|4` (trapezoidal rule nodes per division: default 4, or 1 on x86 without AVX-512), `FAD_TRAP_YMAX` (default 1.0, see "Known limitations");
  - `FAD_CAP_HUGE=0|1` (default 0), array functions only: with 1, inputs with $\lvert z\rvert\gtrsim10^{154}$ do not raise a spurious `FE_OVERFLOW` flag, at a cost of 3–9% (timing notes); with 0 the flag may appear for those inputs. The results are identical. The one-value functions never raise that flag, because the check has no measurable cost there;
  - `FAD_SEL_IDX8=0|1`: selection index lists written 8 at a time (default where a byte→32-bit widening instruction exists: SSE4.1, AVX, NEON, SVE) or one at a time (default on x86 without SSE4.1);
  - `FAD_SEL_INTRINSICS`: selection with AVX-512 (compress/expand) or AVX2 (permutations) intrinsics, x86 only, opt-in: here it was slower than the portable code (see "C99 method");
  - `FAD_USE_FMA=0|1`, `FAD_NO_EXTENSIONS`. On a CPU with FMA, `FAD_USE_FMA=0` must be used with `-ffp-contract=off`: otherwise the compiler contracts the Dekker products and the "exact" products are no longer exact (the old C++ header, without FMA and with contraction enabled, reached 2e-13);
  - `FAD_NO_FLAG_CHECK`: accepted for compatibility, but it has no effect; the sources no longer refuse reassociating or value-unsafe flags (see "Compilation flags and fast-math").
- **Recommended flags:** `-O3 -march=<cpu> -ffp-contract=fast`; on x86 with AVX-512 also `-mprefer-vector-width=512` (the Makefile default).
