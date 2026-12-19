# Faddeeva Function

Fast and accurate Faddeeva function $w(z)=e^{-z^2}\mathrm{erfc}(-iz)$ and Voigt profiles: vectorizable C99 kernels, a C++17 interface and the Python package `fastwofz`.

## Python installation

Requires Python 3.9 or later and a C compiler (GCC or Clang) on Linux or macOS; numpy is installed automatically. From the root folder of the repository:

```
pip install ./src        # or: pip install "./src[demo]" for matplotlib and scipy
```

or directly from GitHub:

```
pip install "git+https://github.com/simon-r/Faddeeva-Function.git#subdirectory=src"
```

```python
import numpy as np, fastwofz as fw

fw.w(1 + 0.5j)                                # scalar
fw.w(np.linspace(-5, 5, 1001) + 0.1j)         # array of any shape
fw.w_re(np.linspace(-5, 5, 1001), 0.1)        # Re w only (Voigt)
fw.wofz(1 + 0.5j)                             # scipy.special.wofz-compatible interface
fw.wofz(np.linspace(-5, 5, 1001), out=None)   # optional ndarray or (ndarray,) output
```

The kernels are compiled with `-march=native`, so the installed library is optimized for the machine that builds it and may not run on an older CPU. To build a wheel for other machines, choose the target with `FASTWOFZ_ARCH` (a value of `-march`, or `none` for the compiler's default):

```
FASTWOFZ_ARCH=x86-64-v3 pip wheel --no-deps -w dist ./src
```

## Documentation

The C and C++ interfaces, the methods, the measured accuracy and the timings are described in [the main README](https://github.com/simon-r/Faddeeva-Function/blob/main/README.md).

License: LGPL 2.1.
