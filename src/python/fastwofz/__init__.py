# Copyright (C) 2026 Simone Riva
#
# This file is part of Faddeeva-Function.
#
# This library is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License version 2.1, as published
# by the Free Software Foundation.
#
# This library is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this library; if not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: LGPL-2.1-only

"""Python bindings (ctypes + numpy) of the pure-C99 Faddeeva kernels.

    import numpy as np, fastwofz as fw

    fw.w(1.0 + 0.5j)                      # any z, scalar -> complex
    fw.wofz(1.0 + 0.5j)                   # scipy.special.wofz-compatible interface
    fw.w(np.array([...], complex))        # any z, any shape, both half planes
    wr, wi = fw.w_reim(x, y)              # same on separate real arrays (no complex copies)
    fw.w_fixed_y(x, y=0.1)                # constant Im z = y (any real y), x real array
    f = fw.FixedY(0.1); f(x)              # same, evaluator reused
    fw.w_reim(x, y, fast=True)            # fast variant (also w, w_fixed_y, FixedY.__call__):
                                          # 11/12 method in 1 <= |z| < 8, |y| < 1, Re w less
                                          # accurate near the real axis (see README)

The shared library libfaddeeva_c99 is compiled by ``pip install`` into this folder;
in a source tree, build/ (filled by ``make``) is searched too. Another location can
be given with the environment variable FADDEEVA_C99_LIB.
"""
import ctypes
import os
import sys

import numpy as np

__all__ = ["w", "wofz", "w_reim", "w_re", "w_fixed_y", "FixedY", "library_path"]


def _find_library():
    env = os.environ.get("FADDEEVA_C99_LIB")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    for d in (here, os.path.join(here, "..", "..", "build")):
        p = os.path.normpath(os.path.join(d, "libfaddeeva_c99" + ext))
        if os.path.exists(p):
            return p
    raise OSError("libfaddeeva_c99 not found: run 'pip install .' or 'make' in the "
                  "src folder of the repository, or set FADDEEVA_C99_LIB")


library_path = _find_library()
_lib = ctypes.CDLL(library_path)

_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_sz = ctypes.c_size_t


class _FixedYStruct(ctypes.Structure):
    # layout of struct fad_fixed_y in c99/fad_fixed_y.h
    _fields_ = [(n, ctypes.c_double) for n in ("y", "y2", "d_re", "n_re", "d_re2", "n_re2", "c0",
                                               "xm", "xw", "xE", "eq")] + [("mode", ctypes.c_int)]


for _f in ("fad_any_z_eval", "fad_any_z_eval_fast"):
    getattr(_lib, _f).argtypes = [_dp, _dp, _sz, _dp, _dp]
    getattr(_lib, _f).restype = None
_lib.fad_any_z_one.argtypes = [ctypes.c_double, ctypes.c_double,
                               ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
_lib.fad_any_z_one.restype = None
_lib.fad_fixed_y_init.argtypes = [ctypes.c_double, ctypes.POINTER(_FixedYStruct)]  # inputs first
_lib.fad_fixed_y_init.restype = None
for _f in ("fad_fixed_y_eval", "fad_fixed_y_eval_split", "fad_fixed_y_eval_fast", "fad_fixed_y_eval_split_fast"):
    getattr(_lib, _f).argtypes = [ctypes.POINTER(_FixedYStruct), _dp, _sz, _dp, _dp]
    getattr(_lib, _f).restype = None
_lib.fad_any_z_re_eval.argtypes = [_dp, _dp, _sz, _dp]
_lib.fad_any_z_re_eval.restype = None
_lib.fad_any_z_re_one.argtypes = [ctypes.c_double, ctypes.c_double]
_lib.fad_any_z_re_one.restype = ctypes.c_double
_lib.fad_fixed_y_re_eval.argtypes = [ctypes.POINTER(_FixedYStruct), _dp, _sz, _dp]
_lib.fad_fixed_y_re_eval.restype = None
_lib.fad_fixed_y_threshold.argtypes = []
_lib.fad_fixed_y_threshold.restype = ctypes.c_double


def _to_complex(wr, wi, shape):
    out = np.empty(wr.shape, dtype=np.complex128)
    out.real = wr
    out.imag = wi
    return out.reshape(shape)


def _c_double_array(a):
    return np.ascontiguousarray(a, dtype=np.float64).ravel()


def w_reim(x, y, fast=False):
    """w(x + i y) on real arrays x, y (broadcast together): returns (Re w, Im w).
    The fastest entry point: no complex temporaries. fast=True: fad_any_z_eval_fast (the
    11/12 method in 1 <= |z| < 8, |y| < 1; Re w less accurate near the real axis)."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    shape = x.shape
    xf, yf = _c_double_array(x), _c_double_array(y)
    wr = np.empty_like(xf)
    wi = np.empty_like(xf)
    (_lib.fad_any_z_eval_fast if fast else _lib.fad_any_z_eval)(xf, yf, xf.size, wr, wi)
    return wr.reshape(shape), wi.reshape(shape)


def w_re(x, y):
    """Re w(x + i y) only (for y > 0 the Voigt function K(x, y)), real arrays or scalars x, y
    (broadcast together); bit-identical to w_reim(x, y)[0], faster in 1 <= |z| < 8, |y| < 1."""
    if np.isscalar(x) and np.isscalar(y):
        return _lib.fad_any_z_re_one(float(x), float(y))
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    shape = x.shape
    xf, yf = _c_double_array(x), _c_double_array(y)
    wr = np.empty_like(xf)
    _lib.fad_any_z_re_eval(xf, yf, xf.size, wr)
    return wr.reshape(shape)


def w(z, fast=False):
    """Faddeeva w(z) = exp(-z^2) erfc(-i z) for any complex z (scalar or array of any shape).
    fast=True: the fast array variant (fad_any_z_eval_fast), also for a scalar z."""
    if np.isscalar(z) and not fast:
        zr, zi = ctypes.c_double(), ctypes.c_double()
        _lib.fad_any_z_one(float(np.real(z)), float(np.imag(z)), ctypes.byref(zr), ctypes.byref(zi))
        return complex(zr.value, zi.value)
    scalar = np.isscalar(z)
    z = np.asarray(z, dtype=np.complex128)
    wr, wi = w_reim(z.real, z.imag, fast=fast)
    out = _to_complex(wr.ravel(), wi.ravel(), z.shape)
    return complex(out) if scalar else out


def wofz(z, out=None):
    """SciPy-compatible interface for the Faddeeva function.

    ``wofz(z, out=None)`` evaluates ``exp(-z**2) * erfc(-i*z)``.  ``z`` is
    array_like and may be real or complex.  The result is a NumPy scalar for
    a scalar/zero-dimensional input and an ndarray for array input.

    ``out`` may be a complex ndarray or a one-element tuple containing it,
    matching ``scipy.special.wofz``.  The input array is never modified.
    """
    z_array = np.asarray(z, dtype=np.complex128)
    result = w(z_array)
    result = np.asarray(result, dtype=np.complex128)

    if out is not None:
        if isinstance(out, tuple):
            if len(out) != 1:
                raise TypeError("output must be an ndarray or a 1-tuple")
            out_array = out[0]
        elif isinstance(out, list):
            raise TypeError("return arrays must be of ArrayType")
        else:
            out_array = out

        if not isinstance(out_array, np.ndarray):
            raise TypeError("return arrays must be of ArrayType")
        try:
            np.copyto(out_array, result, casting="same_kind")
        except (TypeError, ValueError) as exc:
            if out_array.dtype != np.dtype(np.complex128):
                raise TypeError(
                    "Cannot cast ufunc 'wofz' output "
                    f"from dtype('complex128') to dtype('{out_array.dtype}') "
                    "with casting rule 'same_kind'"
                ) from exc
            raise
        return out_array

    if z_array.ndim == 0:
        return result[()]
    return result


class FixedY:
    """Evaluator of w(x + i y) for a fixed real y (any sign; y >= 0 has dedicated kernels:
    Maclaurin / trapezoidal rule / Weideman in the core, asymptotic series in the wings)."""

    threshold = _lib.fad_fixed_y_threshold()

    def __init__(self, y):
        y = float(y)
        self.y = y
        self._s = _FixedYStruct()
        _lib.fad_fixed_y_init(y, ctypes.byref(self._s))

    def __call__(self, x, split=None, fast=False):
        """w(x + i y), x in any order. split=None or True (default): fad_fixed_y_eval_split,
        which splits non decreasing x into intervals (one kernel each) and detects any other
        x itself (then it works as eval); split=False: fad_fixed_y_eval. fast=True: the
        _fast variants (11/12 method for 0 <= y < 1, 1 <= |z| < 8)."""
        scalar = np.isscalar(x)
        x = np.asarray(x, dtype=np.float64)
        shape = x.shape
        xf = np.ascontiguousarray(x).ravel()
        if split is None:
            split = True
        wr = np.empty_like(xf)
        wi = np.empty_like(xf)
        if fast:
            fn = _lib.fad_fixed_y_eval_split_fast if split else _lib.fad_fixed_y_eval_fast
        else:
            fn = _lib.fad_fixed_y_eval_split if split else _lib.fad_fixed_y_eval
        fn(ctypes.byref(self._s), xf, xf.size, wr, wi)
        out = _to_complex(wr, wi, shape)
        return complex(out) if scalar else out

    def re(self, x):
        """Re w(x + i y) only (x in any order): bit-identical to self(x).real."""
        scalar = np.isscalar(x)
        x = np.asarray(x, dtype=np.float64)
        xf = np.ascontiguousarray(x).ravel()
        wr = np.empty_like(xf)
        _lib.fad_fixed_y_re_eval(ctypes.byref(self._s), xf, xf.size, wr)
        return float(wr[0]) if scalar else wr.reshape(x.shape)


def w_fixed_y(x, y, split=None, fast=False):
    """w(x + i y) for real x (array) and one constant real y (fast: see FixedY.__call__)."""
    return FixedY(y)(x, split=split, fast=fast)
