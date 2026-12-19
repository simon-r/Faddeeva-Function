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

"""Check of the Python bindings against the mpmath references in data/ and, if SciPy is
installed, against scipy.special.wofz (which is the MIT Faddeeva package; not required).
Run:  python3 python/test_fastwofz.py   (after make)"""
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastwofz as fw  # noqa: E402

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
fails = 0


def check(name, err, tol):
    global fails
    ok = err <= tol
    fails += not ok
    print(f"  {name:48s} max rel err {err:.2e} (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")


print("library:", fw.library_path)
ref = np.loadtxt(os.path.join(root, "data", "ref_mpmath.txt"))
z = ref[:, 0] + 1j * ref[:, 1]
wref = ref[:, 2] + 1j * ref[:, 3]
print(f"mpmath reference, {z.size} points")
check("w(z) array, any z", np.max(np.abs(fw.w(z) - wref) / np.abs(wref)), 3e-15)
sel = slice(0, None, 37)
ws = np.array([fw.w(complex(v)) for v in z[sel]])
check("w(z) scalar calls", np.max(np.abs(ws - wref[sel]) / np.abs(wref[sel])), 3e-15)
check("wofz(z) scalar", abs(fw.wofz(complex(1.0, 0.5)) - fw.w(complex(1.0, 0.5))), 0)
check("wofz(z) 0-D numpy scalar", isinstance(fw.wofz(np.array(1.0 + 0.5j)), np.complex128), True)
check("wofz(z) array shape", fw.wofz(z[:100].reshape(10, 10)).shape == (10, 10), True)
out = np.empty(z[:100].shape, dtype=np.complex128)
returned = fw.wofz(z[:100], out=out)
check("wofz(z, out=out) fills and returns out", returned is out and np.array_equal(out, fw.w(z[:100])), True)
out_tuple = np.empty(z[:100].shape, dtype=np.complex128)
returned_tuple = fw.wofz(z[:100], out=(out_tuple,))
check("wofz(z, out=(out,)) is supported", returned_tuple is out_tuple and np.array_equal(out_tuple, fw.w(z[:100])), True)
check("w(z) 2-D shape kept", float(fw.w(z[:100].reshape(10, 10)).shape != (10, 10)), 0)
wr, wi = fw.w_reim(z.real, z.imag)
check("w_reim(x, y) == w(z)", float(np.max(np.abs(wr + 1j * wi - fw.w(z)))), 0)
wr, wi = fw.w_reim(z.real[:50, None], np.array([-1.0, 0.0, 2.0]))
# array (blocked) and scalar (4 chains) kernels agree to a few ulp, not bit for bit
wb = fw.w(z.real[:50, None] + 1j * np.array([-1.0, 0.0, 2.0]))
check("w_reim broadcast (50,1)x(3,)", np.inf if wr.shape != (50, 3) else float(np.max(np.abs(wr + 1j * wi - wb) / np.abs(wb))), 0)
check("w_reim vs scalar w() at one point", abs(complex(wr[7, 2], wi[7, 2]) - fw.w(complex(z.real[7], 2.0))) / abs(wb[7, 2]), 5e-15)
# Re w only: bit-identical to the real part of the full functions
check("w_re(x, y) == w_reim(x, y)[0]", float(np.max(np.abs(fw.w_re(z.real, z.imag) - fw.w_reim(z.real, z.imag)[0]))), 0)
check("w_re scalar == w(z).real", max(abs(fw.w_re(float(a), float(b)) - fw.w(complex(a, b)).real) for a, b in zip(z.real.ravel()[:200], z.imag.ravel()[:200])), 5e-15)
_fy = fw.FixedY(0.3)
_xs = np.linspace(-12, 12, 1001)[::-1]
check("FixedY.re(x) == FixedY(x).real", float(np.max(np.abs(_fy.re(_xs) - _fy(_xs).real))), 0)
_xr = np.random.default_rng(5).uniform(-12, 12, 3001); _xr[17] = np.nan
check("FixedY split=True on unsorted x with NaN == split=False",
      float(np.nanmax(np.abs(_fy(_xr, split=True) - _fy(_xr, split=False)))), 0)

# fast variants (normwise accuracy as the high-accuracy ones; Re w is less accurate near the
# real axis, checked componentwise by build/acc_c99)
wf = fw.w(z, fast=True)
check("w(z, fast=True) array, any z (normwise)", np.max(np.abs(wf - wref) / np.abs(wref)), 5e-15)
wr, wi = fw.w_reim(z.real, z.imag, fast=True)
check("w_reim(x, y, fast=True) == w(z, fast=True)", float(np.max(np.abs(wr + 1j * wi - wf))), 0)
check("w(scalar, fast=True) == array fast", abs(fw.w(complex(z[11]), fast=True) - wf[11]), 0)
_x2 = np.linspace(-12, 12, 1001)
check("FixedY(0.3) fast: split == eval (unsorted x)",
      float(np.max(np.abs(_fy(_x2, fast=True) - _fy(_x2[::-1].copy(), split=False, fast=True)[::-1]))), 0)

# fixed y lines of the reference, y > 0 and y <= 0 (y < 0: general path)
errs = []
for yv in np.unique(ref[:, 1]):
    m = ref[:, 1] == yv
    if m.sum() < 20:
        continue
    o = np.argsort(ref[m, 0])
    x = ref[m, 0][o]
    wr = wref[m][o]
    errs.append(np.max(np.abs(fw.w_fixed_y(x, yv) - wr) / np.abs(wr)))
    errs.append(np.max(np.abs(fw.w_fixed_y(x[::-1].copy(), yv)[::-1] - wr) / np.abs(wr)))  # unsorted path
    errs.append(np.max(np.abs(fw.w_fixed_y(x, yv, fast=True) - wr) / np.abs(wr)))
    errs.append(np.max(np.abs(fw.w_fixed_y(x[::-1].copy(), yv, fast=True)[::-1] - wr) / np.abs(wr)))
check(f"w_fixed_y on {len(errs) // 4} lines (split, unsorted, both variants)", max(errs), 5e-15)

# componentwise: lines with y = 0, subnormal and tiny y (Re w = exp(-x^2) << |w|)
with gzip.open(os.path.join(root, "data", "ref_lines0.txt.gz"), "rt") as fh:
    L = np.loadtxt(fh)
er = ei = 0.0
for yv in np.unique(L[:, 1]):
    m = L[:, 1] == yv
    x, R, Q = L[m, 0], L[m, 2], L[m, 3]
    for split in (True, False):
        v = fw.w_fixed_y(x, yv, split=split)
        k = np.abs(R) >= 2.2250738585072014e-308
        er = max(er, np.max(np.abs(v.real[k] - R[k]) / np.abs(R[k])))
        k = np.abs(Q) >= 2.2250738585072014e-308
        ei = max(ei, np.max(np.abs(v.imag[k] - Q[k]) / np.abs(Q[k])))
check("w_fixed_y lines0 (y = 0 .. 7), Re w componentwise", er, 5e-15)
check("w_fixed_y lines0 (y = 0 .. 7), Im w componentwise", ei, 5e-15)
check("special values: w(0 - i inf) = +inf, w(inf) = 0, w(nan) = nan",
      float(not (fw.w(complex(0.0, -np.inf)) == complex(np.inf, 0.0) and fw.w(complex(np.inf, 0.0)) == 0
                 and np.isnan(fw.w(complex(np.nan, 1.0)).real))), 0)

try:
    from scipy.special import wofz
    rng = np.random.default_rng(1)
    zz = (rng.uniform(-30, 30, 200000) + 1j * rng.uniform(-10, 10, 200000))
    d = np.max(np.abs(fw.w(zz) - wofz(zz)) / np.abs(wofz(zz)))
    # the difference is MIT's error (~1e-14, up to ~1e-12 for Im z < 0): build/compare
    check("w(z) vs scipy.special.wofz (MIT), 2e5 random z", d, 5e-12)
except ImportError:
    print("  (SciPy not installed: comparison with scipy.special.wofz skipped)")

print("ALL PYTHON TESTS PASSED" if not fails else f"FAILED ({fails})")
sys.exit(1 if fails else 0)
