#!/usr/bin/env python3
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
"""References for Im z < 0 where the factor E(z) = exp(-z^2) is hard: |x| ~ |y| up to
DBL_MAX, the exact diagonal, the border of overflow, overflowed results, tiny x.

  python3 mkref_lower.py | gzip -9n > ../data/lower_half_plane.txt.gz

Each line: x y Re(w) Im(w) c, with w at the exact float64 x, y (mpmath, up to ~2400 bits, so
that 2xy is reduced exactly), a component beyond the float64 range written as inf or -inf,
and c = (|2E(z)| + |w(-z)|) / |w(z)| >= 1, the cancellation in w = 2E(z) - w(-z), large only near
the zeros of w (1 where a component overflows)."""
import math
import random
import sys
from multiprocessing import Pool

import mpmath as mp

DBL_MAX = sys.float_info.max


def w_up(z):
    """w(z), Im z > 0, 70 digits; for tiny |Re z| both components have full relative accuracy"""
    if abs(z) < 30:
        if abs(z.real) < mp.mpf(10) ** -40:  # first order in x: w' = -2 z w + 2i/sqrt(pi)
            w0 = mp.erfc(z.imag) * mp.exp(z.imag**2)
            return mp.mpc(w0, z.real * (2 / mp.sqrt(mp.pi) - 2 * z.imag * w0))
        with mp.workdps(120):
            return mp.exp(-z * z) * mp.erfc(-1j * z)
    s = t = mp.mpf(1)
    for m in range(1, 200):
        t = t * (2 * m - 1) / 2 / (z * z)
        s += t
        if abs(t) < mp.mpf(10) ** -45:
            break
    return 1j / mp.sqrt(mp.pi) / z * s


def reference(x, y):
    e = max(math.frexp(x)[1], math.frexp(y)[1], 0)
    mp.mp.prec = 2 * e + 300  # x, y, y^2 - x^2 and 2xy mod 2 pi resolved
    z = mp.mpc(mp.mpf(x), mp.mpf(y))
    ex = mp.mpf(y) ** 2 - mp.mpf(x) ** 2
    ph = 2 * mp.mpf(x) * mp.mpf(y)
    with mp.workdps(70):
        up = w_up(-z)
    if ex < -3000:
        E = mp.mpc(0)
    else:
        m = mp.exp(min(ex, mp.mpf(10) ** 6))
        E = mp.mpc(m * mp.cos(ph), -m * mp.sin(ph))
    w = 2 * E - up
    return w, (abs(2 * E) + abs(up)) / abs(w)


def text(v):
    a = abs(v)
    if a > DBL_MAX * (1 + mp.mpf(2) ** -54):
        return "inf" if v > 0 else "-inf"
    return mp.nstr(v, 25, min_fixed=0, max_fixed=0)


def line(p):
    x, y = p
    w, c = reference(x, y)
    if any(abs(abs(v) / mp.mpf(DBL_MAX) - 1) < mp.mpf(10) ** -12 for v in (w.real, w.imag)):
        return None  # rounding decides whether it overflows
    r, i = text(w.real), text(w.imag)
    return "%.17g %.17g %s %s %.3g" % (x, y, r, i, 1.0 if "inf" in r + i else float(c))


def on_band(r, d):
    """(x, y) with |x| ~ r and y^2 - x^2 ~ d as far as float64 allows"""
    x = r
    s = mp.mpf(x) ** 2 + mp.mpf(d)
    return x, -float(mp.sqrt(s)) if s > 0 else -abs(d) ** 0.5


def main():
    rnd = random.Random(20261225)
    lu = lambda a, b: 10 ** rnd.uniform(a, b)
    sg = lambda: rnd.choice([-1, 1])
    mp.mp.prec = 300
    P = []
    for _ in range(3000):  # band around the diagonal
        x, y = on_band(lu(0.95, 10), rnd.uniform(-740, 709))
        P.append((sg() * x, y))
    for _ in range(2500):  # exact diagonal
        x = lu(0.8, 308.2)
        P.append((sg() * x, -x))
    for _ in range(1500):  # a few float64 numbers from the diagonal
        x = lu(2, 308.2)
        y = -x
        for _ in range(rnd.randint(1, 3)):
            y = math.nextafter(y, rnd.choice([0.0, -math.inf]))
        P.append((sg() * x, y))
    for _ in range(1500):  # border of overflow
        x, y = on_band(lu(-3, 6), rnd.uniform(705, 714))
        P.append((sg() * x, y))
    for _ in range(600):  # overflowed modulus, one component small (2xy near a multiple of pi/2)
        x0 = lu(-1, 2.5)
        x, y = on_band(x0, rnd.uniform(709, 740))
        k = max(1, round(2 * x * -y / (math.pi / 2)))
        P.append((sg() * float(k * mp.pi / 4 / mp.mpf(-y)), y))
    for _ in range(800):  # overflow, any magnitude
        y = -lu(1.45, 308.2)
        P.append((sg() * -y * rnd.random(), y))
    for _ in range(1000):  # near the imaginary axis, x down to subnormal
        P.append((sg() * max(lu(-323.3, -5), 5e-324), -rnd.uniform(1, 40)))
    for _ in range(800):  # |x| > |y|, any magnitude
        x = lu(1, 308.2)
        P.append((sg() * x, -x * rnd.choice([rnd.random(), lu(-20, 0)])))
    for _ in range(1200):  # x and y of unrelated magnitudes
        y = -lu(1.45, 308.2)
        P.append((sg() * max(lu(-323, min(308.2, math.log10(-y) + 1)), 5e-324), y))
    M, S = DBL_MAX, 5e-324
    for x, y in [(M, -M), (M, -M / 2), (M / 2, -M), (S, -M), (M, -S), (2.0**1023, -(2.0**1023)),
                 (S, -26.6), (S, -38.0), (S, -1.0), (2.0**500, -(2.0**500)), (2.0**512, -(2.0**512)),
                 (4096.0, -4096.0), (256.0, -256.0), (S, -40.0), (2.3e-308, -27.0), (1e16, -1e16)]:
        P += [(x, y), (-x, y)]
    with Pool() as pool:
        for s in pool.imap(line, P, 50):
            if s:
                print(s)


if __name__ == "__main__":
    main()
