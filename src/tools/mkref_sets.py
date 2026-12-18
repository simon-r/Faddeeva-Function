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

"""Reference sets data/ref_<set>.txt(.gz) for tests/acc_c99.c, with mpmath.
The working precision is raised per point until the smaller component of w is resolved
(componentwise-accurate references), and checked against 30 more digits.
From the critical review of 2026-12-12 (sets core .. stokes, lines), plus lines0
(fixed-y lines with y = 0, subnormal and tiny y, y just below 1).
Usage:  python3 tools/mkref_sets.py sets|lines|lines0|stokes|ring8   (writes data/ref_*.txt; then gzip -9)
        python3 tools/mkref_sets.py fresh SEED N OUT   (N new random points, any region)
Needs mpmath; ~1 h on 4 cores for all sets, ~1 min for fresh with N = 4000.
The sets mac, trapb, fresh, zeros, lines2 in data/ come from the second critical review
(2026-12-12, seed 20261212, its tools/mkref2.py and mklines2.py), same reference routine."""
import mpmath as mp, random, math, sys
from multiprocessing import Pool
mp.mp.dps = 50
def w_at(x, y, dps):
    with mp.workdps(dps):
        z = mp.mpc(x, y)
        if y >= 0 and abs(z) >= 100:  # Laplace continued fraction, exact for Im z > 0 (erfc loses the phase 2xy)
            t = mp.mpc(0)
            for k in range(200, 0, -1): t = (k / mp.mpf(2)) / (z - t)
            v = 1j / mp.sqrt(mp.pi) / (z - t)
        else:
            v = mp.exp(-z*z) * mp.erfc(-1j*z)
        return +v.real, +v.imag
def w(p):
    """componentwise-accurate reference: the working precision is raised until the smaller
    component (relative to |w|) is resolved to > 25 digits; checked against +30 digits"""
    x, y = p
    d = 50
    for it in range(6):
        re, im = w_at(x, y, d)
        a = mp.sqrt(re*re + im*im)
        comps = [abs(c) for c, zero in ((re, False), (im, x == 0.0)) if not zero and c != 0]
        need = max([0] + [int(-mp.log10(c / a)) + 1 for c in comps]) + 45
        if need <= d: break
        d = min(need, 2000)
    re2, im2 = w_at(x, y, d + 30)
    for c, c2 in ((re, re2), (im, im2)):
        if c2 != 0 and abs(c - c2) > mp.mpf(10)**-25 * abs(c2):
            print('WARN', x, y, d, file=sys.stderr)
    if x == 0.0: im = mp.mpf(0)
    return (x, y, mp.nstr(re, 22, min_fixed=1, max_fixed=0), mp.nstr(im, 22, min_fixed=1, max_fixed=0), float(mp.sqrt(re*re+im*im)) if abs(mp.sqrt(re*re+im*im)) < 1e300 else 1e301)
def lu(a, b): return 10.0 ** random.uniform(a, b)
def sg(): return random.choice((-1.0, 1.0))
def sets():
    random.seed(12345)
    S = {}
    S['core'] = [(random.uniform(-10, 10), random.uniform(0, 10)) for _ in range(10000)]
    S['near_axis'] = [(random.uniform(-30, 30), lu(-14, -1)) for _ in range(10000)] + \
                     [(random.uniform(-30, 30), 0.0) for _ in range(2000)]
    S['wide_log'] = [(sg()*lu(-6, 6), lu(-6, 6)) for _ in range(10000)]
    neg = []
    while len(neg) < 8000:
        x = random.uniform(-30, 30); y = -lu(-6, 1.4)
        if y*y - x*x < 690: neg.append((x, y))
    S['negative_y'] = neg
    b = []
    for _ in range(4000):
        r = random.uniform(7.9, 8.1); t = random.uniform(0, math.pi); b.append((r*math.cos(t), r*math.sin(t)))
    for _ in range(4000):
        b.append((random.uniform(-10, 10), random.uniform(0.09, 0.11)))
    for _ in range(1000):  # just across y = -0.1 and |z| = 8 with y < 0
        b.append((random.uniform(-10, 10), -random.uniform(0.09, 0.11)))
    S['boundaries'] = b
    S['huge'] = [(sg()*lu(6, 300), lu(-300, 300)) for _ in range(1500)] + \
                [(sg()*lu(-300, 300), lu(6, 300)) for _ in range(500)]
    S['tiny'] = [(sg()*lu(-310, -6), lu(-310, -6)) for _ in range(800)] + \
                [(sg()*lu(-310, -6), 0.0) for _ in range(100)] + [(0.0, lu(-310, -6)) for _ in range(100)]
    return S
def lines():
    ys = [1e-12, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.0999, 0.1, 0.1001, 0.5, 1.0, 3.0, 7.99, 8.0, 10.0, 100.0, 1e3, 1e5, 1e10]
    pts = []
    xs = sorted(set([-60 + 120*i/4000 for i in range(4001)] + [s*10**(k/50) for s in (-1, 1) for k in range(-300, 400)]))
    for y in ys:
        pts += [(x, y) for x in xs]
    return pts
def stokes():  # wings just beyond |z| = 8 very close to the axis: Re w = exp(-x^2) + O(y)
    return [(8 + 0.005 * k, y) for y in (1e-18, 1e-22, 1e-26) for k in range(401)]
def ring8(n=4000):  # just beyond |z| = 8 (wing series, truncation largest there), both half planes
    P = []
    for _ in range(n // 2):
        r = random.uniform(8.0, 8.01); t = random.uniform(-math.pi, math.pi); P.append((r*math.cos(t), r*math.sin(t)))
    for _ in range(n - n // 2):  # close to the real axis
        r = random.uniform(8.0, 8.01); y = sg()*lu(-14, 0)
        P.append((sg()*math.sqrt(r*r - y*y), y))
    return P
def fresh(n):  # a new random mix of all regions and switches
    H = math.sqrt(math.pi / 14)
    P = []
    while len(P) < n:
        k = random.randrange(6)
        if k == 0: x = sg()*lu(-4, 3); y = sg()*lu(-14, 1.3)
        elif k == 1: x = random.uniform(-12, 12); y = random.uniform(-3, 12)
        elif k == 2: r = random.uniform(0.9, 1.1) if random.random() < 0.5 else math.sqrt(random.random()); \
            t = random.uniform(-math.pi, math.pi); x = r*math.cos(t); y = r*math.sin(t)
        elif k == 3: x = random.uniform(-8.5, 8.5); y = sg()*(1 + sg()*lu(-16, -3))
        elif k == 4: x = sg()*(random.randint(2, 16) + random.choice((0.0, 0.25, 0.5, 0.75)) + sg()*lu(-15, -3))*H; \
            y = sg()*lu(-14, 0)*0.999
        else: r = random.uniform(7.99, 8.01); y = sg()*lu(-14, 0.9); x = sg()*math.sqrt(max(r*r - y*y, 0.0))
        if y*y - x*x < 690: P.append((x, y))
    return P
def lines0():
    ys = [0.0, 5e-324, 1e-300, 1e-20, 0.3, 0.7071, 0.99, 0.9999999999999999, 2.0, 7.0]
    xs = sorted(set([-40 + 80*i/2000 for i in range(2001)] + [s*10**(k/25) for s in (-1, 1) for k in range(-150, 200)]))
    return [(x, y) for y in ys for x in xs]
if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'fresh':
        seed, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        random.seed(seed)
        with Pool(4) as P, open(out, 'w') as f:
            for x, y, re, im, a in P.map(w, fresh(n), chunksize=50):
                if a < 1e300: f.write(f'{x!r} {y!r} {re} {im}\n')
        print('fresh', seed, n, out)
        sys.exit(0)
    if which == 'ring8':
        random.seed(20261213)
        with Pool(4) as P, open('data/ref_ring8.txt', 'w') as f:
            for x, y, re, im, a in P.map(w, ring8(), chunksize=100):
                if a < 1e300: f.write(f'{x!r} {y!r} {re} {im}\n')
        print('ring8')
        sys.exit(0)
    if which in ('lines0', 'stokes'):
        with Pool(4) as P, open(f'data/ref_{which}.txt', 'w') as f:
            for x, y, re, im, a in P.map(w, lines0() if which == 'lines0' else stokes(), chunksize=200):
                if a < 1e300: f.write(f'{x!r} {y!r} {re} {im}\n')
        sys.exit(0)
    if which == 'sets':
        S = sets()
        with Pool(4) as P:
            for name, pts in S.items():
                with open(f'data/ref_{name}.txt', 'w') as f:
                    for x, y, re, im, a in P.map(w, pts, chunksize=200):
                        if a < 1e300: f.write(f'{x!r} {y!r} {re} {im}\n')
                print(name, len(pts), flush=True)
    else:
        pts = lines()
        with Pool(4) as P, open('data/ref_lines.txt', 'w') as f:
            for x, y, re, im, a in P.map(w, pts, chunksize=500):
                f.write(f'{x!r} {y!r} {re} {im}\n')
        print('lines', len(pts))
