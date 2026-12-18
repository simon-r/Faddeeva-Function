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

"""Demo: the Faddeeva function w(z) on the complex plane, computed with the C99 kernels.

    python3 python/demo_colormap.py [--extent 6] [--n 1200] [--out faddeeva_colormap.png]

Panels
  (a) domain colouring: hue = arg w (cyclic), brightness = log10|w| (banded);
  (b) log10|w| with contour lines;
  (c) Re w and (d) Im w on a symmetric-log diverging scale;
  (e) Voigt profiles Re w(x + i y) from the fixed-y evaluator for a few y > 0.
Needs numpy and matplotlib; scipy (optional) is used only for a timing/accuracy check
against scipy.special.wofz (the MIT Faddeeva package).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastwofz as fw  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import SymLogNorm, hsv_to_rgb  # noqa: E402


def timed(f, *a, repeat=3):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        r = f(*a)
        best = min(best, time.perf_counter() - t0)
    return r, best


def domain_colouring(w):
    """hue = arg w, value = fractional part of log2|w| (bands at every factor 2), full saturation."""
    h = (np.angle(w) / (2 * np.pi)) % 1.0
    la = np.log2(np.abs(w) + 1e-300)
    v = 0.55 + 0.45 * (la - np.floor(la))
    s = np.full_like(h, 0.85)
    return hsv_to_rgb(np.dstack([h, s, v]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extent", type=float, default=6.0, help="plot |Re z|, |Im z| <= extent (default 6)")
    ap.add_argument("--n", type=int, default=1200, help="grid points per axis (default 1200)")
    ap.add_argument("--out", default="faddeeva_colormap.png")
    a = ap.parse_args()

    L, n = a.extent, a.n
    xs = np.linspace(-L, L, n)
    X, Y = np.meshgrid(xs, xs)
    Z = X + 1j * Y

    W, t_c = timed(fw.w, Z)
    print(f"library        : {fw.library_path}")
    print(f"grid           : {n} x {n} = {Z.size} points, |Re z|,|Im z| <= {L}")
    print(f"fastwofz.w     : {t_c * 1e3:8.2f} ms  ({t_c / Z.size * 1e9:6.2f} ns/point)")
    note = f"C99 any-z kernel: {t_c / Z.size * 1e9:.1f} ns/point on {n}x{n} points"
    try:
        from scipy.special import wofz
        Ws, t_s = timed(wofz, Z)
        rel = np.abs(W - Ws) / np.abs(Ws)
        print(f"scipy wofz(MIT): {t_s * 1e3:8.2f} ms  ({t_s / Z.size * 1e9:6.2f} ns/point)")
        print(f"max |w - wofz|/|wofz| on the grid: {np.nanmax(rel):.2e}")
        note += f"; scipy wofz (MIT) {t_s / Z.size * 1e9:.1f} ns/point, max rel. diff {np.nanmax(rel):.1e}"
    except ImportError:
        print("scipy not available: no comparison")

    fig = plt.figure(figsize=(13, 15), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62])
    ext = [-L, L, -L, L]
    kw = dict(origin="lower", extent=ext, interpolation="nearest")

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(domain_colouring(W), **kw)
    ax.set_title("(a) domain colouring: hue = arg w, bands = factors of 2 in |w|")

    ax = fig.add_subplot(gs[0, 1])
    lg = np.log10(np.abs(W))
    im = ax.imshow(lg, cmap="Blues", **kw)
    cs = ax.contour(X, Y, lg, levels=[-1, 0, 2, 5, 10], colors="0.25", linewidths=0.8)
    ax.clabel(cs, fmt=lambda v: f"$10^{{{v:g}}}$", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85, label="log10 |w|")
    ax.set_title("(b) log10 |w(z)|  (|w| ~ e^{y^2-x^2} below the real axis)")

    norm = SymLogNorm(linthresh=1e-2, vmin=-1e6, vmax=1e6, base=10)
    for k, (part, name) in enumerate([(W.real, "Re w"), (W.imag, "Im w")]):
        ax = fig.add_subplot(gs[1, k])
        im = ax.imshow(part, cmap="RdBu_r", norm=norm, **kw)
        fig.colorbar(im, ax=ax, shrink=0.85, label=f"{name} (symlog, linear for |.| < 1e-2)")
        ax.set_title(f"({'cd'[k]}) {name}(z)")

    for axx in fig.axes:
        if axx.get_label() == "<colorbar>":
            continue
        axx.set_xlabel("Re z")
        axx.set_ylabel("Im z")
        axx.axhline(0, color="k", lw=0.5, alpha=0.5)

    # (e) Voigt profiles from the fixed-y evaluator (x sorted -> asymptotic wings used)
    ax = fig.add_subplot(gs[2, :])
    x = np.linspace(-3 * L, 3 * L, 4001)
    ys = [1e-3, 0.1, 0.5, 1.0, 3.0]
    ramp = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]  # ordinal: light = small y
    for yv, c in zip(ys, ramp):
        H = fw.w_fixed_y(x, yv).real
        ax.semilogy(x, H, color=c, lw=2)
        ax.annotate(f"y = {yv:g}", xy=(x[-1], H[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color="0.2")
    ax.set_xlim(x[0], x[-1] * 1.12)
    ax.set_xlabel("x")
    ax.set_ylabel("Re w(x + i y)  (Voigt H)")
    ax.set_title("(e) Voigt profiles Re w(x + i y) from the fixed-y evaluator (log scale)")
    ax.grid(True, which="major", color="0.9", lw=0.6)

    fig.suptitle("Faddeeva function w(z) = exp(-z^2) erfc(-iz) on the complex plane\n" + note, fontsize=12)
    fig.savefig(a.out, dpi=110)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
