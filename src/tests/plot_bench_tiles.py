#!/usr/bin/env python3
# Copyright (C) 2026 Simone Riva
# SPDX-License-Identifier: LGPL-2.1-only
"""Plot tiles.csv produced by bench_tiles as PDFs. Requires NumPy and Matplotlib."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", nargs="?", type=Path, default=Path("./bechmarks_results"))
    args = parser.parse_args()

    with (args.out_dir / "tiles.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("tiles.csv has no header")
        methods = [name.removesuffix("_speedup") for name in reader.fieldnames if name.endswith("_speedup")]
        rows = list(reader)
    if not rows or not methods:
        raise ValueError("tiles.csv has no tiles or methods")

    nx = max(int(row["tile_x"]) for row in rows) + 1
    ny = max(int(row["tile_y"]) for row in rows) + 1
    indices = [(int(row["tile_y"]), int(row["tile_x"])) for row in rows]
    if len(set(indices)) != nx * ny or min(min(index) for index in indices) < 0:
        raise ValueError("tiles.csv must contain exactly one row for each tile")
    extent = [
        min(float(row["real_min"]) for row in rows),
        max(float(row["real_max"]) for row in rows),
        min(float(row["imag_min"]) for row in rows),
        max(float(row["imag_max"]) for row in rows),
    ]

    for metric, title, filename in (
        ("speedup", "Speedup vs MIT", "speedup.pdf"),
        ("mean_relative_difference", "Mean relative difference vs MIT", "relative_difference.pdf"),
    ):
        fig, axes = plt.subplots((len(methods) + 1) // 2, 2, figsize=(12, 3.8 * ((len(methods) + 1) // 2)),
                                 squeeze=False, layout="constrained")
        for ax, method in zip(axes.flat, methods):
            values = np.full((ny, nx), np.nan)
            for row, index in zip(rows, indices):
                values[index] = float(row[f"{method}_{metric}"])
            norm = SymLogNorm(linthresh=1e-16, vmin=0) if metric == "mean_relative_difference" else None
            image = ax.imshow(np.ma.masked_invalid(values), origin="lower", extent=extent,
                              interpolation="nearest", aspect="auto", norm=norm)
            ax.set(title=method, xlabel="Re z", ylabel="Im z")
            fig.colorbar(image, ax=ax)
        for ax in axes.flat[len(methods):]:
            ax.set_visible(False)
        fig.suptitle(title)
        fig.savefig(args.out_dir / filename, dpi=150)
        plt.close(fig)
        print(f"Wrote {args.out_dir / filename}")


if __name__ == "__main__":
    main()
