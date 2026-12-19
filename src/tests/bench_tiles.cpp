/* Copyright (C) 2026 Simone Riva
 * SPDX-License-Identifier: LGPL-2.1-only
 *
 * From src/:
 *   make build/bench_tiles
 *   build/bench_tiles [out_dir [start_real start_imag length_real length_imag tile_side]]
 *   python3 tests/plot_bench_tiles.py [out_dir]
 */

#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "Faddeeva.hh"
#include "fad_any_z.h"
#include "fad_fixed_y.h"

namespace {

constexpr std::size_t side = 100;
constexpr std::size_t points = side * side;
constexpr int repetitions = 3;
constexpr std::array<const char *, 8> methods = {
    "any", "any_fast", "any_one", "fixed", "fixed_split",
    "fixed_fast", "fixed_split_fast", "fixed_one"};

struct Grid {
  std::vector<double> x = std::vector<double>(points);
  std::vector<double> y = std::vector<double>(points);
  std::vector<double> r = std::vector<double>(points);
  std::vector<double> i = std::vector<double>(points);
  std::vector<double> ref_r = std::vector<double>(points);
  std::vector<double> ref_i = std::vector<double>(points);
};

struct Result {
  double ns;
  double speedup;
  double relative_difference;
  std::size_t valid;
};

struct Summary {
  long double speedup = 0;
  long double difference = 0;
  std::size_t difference_tiles = 0;
  std::size_t excluded = 0;
};

double parse_number(const char *text, const char *name) {
  char *end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value))
    throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
  return value;
}

std::size_t tile_count(double length, double tile_side) {
  const double count = std::ceil(length / tile_side);
  // Keep the conversion and the tile-index-to-double conversion exact.
  if (!std::isfinite(count) || count < 1 || count > 9007199254740991.0 ||
      static_cast<long double>(count) > static_cast<long double>(std::numeric_limits<std::size_t>::max()))
    throw std::invalid_argument("invalid or too large tile count");
  return static_cast<std::size_t>(count);
}

template <typename F>
double time_ns(F f) {
  f();  // warm-up
  double elapsed = 0;
  for (int repeat = 0; repeat < repetitions; ++repeat) {
    const auto start = std::chrono::steady_clock::now();
    f();
    elapsed += std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - start).count();
  }
  return elapsed / (repetitions * points);
}

void evaluate(std::size_t method, Grid &g) {
  if (method == 0) {
    fad_any_z_eval(g.x.data(), g.y.data(), points, g.r.data(), g.i.data());
  } else if (method == 1) {
    fad_any_z_eval_fast(g.x.data(), g.y.data(), points, g.r.data(), g.i.data());
  } else if (method == 2) {
    for (std::size_t j = 0; j < points; ++j)
      fad_any_z_one(g.x[j], g.y[j], &g.r[j], &g.i[j]);
  } else {
    for (std::size_t row = 0; row < side; ++row) {
      const std::size_t j = row * side;
      fad_fixed_y fixed;
      fad_fixed_y_init(g.y[j], &fixed);
      if (method == 3)
        fad_fixed_y_eval(&fixed, &g.x[j], side, &g.r[j], &g.i[j]);
      else if (method == 4)
        fad_fixed_y_eval_split(&fixed, &g.x[j], side, &g.r[j], &g.i[j]);
      else if (method == 5)
        fad_fixed_y_eval_fast(&fixed, &g.x[j], side, &g.r[j], &g.i[j]);
      else if (method == 6)
        fad_fixed_y_eval_split_fast(&fixed, &g.x[j], side, &g.r[j], &g.i[j]);
      else
        for (std::size_t k = j; k < j + side; ++k)
          fad_fixed_y_one(&fixed, g.x[k], &g.r[k], &g.i[k]);
    }
  }
}

Result measure(std::size_t method, Grid &g, double ref_ns) {
  const double ns = time_ns([&] { evaluate(method, g); });
  if (ns <= 0 || !std::isfinite(ns))
    throw std::runtime_error("clock did not produce a valid timing");

  long double sum = 0;
  std::size_t valid = 0;
  for (std::size_t j = 0; j < points; ++j) {
    if (!std::isfinite(g.r[j]) || !std::isfinite(g.i[j]) ||
        !std::isfinite(g.ref_r[j]) || !std::isfinite(g.ref_i[j]))
      continue;
    const long double rr = g.ref_r[j], ri = g.ref_i[j];
    const long double denominator = std::hypot(rr, ri);
    const long double numerator = std::hypot(static_cast<long double>(g.r[j]) - rr,
                                             static_cast<long double>(g.i[j]) - ri);
    sum += denominator == 0 ? (numerator == 0 ? 0 : std::numeric_limits<long double>::infinity())
                            : numerator / denominator;
    ++valid;
  }
  return {ns, ref_ns / ns,
          valid ? static_cast<double>(sum / valid) : std::numeric_limits<double>::quiet_NaN(), valid};
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 1 && argc != 2 && argc != 7) {
      std::cerr << "usage: " << argv[0]
                << " [out_dir [start_real start_imag length_real length_imag tile_side]]\n";
      return 2;
    }
    const std::filesystem::path out = argc >= 2 ? argv[1] : "./bechmarks_results";
    const double x0 = argc == 7 ? parse_number(argv[2], "start_real") : -6;
    const double y0 = argc == 7 ? parse_number(argv[3], "start_imag") : -6;
    const double length_x = argc == 7 ? parse_number(argv[4], "length_real") : 12;
    const double length_y = argc == 7 ? parse_number(argv[5], "length_imag") : 12;
    const double tile_side = argc == 7 ? parse_number(argv[6], "tile_side") : 1;
    if (length_x <= 0 || length_y <= 0 || tile_side <= 0)
      throw std::invalid_argument("lengths and tile_side must be positive");
    const std::size_t nx = tile_count(length_x, tile_side), ny = tile_count(length_y, tile_side);
    if (nx > std::numeric_limits<std::size_t>::max() / ny)
      throw std::invalid_argument("total tile count is too large");
    const double end_x = x0 + static_cast<double>(nx) * tile_side;
    const double end_y = y0 + static_cast<double>(ny) * tile_side;
    const double pixel_side = tile_side / side;
    if (!std::isfinite(end_x) || !std::isfinite(end_y) || end_x <= x0 || end_y <= y0 ||
        x0 + pixel_side == x0 || y0 + pixel_side == y0 ||
        end_x - pixel_side == end_x || end_y - pixel_side == end_y)
      throw std::invalid_argument("domain or pixel spacing is not representable");

    std::filesystem::create_directories(out);
    std::ofstream csv(out / "tiles.csv");
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv << std::setprecision(17);
    csv << "tile_x,tile_y,real_min,real_max,imag_min,imag_max,mit_ns_per_value";
    for (const char *name : methods)
      csv << ',' << name << "_ns_per_value," << name << "_speedup," << name
          << "_mean_relative_difference," << name << "_valid";
    csv << '\n';

    Grid g;
    std::array<Summary, methods.size()> summaries{};
    for (std::size_t ty = 0; ty < ny; ++ty) {
      for (std::size_t tx = 0; tx < nx; ++tx) {
        const double left = x0 + static_cast<double>(tx) * tile_side;
        const double bottom = y0 + static_cast<double>(ty) * tile_side;
        for (std::size_t row = 0; row < side; ++row) {
          for (std::size_t col = 0; col < side; ++col) {
            const std::size_t j = row * side + col;
            g.x[j] = left + (static_cast<double>(col) + 0.5) * pixel_side;
            g.y[j] = bottom + (static_cast<double>(row) + 0.5) * pixel_side;
          }
        }
        const double ref_ns = time_ns([&] {
          for (std::size_t j = 0; j < points; ++j) {
            const auto value = Faddeeva::w(std::complex<double>(g.x[j], g.y[j]));
            g.ref_r[j] = value.real();
            g.ref_i[j] = value.imag();
          }
        });
        if (ref_ns <= 0 || !std::isfinite(ref_ns))
          throw std::runtime_error("clock did not produce a valid MIT timing");
        csv << tx << ',' << ty << ',' << left << ',' << x0 + static_cast<double>(tx + 1) * tile_side
            << ',' << bottom << ',' << y0 + static_cast<double>(ty + 1) * tile_side << ',' << ref_ns;
        for (std::size_t m = 0; m < methods.size(); ++m) {
          const Result result = measure(m, g, ref_ns);
          csv << ',' << result.ns << ',' << result.speedup << ',' << result.relative_difference << ',' << result.valid;
          summaries[m].speedup += result.speedup;
          summaries[m].excluded += points - result.valid;
          if (result.valid) {
            summaries[m].difference += result.relative_difference;
            ++summaries[m].difference_tiles;
          }
        }
        csv << '\n';
      }
    }
    csv.close();

    std::ofstream report(out / "README.md");
    report.exceptions(std::ios::failbit | std::ios::badbit);
    report << std::setprecision(17)
           << "# Tiled Faddeeva benchmark\n\n"
           << "- Requested origin: (" << x0 << ", " << y0 << ")\n"
           << "- Requested lengths (real, imaginary): (" << length_x << ", " << length_y << ")\n"
           << "- Tile side: " << tile_side << "; tiles (real x imaginary): " << nx << " x " << ny << "\n"
           << "- Actual upper boundary: (" << end_x << ", " << end_y << ")\n"
           << "- Each tile count is the ceiling of the requested length divided by the tile side.\n"
           << "- Sampling: 100 x 100 pixel centers per tile, ascending real and imaginary coordinates.\n"
           << "- Timings: one warm-up and mean of " << repetitions
           << " runs, in ns/value; speedup is mean MIT time divided by mean method time.\n"
           << "- Fixed-y timing includes initialization once per row; split variants use sorted x.\n"
           << "- Relative difference: mean of |method - MIT| / |MIT| on each tile. For a zero MIT value, "
              "the difference is zero if both values are zero, otherwise infinity.\n"
           << "- Non-finite method or MIT values are excluded; the CSV records the valid point count. "
              "A tile with no valid points has a NaN difference.\n"
           << "- Mean columns below are arithmetic means across tiles; difference excludes tiles with "
              "no valid points. Infinity is retained.\n\n"
           << "Method names correspond to `fad_any_z_eval` (`any`), `fad_any_z_eval_fast` "
              "(`any_fast`), `fad_any_z_one` (`any_one`), and the analogous `fad_fixed_y` "
              "`eval`, `eval_split`, `eval_fast`, `eval_split_fast`, and `one` functions.\n\n"
           << "| Method | Mean tile speedup | Mean tile relative difference | Excluded points |\n"
           << "| --- | ---: | ---: | ---: |\n";
    for (std::size_t m = 0; m < methods.size(); ++m) {
      const auto &s = summaries[m];
      report << "| " << methods[m] << " | " << s.speedup / (nx * ny) << " | "
             << (s.difference_tiles ? s.difference / s.difference_tiles
                                    : std::numeric_limits<long double>::quiet_NaN())
             << " | " << s.excluded << " |\n";
    }
    report << "\n`tiles.csv` contains one row per tile, its bounds, MIT time, and each method's "
              "time, speedup, mean relative difference and valid point count. "
              "Run `python3 tests/plot_bench_tiles.py <out_dir>` from `src/` to generate "
              "`speedup.pdf` and `relative_difference.pdf` (requires NumPy and Matplotlib). "
              "Non-finite values are masked in the plots.\n";
    report.close();
    std::cout << "Wrote " << nx * ny << " tiles to " << out << '\n';
  } catch (const std::exception &error) {
    std::cerr << "bench_tiles: " << error.what() << '\n';
    return 1;
  }
}
