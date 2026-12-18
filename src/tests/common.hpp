/* Copyright (C) 2026 Simone Riva
 *
 * This file is part of Faddeeva-Function.
 *
 * This library is free software; you can redistribute it and/or modify it under
 * the terms of the GNU Lesser General Public License version 2.1, as published
 * by the Free Software Foundation.
 *
 * This library is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 * FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
 * details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with this library; if not, see <https://www.gnu.org/licenses/>.
 *
 * SPDX-License-Identifier: LGPL-2.1-only
 */

// Shared helpers for bench / test / compare.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "fad_any_z.h"    // C99 (c99/)
#include "fad_fixed_y.h"  // C99 (c99/)

struct RefPoint {
  double x, y, re, im;
};

inline std::vector<RefPoint>
load_ref(const char *path) {
  std::vector<RefPoint> v;
  FILE                 *f = std::fopen(path, "r");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(2);
  }
  RefPoint p;
  while (std::fscanf(f, "%lf %lf %lf %lf", &p.x, &p.y, &p.re, &p.im) == 4) v.push_back(p);
  std::fclose(f);
  return v;
}

/** best of r repetitions, ns per value */
template <class F>
double
time_ns(F f, std::size_t n, int r = 7) {
  f();
  double best = 1e300;
  for (int i = 0; i < r; i++) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return best / static_cast<double>(n) * 1e9;
}

inline double
rel_w(double r, double i, double R, double I) {
  return std::hypot(r - R, i - I) / std::hypot(R, I);
}
inline double
rel_c(double a, double b) {
  return b == 0.0 ? std::fabs(a) : std::fabs(a - b) / std::fabs(b);
}

/** the input sets used by bench and compare */
struct Case {
  std::string         name;
  std::vector<double> x, y;
  bool                fixed;  // constant y, x sorted
};

inline std::vector<Case>
make_cases(std::size_t n) {
  std::vector<Case>                      c;
  std::mt19937_64                        g(12345);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  auto                                   add = [&](const char *nm, bool fixed, auto gen) {
    Case k{nm, std::vector<double>(n), std::vector<double>(n), fixed};
    for (std::size_t j = 0; j < n; j++) gen(j, k.x[j], k.y[j]);
    c.push_back(k);
  };
  add("x sorted [-60,60], y = 1e-3", true, [&](std::size_t j, double &x, double &y) { x = -60 + 120.0 * j / (n - 1); y = 1e-3; });
  add("x sorted [-60,60], y = 0.5", true, [&](std::size_t j, double &x, double &y) { x = -60 + 120.0 * j / (n - 1); y = 0.5; });
  add("random [-10,10] x [0,5]", false, [&](std::size_t, double &x, double &y) { x = -10 + 20 * U(g); y = 5 * U(g); });
  add("random [-10,10] x [-5,5]", false, [&](std::size_t, double &x, double &y) { x = -10 + 20 * U(g); y = -5 + 10 * U(g); });
  add("random |z| in 1e-3..1e2, Im z > 0", false, [&](std::size_t, double &x, double &y) {
    const double r = std::pow(10.0, -3 + 5 * U(g)), t = M_PI * U(g);
    x = r * std::cos(t);
    y = r * std::sin(t);
  });
  add("random x [-60,60], y [0,1e-3]", false, [&](std::size_t, double &x, double &y) { x = -60 + 120 * U(g); y = 1e-3 * U(g); });
  return c;
}
