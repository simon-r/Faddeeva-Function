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

// test [ref_mpmath.txt] : accuracy against the 40-digit mpmath reference in data/, plus
// self-consistency (array vs scalar, permutation invariance). Exit code != 0 on failure.
#include "common.hpp"
#include "faddeeva_any_z.h"    // C++ wrappers (cpp/)
#include "faddeeva_fixed_y.h"  // C++ wrappers (cpp/)

static int failures = 0;
static void
check(const char *what, double err, double tol) {
  const bool ok = err <= tol;
  std::printf("  %-52s max rel err %.2e  (tol %.0e)  %s\n", what, err, tol, ok ? "ok" : "FAIL");
  failures += !ok;
}

int
main(int argc, char **argv) {
  const auto  ref = load_ref(argc > 1 ? argv[1] : "data/ref_mpmath.txt");
  std::size_t n   = ref.size();
  std::printf("reference: %zu points, 40-digit mpmath\n", n);
  // with or without hardware FMA the exponent y^2 - x^2 and the phase 2xy of exp(-z^2)
  // are exact (FMA or Dekker products), so the tolerances are the same
  const double tw = 5e-15, tre = 2e-13;
  std::printf("FMA: %s (C++ FADDEEVA_HAS_FMA = %d)\n\n",
              FADDEEVA_HAS_FMA ? "hardware fma" : "none, Dekker exact products", FADDEEVA_HAS_FMA);
  std::vector<double> X(n), Y(n), R(n), I(n);
  for (std::size_t j = 0; j < n; j++) {
    X[j] = ref[j].x;
    Y[j] = ref[j].y;
  }

  // ---- any z: |w| everywhere ----------------------------------------------------
  auto err_w = [&](const std::vector<double> &r, const std::vector<double> &i) {
    double e = 0;
    for (std::size_t j = 0; j < n; j++) e = std::max(e, rel_w(r[j], i[j], ref[j].re, ref[j].im));
    return e;
  };
  // Re w with |Re w| >= 1e-3 |w| (elsewhere the component is ill-conditioned)
  auto err_re = [&](const std::vector<double> &r) {
    double e = 0;
    for (std::size_t j = 0; j < n; j++)
      if (std::fabs(ref[j].re) >= 1e-3 * std::hypot(ref[j].re, ref[j].im)) e = std::max(e, rel_c(r[j], ref[j].re));
    return e;
  };
  std::printf("any z (all %zu points, all four quadrants):\n", n);
  faddeeva_any_z::w_any_z::eval(X.data(), Y.data(), n, R.data(), I.data());
  check("C++ w_any_z::eval, |w|", err_w(R, I), tw);
  check("C++ w_any_z::eval, Re w where |Re w| >= 1e-3 |w|", err_re(R), tre);
  std::vector<double> R2(n), I2(n);
  for (std::size_t j = 0; j < n; j++) {
    auto w = faddeeva_any_z::w(X[j], Y[j]);
    R2[j]  = w.real();
    I2[j]  = w.imag();
  }
  check("C++ w(a,b) scalar, |w|", err_w(R2, I2), tw);
  {
    double e = 0;
    for (std::size_t j = 0; j < n; j++) e = std::max(e, rel_w(R2[j], I2[j], R[j], I[j]));
    check("C++ w(a,b) vs eval (consistency)", e, 5e-15);
  }
  fad_any_z_eval(X.data(), Y.data(), n, R2.data(), I2.data());
  check("C99 fad_any_z_eval, |w|", err_w(R2, I2), tw);
  check("C99 fad_any_z_eval, Re w where |Re w| >= 1e-3 |w|", err_re(R2), tre);
  for (std::size_t j = 0; j < n; j++) fad_any_z_one(X[j], Y[j], &R2[j], &I2[j]);
  check("C99 fad_any_z_one scalar, |w|", err_w(R2, I2), tw);

  // permutation invariance of the array version
  {
    std::vector<std::size_t> p(n);
    for (std::size_t j = 0; j < n; j++) p[j] = j;
    std::shuffle(p.begin(), p.end(), std::mt19937_64(7));
    std::vector<double> Xs(n), Ys(n), Rs(n), Is(n);
    for (std::size_t j = 0; j < n; j++) {
      Xs[j] = X[p[j]];
      Ys[j] = Y[p[j]];
    }
    faddeeva_any_z::w_any_z::eval(Xs.data(), Ys.data(), n, Rs.data(), Is.data());
    std::size_t diff = 0;
    double      dmax = 0;
    for (std::size_t j = 0; j < n; j++) {
      const bool d = (Rs[j] != R[p[j]] || Is[j] != I[p[j]]);
      diff += d;
      if (d) {
        dmax = std::max(dmax, rel_w(Rs[j], Is[j], R[p[j]], I[p[j]]));
        if (std::getenv("FADDEEVA_TEST_VERBOSE"))
          std::printf("    z = %.17g %+.17gi  rel diff %.2e\n", X[p[j]], Y[p[j]], rel_w(Rs[j], Is[j], R[p[j]], I[p[j]]));
      }
    }
    // bit for bit on x86 (SSE2 .. AVX-512) and SVE in our runs. Where the compiler
    // contracts a*b+c into FMA differently in the vector body and in the scalar remainder
    // loop (seen: GCC on NEON with -ffp-contract=fast) a point can change by an ulp with
    // its position; accepted up to 1e-15, the exact count is printed
    const bool ok = diff == 0 || dmax <= 1e-15;
    std::printf("  %-52s %zu differing values  %s\n", "C++ eval, shuffled input (bit for bit)", diff,
                diff == 0 ? "ok" : (ok ? "ok (ulp level, see test.cpp)" : "FAIL"));
    if (diff) std::printf("  %-52s max rel diff %.2e\n", "", dmax);
    failures += !ok;
  }

  // ---- fixed y: lines y > 0 of the reference with x sorted -------------------------
  std::printf("\nfixed y (reference lines with y > 0):\n");
  double e_cpp = 0, e_cpps = 0, e_c = 0, e_cs = 0, e_one = 0;
  std::vector<double> ys;
  for (auto &q : ref)
    if (q.y > 0) ys.push_back(q.y);
  std::sort(ys.begin(), ys.end());
  ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
  int lines = 0;
  for (double yv : ys) {
    std::vector<RefPoint> L;
    for (auto &q : ref)
      if (q.y == yv) L.push_back(q);
    if (L.size() < 20) continue;  // only the grid lines
    lines++;
    std::sort(L.begin(), L.end(), [](const RefPoint &a, const RefPoint &b) { return a.x < b.x; });
    std::size_t         m = L.size();
    std::vector<double> x(m), r(m), i(m);
    for (std::size_t j = 0; j < m; j++) x[j] = L[j].x;
    auto e = [&] {
      double v = 0;
      for (std::size_t j = 0; j < m; j++) v = std::max(v, rel_w(r[j], i[j], L[j].re, L[j].im));
      return v;
    };
    faddeeva_fixed_y::w_fixed_y fy(yv);
    fy.eval(x.data(), m, r.data(), i.data());
    e_cpp = std::max(e_cpp, e());
    fy.eval_split(x.data(), m, r.data(), i.data());
    e_cpps = std::max(e_cpps, e());
    for (std::size_t j = 0; j < m; j++) {
      auto w = fy(x[j]);
      r[j]   = w.real();
      i[j]   = w.imag();
    }
    e_one = std::max(e_one, e());
    fad_fixed_y cy;
    fad_fixed_y_init(yv, &cy);
    fad_fixed_y_eval(&cy, x.data(), m, r.data(), i.data());
    e_c = std::max(e_c, e());
    fad_fixed_y_eval_split(&cy, x.data(), m, r.data(), i.data());
    e_cs = std::max(e_cs, e());
  }
  std::printf("  (%d lines, y from %.0e to %.0e)\n", lines, ys.front(), ys.back());
  check("C++ w_fixed_y::eval, |w|", e_cpp, 5e-15);
  check("C++ w_fixed_y::eval_split, |w|", e_cpps, 5e-15);
  check("C++ w_fixed_y::operator(), |w|", e_one, 5e-15);
  check("C99 fad_fixed_y_eval, |w|", e_c, 5e-15);
  check("C99 fad_fixed_y_eval_split, |w|", e_cs, 5e-15);

  std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL TESTS PASSED", failures, failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
