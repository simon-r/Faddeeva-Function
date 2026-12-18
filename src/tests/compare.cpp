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

// compare : comparison of the C99 kernels with the MIT Faddeeva package (downloaded
// by the Makefile into build/mit/). The C++ headers in cpp/ only call the C99 functions,
// so they have no column of their own.
//  1. accuracy of MIT and of these kernels against the 40-digit mpmath reference
//     data/ref_mpmath.txt, by region of the complex plane;
//  2. accuracy per component in units of kappa u on the componentwise-accurate reference
//     sets data/ref_<set>.txt.gz (kappa = condition number of the component w.r.t. x, y);
//  3. maximum relative difference from MIT on the benchmark inputs, and timing.
//
//   compare ref_mpmath.txt [build/ref_<set>.txt ...]
#include <cfloat>
#include <cstring>

#include "Faddeeva.hh"  // MIT (build/mit/)
#include "common.hpp"

namespace {

struct Acc {
  double w = 0, re = 0, im = 0;
  void
  add(double r, double i, const RefPoint &q) {
    w  = std::max(w, rel_w(r, i, q.re, q.im));
    re = std::max(re, rel_c(r, q.re));
    im = std::max(im, rel_c(i, q.im));
  }
};

// max normwise error and componentwise errors in units of kappa u (as tests/acc_c99.c)
struct Kappa {
  double      w = 0, kre = 0, kim = 0;
  std::size_t bad = 0;
  void
  add(double r, double i, const RefPoint &q) {
    const double u = 0x1p-53, R = q.re, Q = q.im, x = q.x, y = q.y;
    if (!std::isfinite(r) || !std::isfinite(i)) {
      bad++;
      return;
    }
    w               = std::max(w, rel_w(r, i, R, Q));
    const double dR = -2.0 * (x * R - y * Q), dI = -2.0 * (x * Q + y * R) + 1.1283791670955125739;
    const double cr = 1.0 + (std::fabs(x * dR) + std::fabs(y * dI)) / std::fabs(R);
    const double ci = 1.0 + (std::fabs(x * dI) + std::fabs(y * dR)) / std::fabs(Q);
    if (std::fabs(R) >= DBL_MIN && std::isfinite(cr)) kre = std::max(kre, std::fabs(r - R) / std::fabs(R) / (cr * u));
    if (std::fabs(Q) >= DBL_MIN && std::isfinite(ci)) kim = std::max(kim, std::fabs(i - Q) / std::fabs(Q) / (ci * u));
  }
};

std::string
set_name(const char *path) {
  std::string s(path);
  const auto  a = s.find_last_of('/');
  if (a != std::string::npos) s = s.substr(a + 1);
  if (s.rfind("ref_", 0) == 0) s = s.substr(4);
  const auto b = s.find('.');
  if (b != std::string::npos) s = s.substr(0, b);
  return s;
}

}  // namespace

int
main(int argc, char **argv) {
  const auto          ref = load_ref(argc > 1 ? argv[1] : "data/ref_mpmath.txt");
  const std::size_t   n   = ref.size();
  std::vector<double> X(n), Y(n), R(n), I(n);
  for (std::size_t j = 0; j < n; j++) {
    X[j] = ref[j].x;
    Y[j] = ref[j].y;
  }
  fad_any_z_eval(X.data(), Y.data(), n, R.data(), I.data());

  // ---- 1. vs mpmath, by region -------------------------------------------------------
  const char *names[] = {"Im z <  0, |z| <  8, |y| < 0.1", "Im z <  0, |z| <  8, |y| >= 0.1",
                         "Im z <  0, |z| >= 8",            "Im z >= 0, |z| <  8, |y| < 0.1",
                         "Im z >= 0, |z| <  8, |y| >= 0.1", "Im z >= 0, |z| >= 8"};
  Acc         mit[6], c99[6];
  int         cnt[6] = {0};
  for (std::size_t j = 0; j < n; j++) {
    const auto &q = ref[j];
    const int   k = (q.y >= 0) * 3 + (std::hypot(q.x, q.y) >= 8 ? 2 : (std::fabs(q.y) >= 0.1));
    auto        m = Faddeeva::w(std::complex<double>(q.x, q.y));
    mit[k].add(m.real(), m.imag(), q);
    c99[k].add(R[j], I[j], q);
    cnt[k]++;
  }
  std::printf("1. max relative error against mpmath (40 digits, %s), %zu points\n", argc > 1 ? argv[1] : "", n);
  std::printf("   (Re / Im columns: relative error of the component; large values where the\n"
              "    component is tiny compared with |w| are mostly ill-conditioning: see table 2)\n\n");
  std::printf("%-33s %5s | %-23s | %-23s\n", "region", "n", "MIT  w / Re / Im", "C99 any  w / Re / Im");
  for (int k = 0; k < 6; k++)
    std::printf("%-33s %5d | %.1e %.1e %.1e | %.1e %.1e %.1e\n", names[k], cnt[k], mit[k].w, mit[k].re, mit[k].im,
                c99[k].w, c99[k].re, c99[k].im);

  // ---- 2. per component, kappa u, reference sets --------------------------------------
  if (argc > 2) {
    std::printf("\n2. componentwise accuracy on the reference sets: max |w| error, max error of Re w\n"
                "   and Im w in units of kappa u (a few kappa u is the best double precision can do)\n\n");
    std::printf("%-12s %7s | %-20s | %-20s\n", "set", "n", "MIT  |w| Re Im", "C99 any  |w| Re Im");
    for (int a = 2; a < argc; a++) {
      const auto          S = load_ref(argv[a]);
      const std::size_t   m = S.size();
      std::vector<double> x(m), y(m), r(m), i(m);
      Kappa               km, k9;
      for (std::size_t j = 0; j < m; j++) {
        x[j] = S[j].x;
        y[j] = S[j].y;
        auto w = Faddeeva::w(std::complex<double>(x[j], y[j]));
        km.add(w.real(), w.imag(), S[j]);
      }
      fad_any_z_eval(x.data(), y.data(), m, r.data(), i.data());
      for (std::size_t j = 0; j < m; j++) k9.add(r[j], i[j], S[j]);
      auto pr = [](const Kappa &k) {
        if (k.bad)
          std::printf("%.1e %5.0f %5.0f+%zunf", k.w, k.kre, k.kim, k.bad);
        else
          std::printf("%.1e %5.0f %5.0f   ", k.w, k.kre, k.kim);
      };
      std::printf("%-12s %7zu | ", set_name(argv[a]).c_str(), m);
      pr(km);
      std::printf(" | ");
      pr(k9);
      std::printf("\n");
    }
    std::printf("   (nf = non-finite results)\n");
  }

  // ---- 3. benchmark inputs: difference from MIT and timing ------------------------
  const std::size_t   nb = 20000;
  std::vector<double> Rb(nb), Ib(nb), MR(nb), MI(nb);
  volatile double     sink = 0;
  std::printf("\n3. benchmark inputs (n = %zu): max rel. difference from MIT on w, ns per value\n\n", nb);
  std::printf("%-36s | %9s | %8s %8s %8s %8s\n", "input", "C99-MIT", "MIT", "C99 any", "C99 1x1", "C99 fy/s");
  for (auto &c : make_cases(nb)) {
    const double *x = c.x.data(), *y = c.y.data();
    for (std::size_t j = 0; j < nb; j++) {
      auto m = Faddeeva::w(std::complex<double>(x[j], y[j]));
      MR[j]  = m.real();
      MI[j]  = m.imag();
    }
    double *r = Rb.data(), *i = Ib.data(), diff = 0;
    fad_any_z_eval(x, y, nb, r, i);
    for (std::size_t j = 0; j < nb; j++) diff = std::max(diff, rel_w(r[j], i[j], MR[j], MI[j]));
    double tm = time_ns([&] { for (std::size_t j = 0; j < nb; j++) { auto w = Faddeeva::w(std::complex<double>(x[j], y[j])); r[j] = w.real(); i[j] = w.imag(); } sink += r[1]; }, nb);
    double tb = time_ns([&] { fad_any_z_eval(x, y, nb, r, i); sink += r[1]; }, nb);
    double tc = time_ns([&] { for (std::size_t j = 0; j < nb; j++) fad_any_z_one(x[j], y[j], r + j, i + j); sink += r[1]; }, nb);
    std::printf("%-36s | %9.1e | %8.2f %8.2f %8.2f", c.name.c_str(), diff, tm, tb, tc);
    if (c.fixed) {
      fad_fixed_y f;
      fad_fixed_y_init(y[0], &f);
      std::printf(" %8.2f", time_ns([&] { fad_fixed_y_eval_split(&f, x, nb, r, i); sink += r[1]; }, nb));
    }
    std::printf("\n");
  }
  std::printf("\nThe differences from MIT are dominated by MIT's own error (tables 1 and 2).\n");
  return 0;
}
