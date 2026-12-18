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

// bench_rand N [points_per_line] [seed]
//
// Large random benchmark of the C99 functions and of the MIT Faddeeva package
// (downloaded by the Makefile into build/mit/).
// The C++ headers in cpp/ only call the C99 functions, so they are not timed.
//
//  A. "lines": N points on N/P random lines of constant y > 0 (log-uniform in
//     [1e-4, 10]), x uniform in [-30, 30], P points per line (default 1000).
//     Here fixed_y and any_z can both be used on the same data:
//       fixed_y eval, eval_split (x sorted per line), any_z eval, any_z one-by-one,
//       and MIT.
//  B. "plane": N points z uniform in |x| < 30, |y| < 10 (both half planes) and
//     N points log-polar |z| in [1e-4, 1e3], all angles: only any_z and MIT.
//
// Differences: relative difference on w, Re w and Im w (max and percentiles) from the
// C99 fad_any_z_eval, which acc_c99 checks against mpmath (componentwise within a few
// kappa u). mpmath is too slow for N ~ 1e6-1e8: the true error is measured by acc_c99
// (and, for MIT too, by compare). The MIT row shows MIT's difference from the C99
// evaluation, which is mostly MIT's own error (~1e-14, up to 1e-11 on a component;
// compare, table 2).
#include <cstring>

#include "Faddeeva.hh"
#include "common.hpp"

namespace {

const double *g_x = nullptr, *g_y = nullptr;  // current inputs, for the worst-point report

struct Stats {
  std::vector<double> e;
  void
  reset(std::size_t n) {
    e.assign(n, 0.0);
  }
  void
  print(const char *name) {
    std::vector<double> s = e;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) { return s[std::min(s.size() - 1, static_cast<std::size_t>(p * (s.size() - 1)))]; };
    double mean = 0;
    for (double v : s) mean += v;
    mean /= static_cast<double>(s.size());
    std::printf("    %-26s mean %.1e  p50 %.1e  p99 %.1e  p99.99 %.1e  max %.1e\n", name, mean, pct(0.5), pct(0.99),
                pct(0.9999), s.back());
  }
};

// difference of (r, i) from the reference (mr, mi): on w, and on the components where they are not
// tiny compared with |w| (|component| >= 1e-3 |w|, otherwise cancellation dominates)
void
errors(const double *r, const double *i, const double *mr, const double *mi, std::size_t n, Stats &ew, Stats &er,
       Stats &ei) {
  ew.reset(n);
  er.reset(n);
  ei.reset(n);
  std::size_t bad = 0;
  for (std::size_t j = 0; j < n; j++) {
    const double a = std::hypot(mr[j], mi[j]);
    if (!std::isfinite(a) || !std::isfinite(r[j]) || !std::isfinite(i[j])) {
      bad++;  // counted, excluded from the statistics
      continue;
    }
    ew.e[j]        = std::hypot(r[j] - mr[j], i[j] - mi[j]) / a;
    er.e[j]        = std::fabs(mr[j]) >= 1e-3 * a ? std::fabs(r[j] - mr[j]) / std::fabs(mr[j]) : 0.0;
    ei.e[j]        = std::fabs(mi[j]) >= 1e-3 * a ? std::fabs(i[j] - mi[j]) / std::fabs(mi[j]) : 0.0;
  }
  if (bad) std::printf("    (%zu non-finite values excluded)\n", bad);
}

double g_ns_mit = 0;  // MIT time of the current set, for the speed ratio

void
report(const char *name, double ns, const double *r, const double *i, const double *mr, const double *mi,
       std::size_t n) {
  Stats ew, er, ei;
  errors(r, i, mr, mi, n, ew, er, ei);
  std::printf("  %-34s %8.2f ns/value   x%6.1f vs MIT\n", name, ns, g_ns_mit / ns);
  ew.print("rel. diff. from C99 eval, w");
  if (g_x) {
    std::size_t k = static_cast<std::size_t>(std::max_element(ew.e.begin(), ew.e.end()) - ew.e.begin());
    std::printf("    %-26s z = %.17g %+.17g i\n", "largest w diff at", g_x[k], g_y[k]);
  }
  er.print("Re w (|Re w| >= 1e-3|w|)");
  ei.print("Im w (|Im w| >= 1e-3|w|)");
}

}  // namespace

int
main(int argc, char **argv) {
  if (argc < 2 || std::atof(argv[1]) < 1) {
    std::fprintf(stderr, "usage: %s N [points_per_line=1000] [seed=1]\n", argv[0]);
    return 2;
  }
  const std::size_t N    = static_cast<std::size_t>(std::atof(argv[1]));  // accepts 1e7
  std::size_t       P    = argc > 2 ? static_cast<std::size_t>(std::atof(argv[2])) : 1000;
  const unsigned    seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1u;
  P                      = std::max<std::size_t>(1, std::min(P, N));
  const std::size_t nl   = (N + P - 1) / P;
  const int         reps = N >= 1000000 ? 1 : (N >= 100000 ? 3 : 7);

  std::printf("bench_rand: N = %zu, %zu lines of %zu points, seed %u, best of %d run(s)\n", N, nl, P, seed, reps);
  std::printf("memory: ~%.0f MB\n\n", 12.0 * 8.0 * static_cast<double>(N) / 1e6);

  std::mt19937_64                        g(seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<double>                    X(N), Y(N), R(N), I(N), MR(N), MI(N);
  volatile double                        sink = 0;
  g_x = X.data();
  g_y = Y.data();

  // reference for the differences: C99 array evaluation; MIT timed and reported first
  auto run_ref = [&](const double *x, const double *y, std::size_t n) {
    g_ns_mit = time_ns(
        [&] {
          for (std::size_t j = 0; j < n; j++) {
            const auto w = Faddeeva::w(std::complex<double>(x[j], y[j]));
            R[j]         = w.real();
            I[j]         = w.imag();
          }
          sink += R[0];
        },
        n, reps);
    const double t = time_ns([&] { fad_any_z_eval(x, y, n, MR.data(), MI.data()); sink += MR[0]; }, n, reps);
    report("MIT Faddeeva::w", g_ns_mit, R.data(), I.data(), MR.data(), MI.data(), n);
    return t;
  };

  // ======================================================= A. lines ================
  std::vector<std::size_t> start(nl + 1);
  for (std::size_t l = 0; l <= nl; l++) start[l] = std::min(N, l * P);
  std::vector<double> ylines(nl);
  for (std::size_t l = 0; l < nl; l++) {
    ylines[l] = std::pow(10.0, -4.0 + 5.0 * U(g));
    for (std::size_t j = start[l]; j < start[l + 1]; j++) {
      X[j] = -30.0 + 60.0 * U(g);
      Y[j] = ylines[l];
    }
    std::sort(X.begin() + start[l], X.begin() + start[l + 1]);  // sorted: eval_split usable
  }
  std::printf("A. %zu lines of constant y in [1e-4, 10] (log-uniform), x uniform in [-30, 30], sorted\n", nl);
  const double t_ref = run_ref(X.data(), Y.data(), N);
  std::printf("  %-34s %8.2f ns/value   x%6.1f vs MIT   (reference for the differences)\n", "C99 fad_any_z_eval",
              t_ref, g_ns_mit / t_ref);

  auto lines = [&](auto f) {
    return time_ns(
        [&] {
          for (std::size_t l = 0; l < nl; l++) f(ylines[l], start[l], start[l + 1] - start[l]);
          sink += R[0];
        },
        N, reps);
  };
  double t;
  t = lines([&](double y, std::size_t s, std::size_t n) {
    fad_fixed_y f;
    fad_fixed_y_init(y, &f);
    fad_fixed_y_eval_split(&f, &X[s], n, &R[s], &I[s]);
  });
  report("C99 fad_fixed_y_eval_split", t, R.data(), I.data(), MR.data(), MI.data(), N);
  t = lines([&](double y, std::size_t s, std::size_t n) {
    fad_fixed_y f;
    fad_fixed_y_init(y, &f);
    fad_fixed_y_eval(&f, &X[s], n, &R[s], &I[s]);
  });
  report("C99 fad_fixed_y_eval", t, R.data(), I.data(), MR.data(), MI.data(), N);
  t = lines([&](double y, std::size_t s, std::size_t n) {
    fad_fixed_y f;
    fad_fixed_y_init(y, &f);
    for (std::size_t j = s; j < s + n; j++) fad_fixed_y_one(&f, X[j], &R[j], &I[j]);
  });
  report("C99 fad_fixed_y_one (1 call/value)", t, R.data(), I.data(), MR.data(), MI.data(), N);
  t = time_ns([&] { for (std::size_t j = 0; j < N; j++) fad_any_z_one(X[j], Y[j], &R[j], &I[j]); sink += R[0]; }, N, reps);
  report("C99 fad_any_z_one (1 call/value)", t, R.data(), I.data(), MR.data(), MI.data(), N);

  // ======================================================= B. plane ================
  for (int set = 0; set < 2; set++) {
    if (set == 0) {
      for (std::size_t j = 0; j < N; j++) {
        X[j] = -30.0 + 60.0 * U(g);
        Y[j] = -10.0 + 20.0 * U(g);
      }
      std::printf("\nB1. z uniform in |x| < 30, |y| < 10 (both half planes, unsorted): any_z only\n");
    } else {
      for (std::size_t j = 0; j < N; j++) {
        const double r = std::pow(10.0, -4.0 + 7.0 * U(g)), th = 2.0 * M_PI * U(g);
        X[j]           = r * std::cos(th);
        Y[j]           = r * std::sin(th);
        if (Y[j] * Y[j] - X[j] * X[j] > 700.0) Y[j] = std::fabs(Y[j]);  // keep w finite
      }
      std::printf("\nB2. z log-polar, |z| in [1e-4, 1e3], all angles (w finite): any_z only\n");
    }
    const double tr = run_ref(X.data(), Y.data(), N);
    std::printf("  %-34s %8.2f ns/value   x%6.1f vs MIT   (reference for the differences)\n", "C99 fad_any_z_eval",
                tr, g_ns_mit / tr);
    t = time_ns([&] { for (std::size_t j = 0; j < N; j++) fad_any_z_one(X[j], Y[j], &R[j], &I[j]); sink += R[0]; }, N, reps);
    report("C99 fad_any_z_one (1 call/value)", t, R.data(), I.data(), MR.data(), MI.data(), N);
  }
  std::printf("\nTrue errors (vs mpmath, per component and in kappa u): build/acc_c99; MIT too: build/compare.\n");
  return 0;
}
