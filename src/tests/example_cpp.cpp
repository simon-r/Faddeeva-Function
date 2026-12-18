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

// Minimal C++17 usage example of the headers in cpp/. They are wrappers of the C99 code:
// compile with -Icpp -Ic99 and link fad_any_z.o and fad_fixed_y.o.
#include <complex>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "faddeeva_any_z.h"
#include "faddeeva_fixed_y.h"

int
main() {
  using cplx = std::complex<double>;

  const std::vector<double> x = {-3.0, -1.0, 0.0, 1.0, 3.0}, y = {0.5, -0.5, 1e-8, 2.0, -20.0};
  const std::size_t         n = x.size();
  std::vector<double>       wr(n), wi(n);

  // 1. any z, arrays of real and imaginary parts, in any order
  faddeeva_any_z::w_any_z::eval(x.data(), y.data(), n, wr.data(), wi.data());
  for (std::size_t j = 0; j < n; j++) std::printf("w(%5.1f %+g i) = %.16e %+.16e i\n", x[j], y[j], wr[j], wi[j]);

  // 2. any z, one value: w(z) or w(a, b)
  const cplx w1 = faddeeva_any_z::w(cplx(1.5, -0.25));
  std::printf("w(1.5 - 0.25 i) = %.16e %+.16e i\n", w1.real(), w1.imag());

  // 3. any z, arrays of std::complex
  const std::vector<cplx> z = {{0.0, 1.0}, {2.0, 0.5}};
  std::vector<cplx>       w(z.size());
  faddeeva_any_z::w_any_z::eval(z.data(), z.size(), w.data());
  std::printf("w(2 + 0.5 i)    = %.16e %+.16e i\n", w[1].real(), w[1].imag());

  // 4. constant y: build the evaluator once, then use it on many x
  const faddeeva_fixed_y::w_fixed_y line(0.1);

  const cplx w3 = line(3.0);  // one value
  std::printf("w(3 + 0.1 i)    = %.16e %+.16e i  (one value)\n", w3.real(), w3.imag());

  line.eval(x.data(), n, wr.data(), wi.data());  // array, x in any order
  std::printf("w(3 + 0.1 i)    = %.16e %+.16e i  (eval)\n", wr[4], wi[4]);

  line.eval_split(x.data(), n, wr.data(), wi.data());  // array, faster when x is sorted
  std::printf("w(3 + 0.1 i)    = %.16e %+.16e i  (eval_split)\n", wr[4], wi[4]);

  // 5. faster variant, Re w less accurate near the real axis: same calls
  const faddeeva_fixed_y::w_fixed_y_fast fast(0.1);
  fast.eval_split(x.data(), n, wr.data(), wi.data());
  std::printf("w(3 + 0.1 i)    = %.16e %+.16e i  (fast)\n", wr[4], wi[4]);
  return 0;
}
