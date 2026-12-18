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

#ifndef __FADDEEVA_ANY_Z
#define __FADDEEVA_ANY_Z

#include <complex>
#include <cstddef>

#include "fad_any_z.h"         // C99 (c99/): fad_any_z_* (extern "C")
#include "faddeeva_fixed_y.h"  // coefficient types, FAD_THRESHOLD

/* 1 when the C99 kernels use hardware FMA, 0 when they use Dekker's exact products: the
 * decision of c99/fad_config.h (FAD_HAVE_FMA, forced with -DFAD_USE_FMA=0|1 when compiling
 * the .c files), as seen with the flags of the including translation unit. Report only:
 * the C99 objects are already compiled. */
#ifndef FADDEEVA_HAS_FMA
#define FADDEEVA_HAS_FMA FAD_HAVE_FMA
#endif

/**
 * @brief Faddeeva function \f$w(z)\f$ for an *arbitrary* complex argument, vectorized.
 *
 * C++17 interface over the C99 kernels of c99/fad_any_z.h: every call goes to the
 * fad_any_z_* functions, there is no C++ implementation of the methods here. Programs
 * using this header must link the C99 objects (c99/fad_any_z.c and c99/fad_fixed_y.c,
 * e.g. build/fad_any_z.o build/fad_fixed_y.o).
 *
 * Companion of faddeeva_fixed_y.h: there the imaginary part is a constant of the loop;
 * here every point carries its own \f$z_j = x_j + i y_j \in \mathbb{C}\f$, in any order.
 * Methods, accuracy, treatment of non-finite inputs and limits are those of the C99 code
 * (see c99/fad_any_z.h and the README).
 *
 * @ingroup group20_faddeeva
 */
namespace faddeeva_any_z {

  /**
   * @brief Evaluator of \f$ w(z) \f$ for arbitrary complex z (wrapper of fad_any_z).
   *
   * @tparam N  44: high-accuracy C99 functions; 24 or 32: fad_any_z_eval_fast for the
   *            array functions (the single-value functions are always fad_any_z_one)
   * @tparam M  kept for compatibility (11, 13, 17 or 23); the orders actually used are
   *            those the C99 sources were compiled with (FAD_N, FAD_M, default 44 / 17)
   */
  template <unsigned int N = 44, unsigned int M = 17>
  class w_any_z_order {
   public:
    using coefficients      = faddeeva_fixed_y::weideman_coefficients<N>;
    using wing_coefficients = faddeeva_fixed_y::asymptotic_coefficients<M>;

    /** @brief |z| at and above which the C99 code uses the asymptotic series (R = 8) */
    static constexpr double radius = FAD_THRESHOLD;

    /** @brief |Im z| below which the Stokes term exp(-z^2) is added in the wings */
    static constexpr double y_real_axis = 0.1;

    /**
     * @brief Single value \f$ w(a + i b) \f$, with a and b arbitrary and free to change
     *        from call to call (fad_any_z_one).
     */
    static std::complex<double>
    eval_one(const double a, const double b) {
      double wr, wi;
      fad_any_z_one(a, b, &wr, &wi);
      return std::complex<double>(wr, wi);
    }

    /** @brief single value, complex argument */
    static std::complex<double>
    eval_one(const std::complex<double> z) {
      return eval_one(z.real(), z.imag());
    }

    std::complex<double>
    operator()(const std::complex<double> z) const {
      return eval_one(z.real(), z.imag());
    }

    std::complex<double>
    operator()(const double a, const double b) const {
      return eval_one(a, b);
    }

    /**
     * @brief Evaluate \f$ w(x_j + i y_j) \f$, j = 0..n-1 (fad_any_z_eval, or
     *        fad_any_z_eval_fast for N != 44). No ordering needed.
     *
     * @param[in]  x  real parts, n values
     * @param[in]  y  imaginary parts, n values (any sign)
     * @param[in]  n  number of values
     * @param[out] wr real parts of w, n values (must not alias x or y)
     * @param[out] wi imaginary parts of w, n values (must not alias x or y)
     */
    static void
    eval(const double *__restrict__ x, const double *__restrict__ y, const std::size_t n,  //
         double *__restrict__ wr, double *__restrict__ wi) {
      if (p_fast)
        fad_any_z_eval_fast(x, y, n, wr, wi);
      else
        fad_any_z_eval(x, y, n, wr, wi);
    }

    /** @brief same, interleaved std::complex input/output (split into chunks of p_chunk
     *         points in stack buffers for the C99 function) */
    static void
    eval(const std::complex<double> *__restrict__ z, const std::size_t n, std::complex<double> *__restrict__ w) {
      alignas(64) double xs[p_chunk], ys[p_chunk], rs[p_chunk], is[p_chunk];
      for (std::size_t j = 0; j < n; j += p_chunk) {
        const std::size_t m = (n - j < p_chunk) ? (n - j) : p_chunk;
        for (std::size_t l = 0; l < m; l++) {
          xs[l] = z[j + l].real();
          ys[l] = z[j + l].imag();
        }
        eval(xs, ys, m, rs, is);
        for (std::size_t l = 0; l < m; l++) w[j + l] = std::complex<double>(rs[l], is[l]);
      }
    }

   private:
    static constexpr bool        p_fast  = (N != 44);
    static constexpr std::size_t p_chunk = 512;  ///< points per call of the C99 function
  };

  /** @brief default: the high-accuracy C99 functions */
  using w_any_z = w_any_z_order<44, 17>;

  /** @brief convenience free function, single value */
  inline std::complex<double>
  w(const std::complex<double> z) {
    return w_any_z::eval_one(z.real(), z.imag());
  }

  /** @brief convenience free function, single value w(a + i b), b free per call */
  inline std::complex<double>
  w(const double a, const double b) {
    return w_any_z::eval_one(a, b);
  }

}  // namespace faddeeva_any_z

#endif  // __FADDEEVA_ANY_Z
