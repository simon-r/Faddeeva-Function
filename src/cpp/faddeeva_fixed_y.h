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

#ifndef __FADDEEVA_FIXED_Y
#define __FADDEEVA_FIXED_Y

#include <complex>
#include <cstddef>

#include "fad_coeffs.h"   // C99 (c99/): coefficient tables
#include "fad_config.h"   // C99 (c99/): FAD_N, FAD_M, FAD_THRESHOLD
#include "fad_fixed_y.h"  // C99 (c99/): fad_fixed_y_* (extern "C")

// restrict as spelled in the signatures below (GCC / Clang / icpx know __restrict__)
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

/**
 * @brief Faddeeva function \f$w(z)\f$ evaluated on a line of *constant imaginary part*.
 *
 * C++17 interface over the C99 kernels of c99/fad_fixed_y.h: every call goes to the
 * fad_fixed_y_* functions, there is no C++ implementation of the methods here.
 * Programs using this header must link the C99 objects (c99/fad_fixed_y.c and
 * c99/fad_any_z.c, e.g. build/fad_fixed_y.o build/fad_any_z.o).
 *
 * It is meant for the inner loops in which \f$ y = \Im(z) \f$ is a constant of the whole
 * computation and only \f$ x = \Re(z) \f$ runs over the grid, as it happens in
 * RII_KKpQ::compute_W() where \f$ y = a/\cos(\Theta/2) \f$ does not depend on the
 * frequencies nor on the magnetic quantum numbers.
 *
 * Methods, accuracy and limits are those of the C99 code (see c99/fad_fixed_y.h and the
 * README): any y is accepted (y < 0, 0, non finite included), Re w and Im w keep their
 * relative accuracy also for y -> 0.
 *
 * @note the template parameters N and M only name the type and are kept for
 *       compatibility: the orders actually used are those the C99 sources were compiled
 *       with (FAD_N, FAD_M, default 44 and 17). N == 44 selects the high-accuracy C99
 *       functions; any other N (w_fixed_y_fast, w_fixed_y_fastest) selects the
 *       fad_fixed_y_*_fast array functions (11/12 method for 0 <= y < 1 and
 *       1 <= |z| < 8: faster, Re w less accurate near the real axis).
 *
 * @ingroup group20_faddeeva
 */
namespace faddeeva_fixed_y {

  /** @brief Weideman coefficients, tabulated for the supported orders (C99 tables). */
  template <unsigned int N>
  struct weideman_coefficients;

  template <>
  struct weideman_coefficients<24> {
    static constexpr unsigned int order = 24;
    static constexpr double       L     = FAD_W24_L;
    /** highest degree first (Horner order) */
    static constexpr const double (&A)[24] = fad_w24_A;
  };

  template <>
  struct weideman_coefficients<32> {
    static constexpr unsigned int order    = 32;
    static constexpr double       L        = FAD_W32_L;
    static constexpr const double (&A)[32] = fad_w32_A;
  };

  template <>
  struct weideman_coefficients<44> {
    static constexpr unsigned int order    = 44;
    static constexpr double       L        = FAD_W44_L;
    static constexpr const double (&A)[44] = fad_w44_A;
  };

  /**
   * @brief Coefficients of the Laplace asymptotic series \f$c_m = (2m-1)!!/2^m\f$
   *        (highest degree first) and the \f$|z|\f$ threshold of that order (C99 tables).
   */
  template <unsigned int M>
  struct asymptotic_coefficients;

  template <>
  struct asymptotic_coefficients<11> {
    static constexpr unsigned int order     = 11;
    static constexpr double       threshold = FAD_A11_THRESHOLD;
    static constexpr const double (&C)[11]  = fad_a11_C;
  };

  template <>
  struct asymptotic_coefficients<13> {
    static constexpr unsigned int order     = 13;
    static constexpr double       threshold = FAD_A13_THRESHOLD;
    static constexpr const double (&C)[13]  = fad_a13_C;
  };

  template <>
  struct asymptotic_coefficients<17> {
    static constexpr unsigned int order     = 17;
    static constexpr double       threshold = FAD_A17_THRESHOLD;
    static constexpr const double (&C)[17]  = fad_a17_C;
  };

  template <>
  struct asymptotic_coefficients<23> {
    static constexpr unsigned int order     = 23;
    static constexpr double       threshold = FAD_A23_THRESHOLD;
    static constexpr const double (&C)[23]  = fad_a23_C;
  };

  /**
   * @brief Evaluator of \f$ w(x + i y) \f$ for a fixed \f$ y \f$ (wrapper of fad_fixed_y).
   *
   * @tparam N  44: high-accuracy C99 functions; 24 or 32: the C99 *_fast array functions
   * @tparam M  kept for compatibility (11, 13, 17 or 23); the C99 build order is used
   */
  template <unsigned int N, unsigned int M = 17>
  class w_fixed_y_order {
   public:
    using coefficients      = weideman_coefficients<N>;
    using wing_coefficients = asymptotic_coefficients<M>;

    /** @brief |z| at and above which the C99 code uses the asymptotic series (R = 8) */
    static constexpr double threshold = FAD_THRESHOLD;

    /**
     * @brief Construct the evaluator for the given (constant) imaginary part.
     * @param[in] y the imaginary part of the argument (any value)
     */
    inline explicit w_fixed_y_order(const double y) { fad_fixed_y_init(y, &this->p_f); }

    /** @brief the imaginary part this evaluator has been built for */
    inline double
    y() const {
      return this->p_f.y;
    }

    /**
     * @brief Evaluate \f$ w(x + i y) \f$ for a single value of x (fad_fixed_y_one).
     *
     * @param[in] x the real part of the argument
     * @return std::complex<double>
     */
    inline std::complex<double>
    operator()(const double x) const {
      double wr, wi;
      fad_fixed_y_one(&this->p_f, x, &wr, &wi);
      return std::complex<double>(wr, wi);
    }

    /**
     * @brief Evaluate \f$ w(x_j + i y) \f$ for a whole array, x in any order
     *        (fad_fixed_y_eval, or fad_fixed_y_eval_fast for N != 44).
     *
     * @param[in]  x  the array of the real parts, n values
     * @param[in]  n  the number of values
     * @param[out] wr the real parts of the results, n values (must not alias x)
     * @param[out] wi the imaginary parts of the results, n values (must not alias x)
     */
    inline void
    eval(const double *__restrict__ x, const std::size_t n,  //
         double *__restrict__ wr, double *__restrict__ wi) const {
      if (p_fast)
        fad_fixed_y_eval_fast(&this->p_f, x, n, wr, wi);
      else
        fad_fixed_y_eval(&this->p_f, x, n, wr, wi);
    }

    /**
     * @brief Evaluate \f$ w(x_j + i y) \f$ for a whole array, fast path for sorted x
     *        (fad_fixed_y_eval_split, or fad_fixed_y_eval_split_fast for N != 44).
     *
     * x should be non decreasing and without NaN; the C99 code checks this and
     * otherwise evaluates as eval(), so an unsorted x gives correct results (only slower).
     *
     * @param[in]  x  the array of the real parts, n values, non decreasing
     * @param[in]  n  the number of values
     * @param[out] wr the real parts of the results, n values (must not alias x)
     * @param[out] wi the imaginary parts of the results, n values (must not alias x)
     */
    inline void
    eval_split(const double *__restrict__ x, const std::size_t n,  //
               double *__restrict__ wr, double *__restrict__ wi) const {
      if (p_fast)
        fad_fixed_y_eval_split_fast(&this->p_f, x, n, wr, wi);
      else
        fad_fixed_y_eval_split(&this->p_f, x, n, wr, wi);
    }

   private:
    static constexpr bool p_fast = (N != 44);

    fad_fixed_y p_f;  ///< C99 evaluator state, prepared for y
  };

  /**
   * @brief Default evaluator: the high-accuracy C99 functions.
   */
  using w_fixed_y = w_fixed_y_order<44, 17>;

  /** @brief faster / less accurate variants: the C99 *_fast array functions */
  using w_fixed_y_fast    = w_fixed_y_order<32, 17>;
  using w_fixed_y_fastest = w_fixed_y_order<24, 13>;

}  // namespace faddeeva_fixed_y

#endif  // __FADDEEVA_FIXED_Y
