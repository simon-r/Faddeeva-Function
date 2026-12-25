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

/* Runs fad_selftest(). Compiled and linked with the flags of the library (also -ffast-math, which
 * on x86 sets flush-to-zero for the whole program): it is the check of the final executable. */
#include <stdio.h>

#include "fad_selftest.h"

int
main(void) {
  const int r = fad_selftest();
  printf("fad_selftest: %s (%d)\n", r ? "FAIL" : "ok", r);
  if (r & FAD_SELFTEST_ACCURACY)
    printf("  accuracy: a value is out of tolerance or NaN\n");
  if (r & FAD_SELFTEST_SPECIAL)
    printf("  special values: inf, NaN or signed zero not as documented\n");
  if (r & FAD_SELFTEST_REAL_PART)
    printf("  the Re w functions differ from the complete ones\n");
  if (r & FAD_SELFTEST_ROUNDING)
    printf("  the rounding mode is not round-to-nearest\n");
  if (r & FAD_SELFTEST_X87)
    printf("  compiled for x87 extended precision: use -msse2 -mfpmath=sse\n");
  return r != 0;
}
