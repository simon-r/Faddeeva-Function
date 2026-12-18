/* Minimal pure-C99 usage example (compiled with -std=c99 -pedantic by make). */
#include <complex.h>
#include <stdio.h>

#include "fad_any_z.h"
#include "fad_fixed_y.h"

int
main(void) {
  double         x[5] = {-3.0, -1.0, 0.0, 1.0, 3.0}, y[5] = {0.5, -0.5, 1e-8, 2.0, -20.0};
  double         wr[5], wi[5];
  double complex w;
  fad_fixed_y    f;
  int            j;

  fad_any_z_eval(x, y, 5, wr, wi); /* arbitrary z, arrays */
  for (j = 0; j < 5; j++) printf("w(%5.1f %+g i) = %.16e %+.16e i\n", x[j], y[j], wr[j], wi[j]);

  w = fad_any_z_w(1.5 - 0.25 * I); /* arbitrary z, one value, C99 complex */
  printf("w(1.5 - 0.25 i) = %.16e %+.16e i\n", creal(w), cimag(w));

  fad_fixed_y_init(0.1, &f); /* constant imaginary part */
  fad_fixed_y_eval_split(&f, x, 5, wr, wi);
  printf("w(3 + 0.1 i)    = %.16e %+.16e i\n", wr[4], wi[4]);
  return 0;
}
