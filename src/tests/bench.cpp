// bench : simple benchmark of the C99 kernels (the C++ headers in cpp/ only call them).
#include "common.hpp"

int
main() {
  const std::size_t   n = 20000;
  std::vector<double> R(n), I(n);
  volatile double     sink = 0;
  std::printf("C99 kernels, ns per value, n = %zu (best of 7)\n\n", n);
  std::printf("%-36s | %8s %8s | %8s %8s\n", "input", "any", "1x1", "fy", "fy/s");
  for (auto &c : make_cases(n)) {
    const double *x = c.x.data(), *y = c.y.data();
    double       *r = R.data(), *i = I.data();
    double        a = time_ns([&] { fad_any_z_eval(x, y, n, r, i); sink += r[1]; }, n);
    double        s = time_ns([&] { for (std::size_t j = 0; j < n; j++) fad_any_z_one(x[j], y[j], r + j, i + j); sink += r[1]; }, n);
    std::printf("%-36s | %8.2f %8.2f", c.name.c_str(), a, s);
    if (c.fixed) {
      fad_fixed_y f;
      fad_fixed_y_init(y[0], &f);
      double e = time_ns([&] { fad_fixed_y_eval(&f, x, n, r, i); sink += r[1]; }, n);
      double p = time_ns([&] { fad_fixed_y_eval_split(&f, x, n, r, i); sink += r[1]; }, n);
      std::printf(" | %8.2f %8.2f", e, p);
    }
    std::printf("\n");
  }
  std::printf("\nany = fad_any_z_eval on arrays, 1x1 = fad_any_z_one (one call per value),\n"
              "fy = fad_fixed_y_eval, fy/s = fad_fixed_y_eval_split (only for constant y, sorted x).\n"
              "Accuracy: build/test (vs mpmath); more distributions: build/bench_c99.\n");
  return 0;
}
