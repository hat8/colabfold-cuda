// Regression test: a non-finite candidate copy must not produce a zero-cost NaN transform that overrides valid symmetry swaps.
#include <cmath>
#include <cstdio>
#include <vector>
#include "rf3sym.h"

int main() {
  // 3-copy homotrimer (4 atoms each). Copies 1 & 2 are swapped in prediction with small noise;
  // copy 3 has a NaN coordinate on one resolved atom.
  of3::PermInput p;
  p.n = 12;
  p.dense = 1;
  p.ent = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  p.asym = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
  p.name = {"A", "B", "C", "D", "A", "B", "C", "D", "A", "B", "C", "D"};
  const double nanv = std::nan("");
  p.xt = {
      0,  0, 0,   1,  0, 0,   0,  2, 0,   0,  0, 3,    // copy 1 at (0, 0, 0)
     10,  0, 0,  11,  0, 0,  10,  2, 0,  10,  0, 3,    // copy 2 at (10, 0, 0)
    nanv, 50, 0,  1, 50, 0,   0, 52, 0,   0, 50, 3,    // copy 3 at (0, 50, 0) with NaN on atom 0
  };
  p.gm = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

  // Prediction places copy 1 near copy 2 (+0.5 in Y) and copy 2 near copy 1 (-0.5 in Y),
  // so valid swap has small nonzero cost > 0 while identity shift has cost >> 0.
  const std::vector<double> x = {
     10,  0.5, 0,  11,  0.5, 0,  10,  2.5, 0,  10,  0.5, 3,
      0, -0.5, 0,   1, -0.5, 0,   0,  1.5, 0,   0, -0.5, 3,
      0, 50.0, 0,   1, 50.0, 0,   0, 52.0, 0,   0, 50.0, 3,
  };
  std::vector<int> keep = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<double> xt(x.size(), 0.0), gm(keep.size(), 0.0);
  rf3sym::subunits(p, keep, x, xt, gm);

  // Copy 1 (atoms 0..3) must be assigned copy 2's truth (x == 10), and copy 2 (atoms 4..7) copy 1's truth (x == 0).
  if (xt[0] != 10.0 || xt[12] != 0.0) {
    std::fprintf(stderr, "FAIL rf3sym_nan_transform: copy1 x0=%g (want 10), copy2 x0=%g (want 0)\n",
                 xt[0], xt[12]);
    return 1;
  }
  std::printf("PASS rf3sym_nan_transform_test\n");
  return 0;
}
