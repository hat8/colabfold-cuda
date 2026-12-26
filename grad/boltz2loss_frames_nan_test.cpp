// Regression test: non-finite ligand coordinates in b2::frames() must not cause sort UB or hijack valid ligand centres.
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>
#include "boltz2loss.h"

int main() {
  // 4-token ligand chain: atom 0 has NaN, atoms 1..3 form a valid 3-4-5 right triangle.
  b2::Layout B;
  B.n = 4;
  B.dense = 1;
  B.chains = {{0, 1, 2, 3}};
  B.frame = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}};

  const double nanv = std::nan("");
  const std::vector<double> x = {
      nanv, 0.0, 0.0,
      0.0,  0.0, 0.0,
      3.0,  0.0, 0.0,
      0.0,  4.0, 0.0,
  };
  const std::vector<double> gm = {1.0, 1.0, 1.0, 1.0};
  std::vector<std::array<int, 3>> f;
  std::vector<char> colOk;
  b2::frames(B, x, gm, f, colOk);

  if (colOk != std::vector<char>{0, 1, 1, 1}) {
    std::fprintf(stderr, "FAIL colOk: got {%d,%d,%d,%d}, expected {0,1,1,1}\n",
                 colOk[0], colOk[1], colOk[2], colOk[3]);
    return 1;
  }
  const std::array<int, 3> exp0 = {0, 0, 0};
  const std::array<int, 3> exp1 = {2, 1, 3};
  const std::array<int, 3> exp2 = {1, 2, 3};
  const std::array<int, 3> exp3 = {1, 3, 2};
  if (f[0] != exp0 || f[1] != exp1 || f[2] != exp2 || f[3] != exp3) {
    std::fprintf(stderr, "FAIL frames: f[1]={%d,%d,%d} (want {2,1,3})\n", f[1][0], f[1][1], f[1][2]);
    return 1;
  }

  // Also test +Inf on atom 0: self-distance Inf - Inf = NaN must not hijack or trigger sort UB.
  std::vector<double> xInf = x;
  xInf[0] = INFINITY;
  b2::frames(B, xInf, gm, f, colOk);
  if (colOk != std::vector<char>{0, 1, 1, 1} || f[0] != exp0 || f[1] != exp1) {
    std::fprintf(stderr, "FAIL Inf frames: colOk={%d,%d,%d,%d}, f[1]={%d,%d,%d}\n",
                 colOk[0], colOk[1], colOk[2], colOk[3], f[1][0], f[1][1], f[1][2]);
    return 1;
  }

  std::printf("PASS boltz2loss_frames_nan_test\n");
  return 0;
}
