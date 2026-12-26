// Regression test: of3::frames() non-finite atom guard and of3::nearestBin() +Inf / >1e300 saturation.
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>
#include "of3loss.h"

int main() {
  // 1. nearestBin must map >1e300 and +Inf to K - 1, not 0.
  if (of3::nearestBin(1e301, 0.0, 32.0, 64) != 63 ||
      of3::nearestBin(INFINITY, 0.0, 32.0, 64) != 63 ||
      of3::nearestBin(-INFINITY, 0.0, 32.0, 64) != 0) {
    std::fprintf(stderr, "FAIL case1: nearestBin(1e301)=%d, nearestBin(+Inf)=%d (want 63)\n",
                 of3::nearestBin(1e301, 0.0, 32.0, 64), of3::nearestBin(INFINITY, 0.0, 32.0, 64));
    return 1;
  }

  // 2. of3::frames() on 4-token ligand chain where atom 0 has NaN and atoms 1..3 form a 3-4-5 triangle.
  of3::Layout L;
  L.n = 4;
  L.dense = 1;
  L.asym = {0, 0, 0, 0};
  L.atomized = {1, 1, 1, 1};
  L.start = {0, 1, 2, 3};
  L.exists = {1, 1, 1, 1};
  L.frame = {{-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}};

  const double nanv = std::nan("");
  const std::vector<double> x = {
      0.0, 0.0, nanv,
      0.0, 0.0, 0.0,
      3.0, 0.0, 0.0,
      0.0, 4.0, 0.0,
  };
  const std::vector<double> am = {1.0, 1.0, 1.0, 1.0};
  std::vector<std::array<int, 3>> f;
  std::vector<char> valid;
  of3::frames(L, x, am, f, valid);

  if (valid != std::vector<char>{0, 1, 1, 1}) {
    std::fprintf(stderr, "FAIL case2: valid={%d,%d,%d,%d}, want {0,1,1,1}\n",
                 valid[0], valid[1], valid[2], valid[3]);
    return 1;
  }
  const std::array<int, 3> exp1 = {2, 1, 3};
  if (f[1] != exp1) {
    std::fprintf(stderr, "FAIL case2b: f[1]={%d,%d,%d}, want {2,1,3}\n", f[1][0], f[1][1], f[1][2]);
    return 1;
  }

  std::printf("PASS of3loss_frames_bins_test\n");
  return 0;
}
