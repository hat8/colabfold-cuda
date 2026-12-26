// Regression test: masked-out (UNK / chain-broken) residues with NaN/Inf coords must not poison violationLoss or valid neighbors' dx.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "af2loss.h"

static grad::af2loss::Truth makeTwoResidueTruth() {
  grad::af2loss::Truth T;
  T.L = 2;
  T.aatype = {20, 0};              // residue 0 = UNK (no atoms exist), residue 1 = ALA
  T.residueIndex = {0.0, 10.0};    // chain break (gap == 0)
  T.atomExists14.assign(2 * 14, 0.0);
  // Mark ALA N, CA, C, CB, O existing on residue 1.
  for (int k : {0, 1, 2, 3, 4}) T.atomExists14[1 * 14 + k] = 1.0;
  return T;
}

int main() {
  const auto T = makeTwoResidueTruth();
  for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    std::vector<double> pos14(2 * 14 * 3, 0.0);
    // Residue 0 (UNK, atomExists14 == 0) has non-finite garbage in pos14.
    for (int k = 0; k < 14 * 3; ++k) pos14[k] = bad;
    // Residue 1 (ALA) has clean finite backbone coordinates.
    pos14[42 + 0 * 3 + 0] = 0.0;   pos14[42 + 0 * 3 + 1] = 0.0;   pos14[42 + 0 * 3 + 2] = 0.0;
    pos14[42 + 1 * 3 + 0] = 1.458; pos14[42 + 1 * 3 + 1] = 0.0;   pos14[42 + 1 * 3 + 2] = 0.0;
    pos14[42 + 2 * 3 + 0] = 2.009; pos14[42 + 2 * 3 + 1] = 1.420; pos14[42 + 2 * 3 + 2] = 0.0;
    pos14[42 + 3 * 3 + 0] = 1.990; pos14[42 + 3 * 3 + 1] = -0.77; pos14[42 + 3 * 3 + 2] = 1.21;
    pos14[42 + 4 * 3 + 0] = 3.220; pos14[42 + 4 * 3 + 1] = 1.560; pos14[42 + 4 * 3 + 2] = 0.0;

    std::vector<double> dx(2 * 14 * 3, 0.0);
    grad::af2loss::Terms terms;
    grad::af2loss::violationLoss(T, pos14.data(), 1.0, dx.data(), terms);

    if (!std::isfinite(terms.bondCN) || !std::isfinite(terms.angleCACN) ||
        !std::isfinite(terms.angleCNCA) || !std::isfinite(terms.violation)) {
      std::fprintf(stderr, "FAIL non-finite terms (bad=%g): bondCN=%g violation=%g\n",
                   bad, terms.bondCN, terms.violation);
      return 1;
    }
    for (int k = 0; k < 14 * 3; ++k) {
      if (!std::isfinite(dx[42 + k])) {
        std::fprintf(stderr, "FAIL residue 1 dx[%d]=%g poisoned by masked residue 0 (bad=%g)\n",
                     k, dx[42 + k], bad);
        return 1;
      }
    }
  }

  std::printf("PASS af2loss_violation_mask_test\n");
  return 0;
}
