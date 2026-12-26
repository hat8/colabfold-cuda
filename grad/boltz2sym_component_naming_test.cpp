// CPU regression for file-chain identity and post-swap component lookup in b2::symmetryTruth.
#include "boltz2sym.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static bool near(const std::vector<double>& a, const std::vector<double>& b, double tol = 1e-12) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::fabs(a[i] - b[i]) > tol) return false;
  return true;
}

static void setAtom(of3::PermInput& P, int t, int s, const char* nm, double x, double y, double z, double g = 1.0) {
  const size_t slot = (size_t)t * P.dense + s;
  P.name[slot] = nm;
  P.xt[slot * 3 + 0] = x;
  P.xt[slot * 3 + 1] = y;
  P.xt[slot * 3 + 2] = z;
  P.gm[slot] = g;
}

static void setPred(std::vector<double>& xp, int D, int k, int s, double x, double y, double z) {
  const size_t slot = (size_t)k * D + s;
  xp[slot * 3 + 0] = x;
  xp[slot * 3 + 1] = y;
  xp[slot * 3 + 2] = z;
}

int main() {
  int failures = 0;

  // 1. Two file-chain components moved onto the same feature chain (asym=4, ri=7) with keyAsym {11, 22}.
  // Only {22, 7} allows A/B swap. Both must remain distinct and look up perms by keyAsym.
  {
    of3::PermInput P;
    P.n = 3; P.dense = 3;
    P.ent = {0, 1, 1};
    P.sym = {0, 0, 0};
    P.asym = {1, 4, 4};
    P.keyAsym = {1, 11, 22};
    P.molTok = {0, 0, 1};
    P.ri = {1, 7, 7};
    P.ligand = {0, 1, 1};
    P.centre = {0, 3, 6};
    P.name.assign((size_t)P.n * P.dense, "");
    P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
    P.gm.assign((size_t)P.n * P.dense, 0.0);

    // Anchor token at origin so distances distinguish A and B clearly.
    setAtom(P, 0, 0, "O", 0, 0, 0);
    // Component (11, 7): C at (2,0,0), A at (3,0,0), B at (6,0,0).
    setAtom(P, 1, 0, "C", 2, 0, 0);
    setAtom(P, 1, 1, "A", 3, 0, 0);
    setAtom(P, 1, 2, "B", 6, 0, 0);
    // Component (22, 7): C at (8,0,0), A at (9,0,0), B at (12,0,0).
    setAtom(P, 2, 0, "C", 8, 0, 0);
    setAtom(P, 2, 1, "A", 9, 0, 0);
    setAtom(P, 2, 2, "B", 12, 0, 0);

    P.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};

    // Prediction swaps A/B on both components; only (22, 7) is permitted to swap.
    const std::vector<int> keep = {0, 1, 2};
    std::vector<double> xp((size_t)keep.size() * P.dense * 3, 0.0);
    setPred(xp, P.dense, 0, 0, 0, 0, 0);
    setPred(xp, P.dense, 1, 0, 2, 0, 0);
    setPred(xp, P.dense, 1, 1, 6, 0, 0);
    setPred(xp, P.dense, 1, 2, 3, 0, 0);
    setPred(xp, P.dense, 2, 0, 8, 0, 0);
    setPred(xp, P.dense, 2, 1, 12, 0, 0);
    setPred(xp, P.dense, 2, 2, 9, 0, 0);

    std::mt19937_64 gen(7);
    std::vector<double> xt, gm;
    const auto rep = b2::symmetryTruth(P, keep, xp, {"ALA", "", ""}, gen, xt, gm);

    std::vector<double> want = P.xt;
    // Component (22, 7) (token 2) swaps slots 1 and 2; component (11, 7) (token 1) stays unchanged.
    for (int q = 0; q < 3; ++q) {
      want[(2 * P.dense + 1) * 3 + q] = P.xt[(2 * P.dense + 2) * 3 + q];
      want[(2 * P.dense + 2) * 3 + q] = P.xt[(2 * P.dense + 1) * 3 + q];
    }
    if (!near(xt, want) || gm != P.gm || rep.atomSwaps != 1) {
      std::fprintf(stderr, "FAIL distinct keyAsym components: atomSwaps=%d (want 1)\n", rep.atomSwaps);
      ++failures;
    }
  }

  // 2. Chain swap between two copies of entity 1 (asym=4/keyAsym=11 and asym=5/keyAsym=22).
  // Only the matched truth copy (22, 7) has an A/B swap in P.perms.
  // Run both with keyAsym populated and with keyAsym empty (asym=11, 22).
  for (bool useKeyAsym : {true, false}) {
    of3::PermInput P;
    P.n = 3; P.dense = 3;
    P.ent = {0, 1, 1};
    P.sym = {0, 0, 1};
    P.asym = useKeyAsym ? std::vector<int>{1, 4, 5} : std::vector<int>{1, 11, 22};
    if (useKeyAsym) P.keyAsym = {1, 11, 22};
    P.molTok = {0, 0, 0};
    P.ri = {1, 7, 7};
    P.ligand = {0, 1, 1};
    P.centre = {0, 3, 6};
    P.name.assign((size_t)P.n * P.dense, "");
    P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
    P.gm.assign((size_t)P.n * P.dense, 0.0);

    // Anchor at origin; chain copy 0 near (2,0,0), copy 1 near (8,0,0).
    setAtom(P, 0, 0, "O", 0, 0, 0);
    setAtom(P, 1, 0, "C", 2, 0, 0);
    setAtom(P, 1, 1, "A", 3, 0, 0);
    setAtom(P, 1, 2, "B", 6, 0, 0);
    setAtom(P, 2, 0, "C", 8, 0, 0);
    setAtom(P, 2, 1, "A", 9, 0, 0);
    setAtom(P, 2, 2, "B", 12, 0, 0);
    P.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};

    // Prediction swaps the two chain copies AND swaps A/B on both predicted copies.
    const std::vector<int> keep = {0, 1, 2};
    std::vector<double> xp((size_t)keep.size() * P.dense * 3, 0.0);
    setPred(xp, P.dense, 0, 0, 0, 0, 0);
    // Predicted token 1 matches truth token 2 (22, 7) with A/B swapped.
    setPred(xp, P.dense, 1, 0, 8, 0, 0);
    setPred(xp, P.dense, 1, 1, 12, 0, 0);
    setPred(xp, P.dense, 1, 2, 9, 0, 0);
    // Predicted token 2 matches truth token 1 (11, 7) with A/B swapped (must NOT swap!).
    setPred(xp, P.dense, 2, 0, 2, 0, 0);
    setPred(xp, P.dense, 2, 1, 6, 0, 0);
    setPred(xp, P.dense, 2, 2, 3, 0, 0);

    std::mt19937_64 gen(7);
    std::vector<double> xt, gm;
    const auto rep = b2::symmetryTruth(P, keep, xp, {"ALA", "", ""}, gen, xt, gm);

    // Expected: token 1 gets truth token 2 with A/B swapped -> (8, 12, 9);
    // token 2 gets truth token 1 without atom swap -> (2, 3, 6).
    std::vector<double> want((size_t)keep.size() * P.dense * 3, 0.0);
    setPred(want, P.dense, 0, 0, 0, 0, 0);
    setPred(want, P.dense, 1, 0, 8, 0, 0);
    setPred(want, P.dense, 1, 1, 12, 0, 0);
    setPred(want, P.dense, 1, 2, 9, 0, 0);
    setPred(want, P.dense, 2, 0, 2, 0, 0);
    setPred(want, P.dense, 2, 1, 3, 0, 0);
    setPred(want, P.dense, 2, 2, 6, 0, 0);

    if (!near(xt, want) || gm != P.gm || rep.atomSwaps != 1) {
      std::fprintf(stderr, "FAIL post-swap lookup (useKeyAsym=%d): atomSwaps=%d (want 1)\n",
                   (int)useKeyAsym, rep.atomSwaps);
      ++failures;
    }
  }

  if (failures) return 1;
  std::puts("PASS boltz2sym_component_naming_test");
  return 0;
}
