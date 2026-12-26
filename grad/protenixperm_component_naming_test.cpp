// CPU regression for file-chain identity, post-swap lookup, and bijective atom namings in pxperm::permuteTruth.
#include "protenixperm.h"
#include <cmath>
#include <cstdio>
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

// Four non-coplanar anchor tokens on asym=1, entity=0 to lock Kabsch alignment to identity.
static void addAnchor(of3::PermInput& P, std::vector<double>& xp, int baseTok) {
  const double pts[4][3] = {{0, 0, 0}, {5, 0, 0}, {0, 5, 0}, {0, 0, 5}};
  for (int i = 0; i < 4; ++i) {
    const int t = baseTok + i;
    P.ent[t] = 0; P.sym[t] = 0; P.asym[t] = 1;
    if (!P.keyAsym.empty()) P.keyAsym[t] = 1;
    P.molTok[t] = i; P.ri[t] = i + 1; P.ligand[t] = 0;
    P.centre[t] = t * P.dense;
    setAtom(P, t, 0, "CA", pts[i][0], pts[i][1], pts[i][2]);
    setPred(xp, P.dense, t, 0, pts[i][0], pts[i][1], pts[i][2]);
  }
}

int main() {
  int failures = 0;

  // 1. Unbonded keyAsym separation and lookup: two components share asym=4 and ri=7,
  // but have distinct keyAsym {11, 22}. P.bonds is empty.
  {
    of3::PermInput P;
    P.n = 6; P.dense = 3;
    P.ent = {0, 0, 0, 0, 1, 1};
    P.sym = {0, 0, 0, 0, 0, 0};
    P.asym = {1, 1, 1, 1, 4, 4};
    P.keyAsym = {1, 1, 1, 1, 11, 22};
    P.molTok = {0, 1, 2, 3, 0, 1};
    P.ri = {1, 2, 3, 4, 7, 7};
    P.ligand = {0, 0, 0, 0, 1, 1};
    P.centre = {0, 3, 6, 9, 12, 15};
    P.name.assign((size_t)P.n * P.dense, "");
    P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
    P.gm.assign((size_t)P.n * P.dense, 0.0);
    std::vector<double> xp((size_t)P.n * P.dense * 3, 0.0);
    addAnchor(P, xp, 0);

    setAtom(P, 4, 0, "C", 10, 0, 0);
    setAtom(P, 4, 1, "A", 11, 0, 0);
    setAtom(P, 4, 2, "B", 10, 4, 0);
    setAtom(P, 5, 0, "C", 30, 0, 0);
    setAtom(P, 5, 1, "A", 31, 0, 0);
    setAtom(P, 5, 2, "B", 30, 4, 0);

    // Swap A/B in prediction on both tokens; only (22, 7) has perms.
    setPred(xp, P.dense, 4, 0, 10, 0, 0);
    setPred(xp, P.dense, 4, 1, 10, 4, 0);
    setPred(xp, P.dense, 4, 2, 11, 0, 0);
    setPred(xp, P.dense, 5, 0, 30, 0, 0);
    setPred(xp, P.dense, 5, 1, 30, 4, 0);
    setPred(xp, P.dense, 5, 2, 31, 0, 0);
    P.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};

    std::vector<double> xt, gm;
    const auto R = pxperm::permuteTruth(P, {0, 1, 2, 3, 4, 5}, xp, xt, gm, [](int) { return 0; }, false);
    std::vector<double> want = P.xt;
    for (int q = 0; q < 3; ++q) {
      want[(5 * P.dense + 1) * 3 + q] = P.xt[(5 * P.dense + 2) * 3 + q];
      want[(5 * P.dense + 2) * 3 + q] = P.xt[(5 * P.dense + 1) * 3 + q];
    }
    if (!near(xt, want) || gm != P.gm || R.residuesPermuted != 1) {
      std::fprintf(stderr, "FAIL unbonded keyAsym: permuted=%d (want 1)\n", R.residuesPermuted);
      ++failures;
    }
  }

  // 2. Post-swap P.perms lookup: chain permutation swaps copy 0 (keyAsym=11) <-> copy 1 (keyAsym=22).
  // Only matched truth copy (22, 7) allows A/B swap. Run with keyAsym set and with keyAsym empty.
  for (bool useKeyAsym : {true, false}) {
    of3::PermInput P;
    P.n = 6; P.dense = 3;
    P.ent = {0, 0, 0, 0, 1, 1};
    P.sym = {0, 0, 0, 0, 0, 1};
    P.asym = useKeyAsym ? std::vector<int>{1, 1, 1, 1, 4, 5} : std::vector<int>{1, 1, 1, 1, 11, 22};
    if (useKeyAsym) P.keyAsym = {1, 1, 1, 1, 11, 22};
    P.molTok = {0, 1, 2, 3, 0, 0};
    P.ri = {1, 2, 3, 4, 7, 7};
    P.ligand = {0, 0, 0, 0, 1, 1};
    P.centre = {0, 3, 6, 9, 12, 15};
    P.name.assign((size_t)P.n * P.dense, "");
    P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
    P.gm.assign((size_t)P.n * P.dense, 0.0);
    std::vector<double> xp((size_t)P.n * P.dense * 3, 0.0);
    addAnchor(P, xp, 0);

    // Truth copy 0 (11, 7) near x=10; truth copy 1 (22, 7) near x=30.
    setAtom(P, 4, 0, "C", 10, 0, 0);
    setAtom(P, 4, 1, "A", 11, 0, 0);
    setAtom(P, 4, 2, "B", 10, 4, 0);
    setAtom(P, 5, 0, "C", 30, 0, 0);
    setAtom(P, 5, 1, "A", 31, 0, 0);
    setAtom(P, 5, 2, "B", 30, 4, 0);
    P.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};

    // Predicted copy 0 sits at truth copy 1 (x=30) with A/B swapped;
    // predicted copy 1 sits at truth copy 0 (x=10) with A/B swapped.
    setPred(xp, P.dense, 4, 0, 30, 0, 0);
    setPred(xp, P.dense, 4, 1, 30, 4, 0);
    setPred(xp, P.dense, 4, 2, 31, 0, 0);
    setPred(xp, P.dense, 5, 0, 10, 0, 0);
    setPred(xp, P.dense, 5, 1, 10, 4, 0);
    setPred(xp, P.dense, 5, 2, 11, 0, 0);

    std::vector<double> xt, gm;
    const auto R = pxperm::permuteTruth(P, {0, 1, 2, 3, 4, 5}, xp, xt, gm, [](int) { return 0; }, false);
    std::vector<double> want = xp;
    // Predicted token 4 matched (22, 7) -> swaps A/B (matches xp);
    // predicted token 5 matched (11, 7) -> must keep unswapped A=(11,0,0), B=(10,4,0).
    setPred(want, P.dense, 5, 1, 11, 0, 0);
    setPred(want, P.dense, 5, 2, 10, 4, 0);

    if (!R.permuted || !near(xt, want) || gm != P.gm || R.residuesPermuted != 1) {
      std::fprintf(stderr, "FAIL post-swap lookup (useKeyAsym=%d): chainPerm=%d atomPerm=%d\n",
                   (int)useKeyAsym, (int)R.permuted, R.residuesPermuted);
      ++failures;
    }
  }

  // 3. Full-row bijectivity on P.perms rows before projecting onto crop slots.
  // Component has 4 atomized tokens (A, B, C, D); crop keeps anchor (0..3) and {A, B, C} (4..6), dropping D (7).
  {
    auto runRowCheck = [&](const char* label, const std::vector<std::vector<std::string>>& rows, bool expectSwap) {
      of3::PermInput P;
      P.n = 8; P.dense = 1;
      P.ent = {0, 0, 0, 0, 1, 1, 1, 1};
      P.sym = {0, 0, 0, 0, 0, 0, 0, 0};
      P.asym = {1, 1, 1, 1, 4, 4, 4, 4};
      P.molTok = {0, 1, 2, 3, 0, 1, 2, 3};
      P.ri = {1, 2, 3, 4, 7, 7, 7, 7};
      P.ligand = {0, 0, 0, 0, 1, 1, 1, 1};
      P.centre = {0, 1, 2, 3, 4, 5, 6, 7};
      P.name.assign((size_t)P.n, "");
      P.xt.assign((size_t)P.n * 3, 0.0);
      P.gm.assign((size_t)P.n, 0.0);
      std::vector<double> xpFull((size_t)P.n * 3, 0.0);
      addAnchor(P, xpFull, 0);

      setAtom(P, 4, 0, "A", 10, 0, 0);
      setAtom(P, 5, 0, "B", 10, 4, 0);
      setAtom(P, 6, 0, "C", 13, 0, 0);
      setAtom(P, 7, 0, "D", 13, 4, 0);

      // Crop drops D (token 7); prediction swaps A and B.
      const std::vector<int> keep = {0, 1, 2, 3, 4, 5, 6};
      std::vector<double> xp(xpFull.begin(), xpFull.begin() + 7 * 3);
      setPred(xp, 1, 4, 0, 10, 4, 0);
      setPred(xp, 1, 5, 0, 10, 0, 0);
      setPred(xp, 1, 6, 0, 13, 0, 0);
      P.perms[{4, 7}] = rows;

      std::vector<double> xt, gm;
      const auto R = pxperm::permuteTruth(P, keep, xp, xt, gm, [](int) { return 0; }, false);
      std::vector<double> want(P.xt.begin(), P.xt.begin() + 7 * 3);
      if (expectSwap) {
        setPred(want, 1, 4, 0, 10, 4, 0);
        setPred(want, 1, 5, 0, 10, 0, 0);
      }
      const std::vector<double> wantGm(7, 1.0);
      if (!near(xt, want) || gm != wantGm || R.residuesPermuted != (expectSwap ? 1 : 0)) {
        std::fprintf(stderr, "FAIL %s: residuesPermuted=%d (want %d)\n",
                     label, R.residuesPermuted, expectSwap ? 1 : 0);
        ++failures;
      }
    };

    runRowCheck("duplicate in base", {{"A", "B", "C", "A"}, {"B", "A", "C", "A"}}, false);
    runRowCheck("duplicate outside crop", {{"A", "B", "C", "D"}, {"B", "A", "C", "A"}}, false);
    runRowCheck("foreign name outside crop", {{"A", "B", "C", "D"}, {"B", "A", "C", "X"}}, false);
    runRowCheck("duplicate inside crop", {{"A", "B", "C", "D"}, {"B", "B", "C", "D"}}, false);
    runRowCheck("later valid row", {{"A", "B", "C", "D"}, {"B", "A", "C", "A"}, {"B", "A", "C", "X"}, {"B", "A", "C", "D"}}, true);
    runRowCheck("valid cropped swap", {{"A", "B", "C", "D"}, {"B", "A", "C", "D"}}, true);
  }

  if (failures) return 1;
  std::puts("PASS protenixperm_component_naming_test");
  return 0;
}
