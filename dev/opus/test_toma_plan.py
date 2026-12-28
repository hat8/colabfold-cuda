#!/usr/bin/env python3
"""Verify ToMA keepEnds endpoint preservation and global plan invariants against af3/src/diffusion.cuh."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def extract_loop(src):
    start = "  std::vector<int> h_m0, h_m1, h_tok2m(n, -1);"
    end = "  if (nm <= 0"
    if start not in src:
        raise SystemExit(f"Missing expected start anchor in af3/src/diffusion.cuh: {start!r}")
    a = src.index(start)
    if end not in src[a:]:
        raise SystemExit(f"Missing expected end anchor in af3/src/diffusion.cuh: {end!r}")
    b = src.index(end, a)
    return src[a:b]


TEST_HARNESS = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Res {
  int nm = 0, pairs = 0, singles = 0;
  std::vector<int> m0, m1, tok2m;
};

static Res runPlan(const std::vector<int>& chains, const std::vector<bool>& prot, int keepEnds, bool nullAsym = false) {
  const int n = (int)chains.size();
  const int* asymId = nullAsym ? nullptr : chains.data();
  auto isStdProt = [&](int idx) { return prot[idx]; };
__LOOP__
  return Res{nm, pairs, singles, std::move(h_m0), std::move(h_m1), std::move(h_tok2m)};
}

static int failed = 0;
static void check(bool ok, const char* msg) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); ++failed; }
}

static void checkInvariants(const Res& r, int n, const char* tag) {
  check(r.nm == (int)r.m0.size() && r.nm == (int)r.m1.size(), tag);
  check(r.nm == r.pairs + r.singles, tag);
  check((int)r.tok2m.size() == n, tag);
  std::vector<int> hits(n, 0);
  int seenMerged = 0, seenSingles = 0, covered = 0;
  for (int m = 0; m < r.nm; ++m) {
    check(r.m0[m] >= 0 && r.m0[m] < n, tag);
    if (r.m1[m] == -1) {
      if (r.m0[m] >= 0 && r.m0[m] < n) {
        ++hits[r.m0[m]];
        check(r.tok2m[r.m0[m]] == m, tag);
        ++covered;
      }
      ++seenSingles;
    } else {
      check(r.m1[m] > r.m0[m] && r.m1[m] < n, tag);
      if (r.m0[m] >= 0 && r.m1[m] > r.m0[m] && r.m1[m] < n) {
        for (int q = r.m0[m]; q <= r.m1[m]; ++q) {
          ++hits[q];
          check(r.tok2m[q] == m, tag);
          ++covered;
        }
      }
      ++seenMerged;
    }
  }
  check(seenMerged == r.pairs && seenSingles == r.singles && covered == n, tag);
  for (int i = 0; i < n; ++i) {
    check(r.tok2m[i] >= 0 && r.tok2m[i] < r.nm && hits[i] == 1, tag);
  }
}

int main() {
  const int grp = std::getenv("AF3_TOMA_GROUP") ? std::clamp(std::atoi(std::getenv("AF3_TOMA_GROUP")), 2, 8) : 4;
  {
    std::vector<int> ch(256, 0); std::vector<bool> pr(256, true);
    auto r = runPlan(ch, pr, 1);
    checkInvariants(r, 256, "inv single-256");
    if (grp == 4) {
      check(r.pairs == 64 && r.singles == 2 && r.nm == 66, "single 256-res chain counts (grp=4)");
    } else if (grp == 2) {
      check(r.pairs == 127 && r.singles == 2 && r.nm == 129, "single 256-res chain counts (grp=2)");
    }
    check(r.m1[r.tok2m[0]] == -1 && r.m1[r.tok2m[255]] == -1, "single 256-res termini preserved");
  }
  {
    std::vector<int> ch(256, 0); ch[255] = 1; std::vector<bool> pr(256, true);
    auto r = runPlan(ch, pr, 1);
    checkInvariants(r, 256, "inv 255+1");
    check(r.m1[r.tok2m[0]] == -1 && r.m1[r.tok2m[254]] == -1 && r.m1[r.tok2m[255]] == -1, "1-res chain singleton");
  }
  {
    std::vector<int> ch(256, 0); ch[254] = ch[255] = 1; std::vector<bool> pr(256, true);
    auto r = runPlan(ch, pr, 1);
    checkInvariants(r, 256, "inv 254+2");
    check(r.m1[r.tok2m[254]] == -1 && r.m1[r.tok2m[255]] == -1, "2-res chain termini preserved");
  }
  {
    std::vector<int> ch(257, 0); ch[254] = ch[255] = ch[256] = 1; std::vector<bool> pr(257, true);
    auto r = runPlan(ch, pr, 1);
    checkInvariants(r, 257, "inv 254+3");
    check(r.m1[r.tok2m[254]] == -1 && r.m1[r.tok2m[255]] == -1 && r.m1[r.tok2m[256]] == -1,
          "3-res chain termini preserved");
  }
  {
    std::vector<int> ch(258, 0); for (int k = 254; k < 258; ++k) ch[k] = 1;
    std::vector<bool> pr(258, true);
    auto r = runPlan(ch, pr, 1);
    checkInvariants(r, 258, "inv 254+4");
    check(r.m1[r.tok2m[254]] == -1 && r.m1[r.tok2m[257]] == -1, "4-res chain termini preserved");
    check(r.tok2m[255] == r.tok2m[256] && r.m1[r.tok2m[255]] == 256, "4-res chain interior paired");
  }
  {
    std::vector<int> ch(259, 0); for (int k = 254; k < 259; ++k) ch[k] = 1;
    std::vector<bool> pr(259, true);
    auto r = runPlan(ch, pr, 1);
    checkInvariants(r, 259, "inv 254+5");
    check(r.m1[r.tok2m[254]] == -1 && r.m1[r.tok2m[258]] == -1, "5-res chain termini preserved");
    check(r.tok2m[255] == r.tok2m[256] && r.m1[r.tok2m[255]] == 256 && r.m1[r.tok2m[257]] == -1,
          "5-res chain interior");
  }
  {
    std::vector<int> ch(256, 0); ch[254] = ch[255] = 1; std::vector<bool> pr(256, true);
    auto r = runPlan(ch, pr, 0);
    checkInvariants(r, 256, "inv keepEnds0-2");
    check(r.tok2m[254] == r.tok2m[255] && r.m1[r.tok2m[254]] == 255, "keepEnds=0 2-res paired indices");
  }
  {
    std::vector<int> ch(257, 0); ch[254] = ch[255] = ch[256] = 1; std::vector<bool> pr(257, true);
    auto r = runPlan(ch, pr, 0);
    checkInvariants(r, 257, "inv keepEnds0-3");
    check(r.tok2m[254] == r.tok2m[255] && r.m1[r.tok2m[256]] == -1, "keepEnds=0 3-res indices");
  }
  {
    std::vector<int> ch(257, 0); std::vector<bool> pr(257, true); pr[254] = false;
    for (bool nullAsym : {false, true}) {
      auto r = runPlan(ch, pr, 1, nullAsym);
      checkInvariants(r, 257, nullAsym ? "inv ligand-nullAsym" : "inv ligand");
      check(r.m1[r.tok2m[254]] == -1, "ligand singleton");
      check(r.m1[r.tok2m[255]] == -1 && r.m1[r.tok2m[256]] == -1, "2-res fragment after ligand preserved");
    }
  }
  if (failed) {
    std::printf("FAILED (%d) [grp=%d]\n", failed, grp);
    return 1;
  }
  std::printf("PASS all 9 ToMA keepEnds & invariant cases [grp=%d]\n", grp);
  return 0;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Read af3/src/diffusion.cuh from a local git revision")
    args = parser.parse_args()
    rel = "af3/src/diffusion.cuh"
    src = (
        subprocess.check_output(["git", "-C", str(ROOT), "show", args.revision + ":" + rel], universal_newlines=True)
        if args.revision else (ROOT / rel).read_text()
    )
    code = TEST_HARNESS.replace("__LOOP__", extract_loop(src))
    with tempfile.TemporaryDirectory(prefix=".toma-plan-", dir=ROOT) as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / "test"
        cpp.write_text(code)
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic", str(cpp), "-o", str(exe)], check=True)
        rc = 0
        for grp in (None, "2"):
            env = {k: v for k, v in os.environ.items() if k != "AF3_TOMA_GROUP"}
            if grp is not None:
                env["AF3_TOMA_GROUP"] = grp
            rc |= subprocess.run([str(exe)], env=env).returncode
        return 1 if rc else 0


if __name__ == "__main__":
    raise SystemExit(main())
