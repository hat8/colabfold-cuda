// Standalone CPU regression for empty-row bounds and zero-grain guards in matrixjson.cuh.
#include "src/matrixjson.cuh"
#include <cstdio>
#include <string>
#include <vector>

static int expectEq(const char* label, const std::string& got, const std::string& want) {
  if (got == want) return 0;
  std::fprintf(stderr, "FAIL %s: got %s, want %s\n", label, got.c_str(), want.c_str());
  return 1;
}

int main() {
  int failures = 0;

  // 1. appendRow with n=0 and n=-1 must not compute out - 2 before buf.
  {
    std::string s = "[";
    matrixjson::appendRow(s, nullptr, 0);
    s += "]";
    failures += expectEq("appendRow n=0", s, "[]");

    std::string sNeg = "[";
    matrixjson::appendRow(sNeg, nullptr, -1);
    sNeg += "]";
    failures += expectEq("appendRow n=-1", sNeg, "[]");
  }

  // 2. appendRows with n=0 (and n=-1) and non-empty row range must emit clean empty rows.
  {
    std::string s;
    matrixjson::appendRows(s, nullptr, 0, 0, 2);
    failures += expectEq("appendRows n=0 [0,2)", s, "[],\n  []");

    std::string sSingle;
    matrixjson::appendRows(sSingle, nullptr, 0, 0, 1);
    failures += expectEq("appendRows n=0 [0,1)", sSingle, "[]");

    std::string sNeg;
    matrixjson::appendRows(sNeg, nullptr, -1, 0, 2);
    failures += expectEq("appendRows n=-1 [0,2)", sNeg, "[],\n  []");
  }

  // 3. hostThreads with grain=0 must return 1 instead of dividing by zero.
  {
    const int t0 = matrixjson::hostThreads(100, 0);
    if (t0 != 1) {
      std::fprintf(stderr, "FAIL hostThreads(100, 0): got %d, want 1\n", t0);
      ++failures;
    }
    const int tPos = matrixjson::hostThreads(100, 10);
    if (tPos < 1 || tPos > 8) {
      std::fprintf(stderr, "FAIL hostThreads(100, 10): out of [1,8], got %d\n", tPos);
      ++failures;
    }
  }

  // 4. renderParts with n=0 and n=-1 must return {"[]"} without overflow or empty-row UB.
  {
    const auto p0 = matrixjson::renderParts(nullptr, 0, 4);
    if (p0.size() != 1 || p0[0] != "[]") {
      std::fprintf(stderr, "FAIL renderParts(nullptr, 0, 4): unexpected output\n");
      ++failures;
    }
    const auto pNeg = matrixjson::renderParts(nullptr, -1, 4);
    if (pNeg.size() != 1 || pNeg[0] != "[]") {
      std::fprintf(stderr, "FAIL renderParts(nullptr, -1, 4): unexpected output\n");
      ++failures;
    }
  }

  // 5. Positive controls: exact formatting parity between appendRow, append, and renderParts.
  {
    const std::vector<float> mat = {
        0.0f, -0.0f, 1.25f,
        99.99f, -1.5f, 12.345f,
        0.125f, 0.375f, 42.0f,
    };
    std::string row0;
    matrixjson::appendRow(row0, mat.data(), 3);
    failures += expectEq("appendRow positive", row0, "0.00, -0.00, 1.25");

    std::string full;
    matrixjson::append(full, mat, 3);
    const std::string wantFull =
        "[[0.00, -0.00, 1.25],\n  [99.99, -1.50, 12.35],\n  [0.12, 0.38, 42.00]]";
    failures += expectEq("append positive", full, wantFull);

    const auto parts = matrixjson::renderParts(mat.data(), 3, 2);
    std::string joined;
    for (const auto& p : parts) joined += p;
    failures += expectEq("renderParts positive parity", joined, full);
  }

  if (failures) return 1;
  std::puts("PASS matrixjson_bounds_test");
  return 0;
}
