#!/usr/bin/env python3
"""CPU regression for the verbatim ToMA bias kernel and launch dispatch; no CUDA tools or GPU.

Run with --revision f4c2ff96 to reproduce the pre-fix failures for bmode=0 and bmode=2.
When f4c2ff96 is present in git history, default/LSE and fallback modes (1, -1, 7) are
additionally checked bit-for-bit against that baseline. Float-backed half shims retain the
pre-conversion float bits, and do not validate CUDA codegen or performance.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).parent.parent.parent
SOURCE = "af3/src/diffusion.cuh"
BASELINE = "f4c2ff96"
REVISION = None


def source_at(revision, allow_missing=False):
    if revision is None:
        return (ROOT / SOURCE).read_text()
    res = subprocess.run(
        ["git", "show", f"{revision}:{SOURCE}"], cwd=ROOT,
        capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        if allow_missing:
            return None
        raise RuntimeError(res.stderr.strip() or f"git show {revision}:{SOURCE} failed")
    return res.stdout


def braced_end(text, start):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unterminated production kernel")


def extract_kernel(source):
    match = re.search(
        r"(?:template <int BMODE>\n)?"
        r"__global__ void __launch_bounds__\(256\)\n"
        r"tomaPoolBias24K\(", source)
    if match is None:
        raise ValueError("production tomaPoolBias24K not found")
    end = braced_end(source, source.index("{", match.end()))
    return source[match.start():end]


def extract_dispatch_selector(source, is_templated):
    """Extract the real prepareToma() launch ladder and convert it to a C++ selector."""
    anchor = "for (int k = 0; k < nb; ++k) { bp.src[k] = tc.biasHalf[b0 + k]; bp.dst[k] = tp.biasHalf[b0 + k]; }"
    pos = source.index(anchor)
    block = source[pos + len(anchor):source.index("\n  }", pos)]
    if not is_templated:
        if "tomaPoolBias24K<<<" not in block:
            raise ValueError("non-templated tomaPoolBias24K launch not found")
        return "return candidate::tomaPoolBias24K;"
    # Replace exact production <<<...>>>(...) launches with returns of the instantiated kernel.
    launches = []
    def repl(m):
        arg = m.group(1)
        launches.append(arg)
        return f"return candidate::tomaPoolBias24K<{arg}>;"
    body = re.sub(
        r"tomaPoolBias24K<(-?\d+)><<<[^;]+;",
        repl,
        block,
    )
    if len(launches) != 3:
        raise ValueError(f"expected 3 templated launches in prepareToma(), found {launches}")
    return body


SHIMS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
using std::isfinite;
using half = float;
inline float __half2float(half x) { return x; }
inline half __float2half(float x) { return x; }
#define __global__
#define __launch_bounds__(x)
struct Dim { int x = 0, y = 0, z = 0; };
Dim blockIdx, threadIdx, blockDim;
struct TomaBiasPack24 { const half* src[24]; half* dst[24]; };
"""


HARNESS = r"""
using Kernel = void (*)(TomaBiasPack24, const int*, const int*, int, int, int, int, int);

std::uint32_t bits(float x) {
  std::uint32_t u;
  static_assert(sizeof u == sizeof x, "32-bit float required");
  std::memcpy(&u, &x, sizeof u);
  return u;
}

// Patterns 0..3 are finite binary16-exact values; patterns 4..7 exercise nonfinite lanes.
float input(int pattern, int b, int h, int i, int j) {
  const float inf = std::numeric_limits<float>::infinity();
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  if (pattern == 0) return 0.f;
  if (pattern == 1) return static_cast<float>((i * 3 + j * 5 + b + h) % 17 - 8);
  if (pattern == 2) {
    const std::uint32_t x = static_cast<std::uint32_t>(i * 4099 + j * 257 + b * 31 + h);
    return static_cast<float>((x * 1664525u + 1013904223u) % 1024) / 32.f - 16.f;
  }
  if (pattern == 3) {
    const float values[] = {65504.f, -65504.f, 0.00006103515625f, -0.f, 1.f, -1.f};
    return values[(i + j + b + h) % 6];
  }
  if (pattern == 4) return (i + b + h) % 2 ? -inf : inf;
  if (pattern == 5) {
    // Realistic masked key: one -inf inside multi-key groups, rest finite.
    return (j % 3 == 1) ? -inf : static_cast<float>((i + j) % 7 - 3);
  }
  if (pattern == 6) {
    // Mixed +inf and -inf within multi-key groups -> NaN in mean/shifted-mean modes.
    if (j % 3 == 0) return inf;
    if (j % 3 == 1) return -inf;
    return 1.f;
  }
  // Pattern 7: isolated NaN key inside groups -> NaN propagation.
  return (j % 4 == 2) ? qnan : static_cast<float>((i + j) % 5 - 2);
}

int run(const std::vector<int>& sizes, int pattern, int mode, bool compare_baseline) {
  std::vector<int> m0, m1;
  int n = 0;
  for (int size : sizes) {
    m0.push_back(n);
    m1.push_back(size == 1 ? -1 : n + size - 1);
    n += size;
  }
  const int nm = static_cast<int>(sizes.size()), heads = 2, batches = 24;
  const int src_stride = n + 7, dst_stride = nm + 5;
  const int output_count = heads * nm * dst_stride;
  std::vector<std::vector<half>> src(batches), dst(batches), ref(batches);
  TomaBiasPack24 bp{}, rp{};
  for (int b = 0; b < batches; ++b) {
    src[b].assign(heads * n * src_stride, 12345.f);
    dst[b].assign(output_count + 1, 12345.f);
    ref[b].assign(output_count + 1, 12345.f);
    for (int h = 0; h < heads; ++h)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          src[b][(h * n + i) * src_stride + j] = input(pattern, b, h, i, j);
    bp.src[b] = rp.src[b] = src[b].data();
    bp.dst[b] = dst[b].data();
    rp.dst[b] = ref[b].data();
  }
  const Kernel kernel = selected(mode);
  blockDim.x = 256;
  for (int b = 0; b < batches; ++b)
    for (int h = 0; h < heads; ++h)
      for (int mi = 0; mi < nm; ++mi) {
        blockIdx = {mi, h, b};
        for (int t = 0; t < blockDim.x; ++t) {
          threadIdx.x = t;
          kernel(bp, m0.data(), m1.data(), n, src_stride, nm, dst_stride, mode);
#if HAS_BASELINE
          if (compare_baseline)
            baseline::tomaPoolBias24K(rp, m0.data(), m1.data(), n, src_stride,
                                      nm, dst_stride, mode);
#endif
        }
      }
  for (int b = 0; b < batches; ++b) {
    if (dst[b].back() != 12345.f) {
      std::fprintf(stderr, "mode=%d pattern=%d batch=%d: end-of-buffer sentinel overwritten\n",
                   mode, pattern, b);
      return 1;
    }
    for (int h = 0; h < heads; ++h)
      for (int mi = 0; mi < nm; ++mi)
        for (int mj = 0; mj < dst_stride; ++mj) {
          const int offset = (h * nm + mi) * dst_stride + mj;
          const float got = dst[b][offset];
          if (compare_baseline) {
            if (bits(got) != bits(ref[b][offset])) {
              std::fprintf(stderr, "mode=%d pattern=%d: baseline bit mismatch\n", mode, pattern);
              return 1;
            }
            continue;
          }
          // Independent double-precision oracle handling finite, +/-Inf, and NaN classifications.
          double expected = 0.;
          if (mj < nm) {
            for (int i = m0[mi]; i < m0[mi] + sizes[mi]; ++i) {
              if (sizes[mj] == 1) {
                expected += static_cast<double>(input(pattern, b, h, i, m0[mj]));
              } else if (mode == 0 || mode == 2) {
                double sum = 0.;
                for (int j = m0[mj]; j < m0[mj] + sizes[mj]; ++j)
                  sum += static_cast<double>(input(pattern, b, h, i, j));
                const double avg = sum / sizes[mj];
                expected += (mode == 2) ? (avg + std::log2(static_cast<double>(sizes[mj]))) : avg;
              } else {
                double hi = -std::numeric_limits<double>::infinity();
                bool has_nan = false;
                for (int j = m0[mj]; j < m0[mj] + sizes[mj]; ++j) {
                  const double v = input(pattern, b, h, i, j);
                  if (std::isnan(v)) has_nan = true;
                  else hi = std::max(hi, v);
                }
                if (has_nan) {
                  expected += std::numeric_limits<double>::quiet_NaN();
                } else if (!std::isfinite(hi)) {
                  expected += hi;
                } else {
                  double row = 0.;
                  for (int j = m0[mj]; j < m0[mj] + sizes[mj]; ++j)
                    row += std::exp2(static_cast<double>(input(pattern, b, h, i, j)) - hi);
                  expected += hi + std::log2(row);
                }
              }
            }
            expected /= sizes[mi];
          }
          // For pattern 3 (extreme +/-65504 mixed with 2^-14), check finite/nonfinite
          // and float32-scaled tolerance (65504.f has ulp=1/256 > 2^-14 in FP32 accumulation).
          const double scale = (pattern == 3) ? 65504.0 : (1. + std::abs(expected));
          if (mj >= nm) {
            if (bits(got) != bits(0.f)) {
              std::fprintf(stderr, "mode=%d pattern=%d: non-zero padding %.9g\n", mode, pattern, got);
              return 1;
            }
            continue;
          }
          if (std::isnan(expected)) {
            if (!std::isnan(got)) {
              std::fprintf(stderr, "mode=%d pattern=%d q=%d k=%d: expected NaN, got %.9g\n",
                           mode, pattern, sizes[mi], sizes[mj], got);
              return 1;
            }
          } else if (std::isinf(expected)) {
            if (!std::isinf(got) || std::signbit(got) != std::signbit(expected)) {
              std::fprintf(stderr, "mode=%d pattern=%d q=%d k=%d: expected %sInf, got %.9g\n",
                           mode, pattern, sizes[mi], sizes[mj], std::signbit(expected) ? "-" : "+", got);
              return 1;
            }
          } else {
            if (!isfinite(got) || std::abs(got - expected) > 2.e-6 * scale) {
              std::fprintf(stderr, "mode=%d pattern=%d q=%d k=%d: got %.9g, expected %.9g\n",
                           mode, pattern, sizes[mi], sizes[mj], got, expected);
              return 1;
            }
          }
        }
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string test = argv[1];
  if (test == "zero3") return run({1, 3}, 0, 0, false);
  if (test == "zero4") return run({1, 4}, 0, 0, false);
  if (test == "nonuniform3") return run({1, 3}, 1, 0, false);
  if (test == "nonuniform4") return run({1, 4}, 1, 0, false);
  if (test == "mode2_4") return run({1, 4}, 1, 2, false);
  if (test == "skew00010") {
    // Explicit skewed finite row [0, 0, 0, 10] distinguishing mode 0 (2.5),
    // mode 2 (4.5), and mode 1 (10 + log2(1 + 3*2^-10) -> 10.0078125 in half).
    const int n = 5, nm = 2, src_stride = 5, dst_stride = 4;
    int m0[2] = {0, 1}, m1[2] = {-1, 4};
    half src[5] = {0.f, 0.f, 0.f, 0.f, 10.f};
    const double want[3] = {2.5, 10.0 + std::log2(1.0 + 3.0 * std::exp2(-10.0)), 4.5};
    for (int mode : {0, 1, 2}) {
      half dst[4] = {12345.f, 12345.f, 12345.f, 12345.f};
      TomaBiasPack24 bp{}; bp.src[0] = src; bp.dst[0] = dst;
      const Kernel kernel = selected(mode);
      blockDim.x = 256; blockIdx = {0, 0, 0};
      for (int t = 0; t < 256; ++t) {
        threadIdx.x = t;
        kernel(bp, m0, m1, n, src_stride, nm, dst_stride, mode);
      }
      if (std::abs(static_cast<double>(dst[1]) - want[mode]) > 2.e-6 * (1. + want[mode])) {
        std::fprintf(stderr, "skew00010 mode=%d: got %.9g, expected %.9g\n",
                     mode, dst[1], want[mode]);
        return 1;
      }
    }
    return 0;
  }
  const std::vector<int> mixed = {1, 2, 3, 4, 5, 6, 7, 8, 1, 4};
  if (test == "means" || test == "lse" || test == "shifted") {
    const int mode = test == "means" ? 0 : (test == "shifted" ? 2 : 1);
    for (int p = 0; p < 4; ++p)
      if (run(mixed, p, mode, false)) return 1;
    // More than 256 groups exercises the production thread-stride loop.
    std::vector<int> wide(259, 1);
    wide[0] = 3; wide[257] = 8;
    return run(wide, 2, mode, false);
  }
  if (test == "nonfinite") {
    for (int mode : {0, 2})
      for (int p : {4, 5, 6, 7})
        if (run(mixed, p, mode, false)) return 1;
    return 0;
  }
  if (test == "bits") {
    for (int mode : {1, -1, 7})
      for (int p = 0; p < 6; ++p)
        if (run(mixed, p, mode, true)) return 1;
    return run(mixed, 2, 1, false);
  }
  return 2;
}
"""


class TomaBmode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = source_at(REVISION)
        cls.production = extract_kernel(cls.source)
        cls.base_source = source_at(BASELINE, allow_missing=True)
        cls.baseline = extract_kernel(cls.base_source) if cls.base_source is not None else None
        cls.work = tempfile.TemporaryDirectory(prefix=".toma-bmode-", dir=ROOT, ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.work.cleanup)
        work = Path(cls.work.name)
        cls.binary = work / "test"
        selection = extract_dispatch_selector(cls.source, cls.production.startswith("template"))
        has_base = 1 if cls.baseline is not None else 0
        base_ns = f"namespace baseline {{\n{cls.baseline}\n}}\n" if has_base else ""
        cpp = (SHIMS
               + f"\n#define HAS_BASELINE {has_base}\n"
               + base_ns
               + "namespace candidate {\n" + cls.production + "\n}\n"
               + "auto selected(int bmode) {\n  (void)bmode;\n" + selection + "\n}\n"
               + HARNESS)
        (work / "test.cpp").write_text(cpp)
        result = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
             "test.cpp", "-o", "test"], cwd=work,
            env=dict(os.environ, TMPDIR=str(work)),
            capture_output=True, text=True, timeout=60)
        if result.returncode or result.stdout or result.stderr:
            raise AssertionError("compilation must succeed without diagnostics:\n"
                                 + result.stdout + result.stderr)

    def run_case(self, case):
        result = subprocess.run([str(self.binary), case], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_zero_three_keys(self):
        self.run_case("zero3")

    def test_zero_four_keys(self):
        self.run_case("zero4")

    def test_nonuniform_three_keys(self):
        self.run_case("nonuniform3")

    def test_nonuniform_four_keys(self):
        self.run_case("nonuniform4")

    def test_means_all_group_sizes(self):
        self.run_case("means")

    def test_lse_all_group_sizes(self):
        self.run_case("lse")

    def test_shifted_mean_all_group_sizes(self):
        self.run_case("mode2_4")
        self.run_case("shifted")

    def test_skewed_row_distinguishes_all_three_modes(self):
        self.run_case("skew00010")

    def test_nonfinite_mean_and_shifted_modes(self):
        self.run_case("nonfinite")

    def test_lse_modes_bit_exact(self):
        if self.baseline is None:
            self.skipTest(f"baseline commit {BASELINE} not present in this checkout")
        self.run_case("bits")

    def test_default_arithmetic_unchanged(self):
        if self.baseline is None:
            self.skipTest(f"baseline commit {BASELINE} not present in this checkout")
        # After discarding the compile-time mean/shifted branch, the default kernel
        # must be literally the baseline: no extra runtime branch or arithmetic.
        candidate = self.production
        if candidate.startswith("template"):
            candidate = candidate.split("\n", 1)[1]
            start = candidate.index("        if constexpr (BMODE == 0 || BMODE == 2) {")
            end = braced_end(candidate, candidate.index("{", start))
            candidate = candidate[:start] + candidate[end + 1:]
        self.assertEqual(candidate, self.baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Read production source from a git revision")
    args, remaining = parser.parse_known_args()
    REVISION = args.revision
    unittest.main(argv=["test_toma_bmode.py", *remaining])
