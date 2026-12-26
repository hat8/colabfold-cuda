#pragma once
#include <charconv>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// The confidence files use fixed two-place decimals. Store the separator
// with each field so every common value needs one seven-byte copy.
namespace matrixjson {
struct Fields {
  char text[10000][8]{};
  Fields() {
    for (int i = 0; i < 10000; ++i) {
      auto p = text[i];
      p[0] = '0' + i / 1000; p[1] = '0' + i / 100 % 10; p[2] = '.';
      p[3] = '0' + i / 10 % 10; p[4] = '0' + i % 10; p[5] = ','; p[6] = ' ';
    }
  }
};

// one row's values, ", "-separated (no brackets)
inline void appendRow(std::string& json, const float* row, int n) {
  if (n <= 0) return;
  static const Fields fields;
  char buf[8192];
  char* out = buf;
  for (int k = 0; k < n; ++k) {
    if (out - buf > (int)sizeof(buf) - 66) { json.append(buf, out); out = buf; }
    float v = row[k];
    if (v >= 0 && v < 99.99f && !std::signbit(v)) {
      // Scaling binary32 by 100 is exact in binary64. Round half to
      // even as in to_chars, including exactly representable ties.
      double x = (double)v * 100;
      unsigned q = (unsigned)(x + 0.5);
      q -= (q - x == 0.5) & (q & 1);
      unsigned skip = q < 1000;
      std::memcpy(out, fields.text[q] + skip, 7);
      out += 7 - skip;
    } else {
      out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
      *out++ = ','; *out++ = ' ';
    }
  }
  if (out - buf >= 2) json.append(buf, out - 2);
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
inline void appendRows(std::string& json, const float* values, int n, int i0, int i1) {
  static const Fields fields;
  char buf[8192];
  for (int i = i0; i < i1; ++i) {
    json += i ? ",\n  [" : "[";
    char* out = buf;
    for (int k = 0; k < n; ++k) {
      if (out - buf > (int)sizeof(buf) - 66) { json.append(buf, out); out = buf; }
      float v = values[(size_t)i * n + k];
      if (v >= 0 && v < 99.99f && !std::signbit(v)) {
        // Scaling binary32 by 100 is exact in binary64. Round half to
        // even as in to_chars, including exactly representable ties.
        double x = (double)v * 100;
        unsigned q = (unsigned)(x + 0.5);
        q -= (q - x == 0.5) & (q & 1);
        unsigned skip = q < 1000;
        std::memcpy(out, fields.text[q] + skip, 7);
        out += 7 - skip;
      } else {
        out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
        *out++ = ','; *out++ = ' ';
      }
    }
    if (out - buf >= 2) json.append(buf, out - 2);
    json += ']';
  }
}
inline void append(std::string& json, const std::vector<float>& values, int n) {
  json += '[';
  appendRows(json, values.data(), n, 0, n);
  json += ']';
}
// append's text in pieces, to be written in order: the rows rendered by ranges on several threads (the last sample's
// confidence file is on the fold's clock, and 1,400 tokens' PAE is ~2M numbers). Each row is rendered exactly as append
// renders it, so the pieces together are the same bytes
// (how many threads a host loop over `work` items is cut across: one a `grain`, at most 8 and half the machine's.
// AF3_HOST_PAR=0: one)
inline int hostThreads(size_t work, size_t grain) {
  if (grain == 0) return 1;
  static const bool on = true;
  static const size_t cap = (size_t)std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
  return on ? (int)std::max<size_t>(1, std::min(cap, work / grain)) : 1;
}
// (fn(k, i0, i1) over [0, n) cut into `parts` ranges: range k on its own thread, range 0 on the caller; all joined)
template <class Fn>
inline void forRanges(int n, int parts, Fn&& fn) {
  parts = std::max(1, std::min(parts, std::max(n, 1)));
  std::vector<std::thread> th;
  th.reserve(parts - 1);
  for (int k = 1; k < parts; ++k) th.emplace_back([&fn, n, parts, k] { fn(k, (int)((long long)n * k / parts), (int)((long long)n * (k + 1) / parts)); });
  fn(0, 0, (int)((long long)n / parts));
  for (auto& t : th) t.join();
}
inline std::vector<std::string> renderParts(const float* values, int n, int parts) {
  if (n <= 0) return {"[]"};
  parts = std::max(1, std::min(parts, std::max(n, 1)));
  std::vector<std::string> piece(parts);
  auto rows = [&](int k) {
    const int i0 = (int)((long long)n * k / parts), i1 = (int)((long long)n * (k + 1) / parts);
    piece[k].reserve((size_t)(i1 - i0) * n * 7 + 16);
    if (k == 0) piece[k] += '[';
    appendRows(piece[k], values, n, i0, i1);
    if (k == parts - 1) piece[k] += ']';
  };
  std::vector<std::thread> th;
  for (int k = 1; k < parts; ++k) th.emplace_back(rows, k);
  rows(0);
  for (auto& t : th) t.join();
  return piece;
}
}  // namespace matrixjson
