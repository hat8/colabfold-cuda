// gin8h12host.cuh - the host half of gridIn8hSm12K (gin8h12_tu.cu, through gin8h12.h): when it takes gridIn128's call (GeForce
// Blackwell, --fp8 --approx, AF3's form), and its e4m3 weights. Included by fusedtriangle.cuh at gridIn128 in cf-af3's unit
// alone (LF_AF3_MAIN_TU: what else includes that header links no gin8h12_tu.cu), not on its own.
//
// The weights: q, k and v e4m3 [384 n][128 k], one power-of-two scale 2^k a quarter, made once a weight (by name - the first
// call is pass 0's, which is eager - and forgotten with the derived weights, FORGET_HOOKS), the gate left f16. k fills e4m3's
// range (448 / max|w| rounded down a power of two: f8a::scaleOf's) unless that could overflow an f16 sum: a sum is a dot
// product of a LayerNorm'd row and a weight column, so |sum| <= ||x||_2 ||w_n||_2 (every partial sum too), and a LayerNorm'd
// row has ||x_hat||_2 < sqrt(128), |x_hat_c| < sqrt(127): ||x||_2 <= sqrt(128) max|gamma| + ||beta||_2. With e4m3's rounding
// of both (2^-4 relative, 2^-10 absolute at its subnormals) and f16's of the rows, k is the largest with that bound at most
// 16,384 - a quarter of f16's 65,504, the rest for the sums' own f16 rounding over four k32 steps. No sum can overflow; the
// kernel tests every one anyway. A weight whose LayerNorm could pass 448 (e4m3 would clip a channel: sqrt(127) |gamma_c| +
// |beta_c|) or whose bound needs k below -14 is left to gridInK.
#pragma once
#include "gin8h12.h"
namespace gin8h12 {
struct Made { uint8_t* w8 = nullptr; float inv[3] = { 1.f, 1.f, 1.f }; const half* wq = nullptr; const float* g = nullptr;
              const float* b = nullptr; bool ok = false; };
// the scales' exponents of Wq's q, k and v quarters for the LayerNorm (gamma, beta); false where the form must not run
inline bool scalesOf(const std::vector<half>& w, const std::vector<float>& g, const std::vector<float>& b, int kq[3]) {
  double gm = 0., b2 = 0., cm = 0.;
  for (int c = 0; c < 128; ++c) {
    gm = std::max(gm, (double)fabsf(g[c])); b2 += (double)b[c] * b[c];
    cm = std::max(cm, sqrt(127.) * fabsf(g[c]) + fabsf(b[c]));
  }
  if (!(cm * (1. + ldexp(1., -11)) * XN_SCALE_H < 448.)) return false;
  const double xA = (sqrt(128.) * gm + sqrt(b2)) * XN_SCALE_H * (1. + ldexp(1., -11)) * (1. + ldexp(1., -4)) + sqrt(128.) * ldexp(1., -10);
  for (int q = 0; q < 3; ++q) {
    double wm = 0., nm = 0.;
    for (int col = 128 * q; col < 128 * q + 128; ++col) {
      double s2 = 0.;
      for (int k = 0; k < 128; ++k) { const double v = __half2float(w[(size_t)k * 512 + col]); wm = std::max(wm, fabs(v)); s2 += v * v; }
      nm = std::max(nm, sqrt(s2));
    }
    int k = 0;
    if (wm > 0.) { while (wm * ldexp(1., k + 1) <= 448.) ++k; while (wm * ldexp(1., k) > 448.) --k; }
    if (k > 14) k = 14;
    auto bound = [&](int e) { return xA * (nm * ldexp(1., e) * (1. + ldexp(1., -4)) + sqrt(128.) * ldexp(1., -10)); };
    while (k >= -14 && bound(k) > 16384.) --k;
    if (k < -14 || !(bound(k) <= 16384.)) return false;
    kq[q] = k;
  }
  return true;
}
inline const Made* weights(const std::string& key, const half* Wq, const float* g, const float* b) {
  static LF_TLS std::map<std::string, Made> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, m] : made) if (m.w8) CK(cudaFreeAsync(m.w8, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(key);
  if (it != made.end() && it->second.wq == Wq && it->second.g == g && it->second.b == b) return it->second.ok ? &it->second : nullptr;
  // (a first touch is pass 0's, eager; one inside a capture - the weight never seen before - is gridInK's in the graph)
  if (capturingNow()) {
    static LF_TLS bool told = false;
    if (!told) { fprintf(stderr, "gridIn8hSm12: %s first asked inside a graph capture - gridInK there\n", key.c_str()); told = true; }
    return nullptr;
  }
  if (it != made.end()) { if (it->second.w8) CK(cudaFreeAsync(it->second.w8, STREAM)); made.erase(it); }
  Made m; m.wq = Wq; m.g = g; m.b = b;
  std::vector<half> hw((size_t)128 * 512);
  std::vector<float> hg(128), hb(128);
  CK(cudaMemcpyAsync(hw.data(), Wq, hw.size() * sizeof(half), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(hg.data(), g, 128 * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(hb.data(), b, 128 * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  int kq[3] = { 0, 0, 0 };
  m.ok = scalesOf(hw, hg, hb, kq);
  if (m.ok) {
    m.w8 = poolAllocT<uint8_t>((size_t)384 * 128);
    quantize(Wq, m.w8, kq, STREAM);
    for (int q = 0; q < 3; ++q) m.inv[q] = ldexpf(1.f, -kq[q]);
  } else {
    fprintf(stderr, "gridIn8hSm12: %s - its LayerNorm or weights past e4m3's or f16's bound - gridInK\n", key.c_str());
  }
  Made& r = made[key] = m;
  return r.ok ? &r : nullptr;
}
// gridIn128's call through gridIn8hSm12K where it applies (true: it ran); false - gridInRaw runs it, as before. Only for
// k and v e4m3 (--fp8: kv8; a transposed V only as gridInK's VT16 takes it: whole grid rows, 240 tokens or more) under --approx with f16 sums allowed, not under PV_HACC_OFF (the seed's second
// run, on f32 sums) or PV_HACC_HOLD, nor for a gate bias (AF3 has none) unless Track A makes the gate after, nor where
// gridInRaw would run on fewer than 8 warps
template <int C>
inline bool run(const float* pair, const std::string& pre, const std::string& wq, const float* qb, half* out, int n, size_t q0,
                size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, bool wide,
                uint8_t* vt8, size_t wlo, size_t whi) {
  const size_t wHi = whi < rows ? whi : rows;
  const int cc = ccOf();
  if (C != 128 || !kv8 || wide || (vt8 && (n < 240 || q0 % n || rows % n || wlo % n)) ||
      !((LF_GRIDIN8H_SM12 && (cc == 120 || cc == 121)) || (LF_GRIDIN8H_SM89 && cc == 89)) || !lfmath::allowApprox() || !haccAllowed() ||
      fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !pair || !out || n <= 0 || (rows + 127) / 128 < MIN_BLOCKS || wlo > wHi ||
      q0 + rows >= ((size_t)1 << 31) || (size_t)n * n >= ((size_t)1 << 31) || (bias && (!Wb || heads <= 0 || heads > 16)) ||
      !fitsSmem(SMEM) || (((uintptr_t)out | (uintptr_t)(bias ? Wb : nullptr)) & 15) || ((uintptr_t)kv8 & 7))
    return false;
  // both forms' attribute at once, at the first call - pass 0, which is eager (a form first met inside a capture would be
  // refused in the graph); the overflow flag with them
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) {
      static LF_TLS bool told = false;
      if (!told) { fprintf(stderr, "gridIn8hSm12: first asked inside a graph capture - gridInK there\n"); told = true; }
      return false;
    }
    state = ready(cc) ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state) return false;
  const float *lnScale = W(pre + ".actNormScale"), *lnOffset = W(pre + ".actNormOffset");
  const half* Wq = Wh(wq);
  if (!lnScale || !lnOffset || !Wq || ((uintptr_t)Wq & 15)) return false;
  bool noGate = false;
#if defined(LF_GATE_OUT_SM12) && LF_GATE_OUT_SM12
  // (Track A: q, k and v alone where its output projection makes the gate - with its bias, go.qb - from these same weights,
  // and .in said, as its gridInK<..., NOGATE> says it)
  {
    const go12::GateOut12& go = go12::GATE_OUT12;
    noGate = go.want && PAIR16 && Wq == go.Wq && lnScale == go.gamma && lnOffset == go.beta;
  }
#endif
  if (qb && !noGate) return false;
  const Made* m = weights(pre + "|" + wq, Wq, lnScale, lnOffset);
  if (!m) return false;
  fl90::PV_HACC_USED = true;
  launch(PAIR16, pair, lnScale, lnOffset, m->w8, Wq, m->inv, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo,
         wHi - wlo, noGate, ovf, GRID_Q8.qs, STREAM);
  if (GRID_Q8.qs != 0.f) GRID_Q8.done = true;
#if defined(LF_GATE_OUT_SM12) && LF_GATE_OUT_SM12
  if (noGate) go12::GATE_OUT12.in = true;
#endif
  return true;
}
}  // namespace gin8h12
