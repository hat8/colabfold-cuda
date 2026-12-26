// The host half of AF3's e4m3 pair-track kernels (fp8pair.cu, through fp8pair.h): when a form applies, the e4m3 weights
// (once a weight, by name, forgotten with the derived weights), the geometry, the launch. On a card with the FP8 tensor
// cores (fp8Tensor) at 128 channels; measured on a Colab RTX PRO 6000 (dev/af3.md,
// "The pair track on e4m3 MMAs, on an FP8 card").
#pragma once
#include "fp8pair.h"

namespace f8a {
using F8 = __nv_fp8_e4m3;
constexpr float XN_SCALE = 16.f, MID_SCALE = 8.f;      // (= fp8kern.cuh's: the LayerNorm'd rows' and the intermediate's e4m3 scales)
#if LF_PTRANS8H_SM12 || LF_TG_H16_SM12 || (LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12))
inline unsigned* pvHaccAcquire();   // defined in pairtrack.cuh right after flash.cuh (fl90::pvOvfDev / PV_HACC_*)
#endif
struct E4 { const F8* wt = nullptr; float inv = 1.f; };   // (not "W": the weight accessor W(name) is called below)
__global__ void f8aAbsMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
// an f16 [in][out] weight -> e4m3 [out][in] (K-contiguous) at scale s
__global__ void f8aToF8TK(const half* __restrict__ w, F8* __restrict__ wt, int in, int out, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)in * out) return;
  const int o = (int)(t / in), k = (int)(t % in);
  wt[t] = F8(__half2float(w[(size_t)k * out + o]) * s);
}
// tileTriIn's f16 tiles at 16 columns ([tile][k][16]) -> e4m3 [tile][16 n][C k] at scale s (5 C C entries)
__global__ void f8aTriTilesK(const half* __restrict__ wt, F8* __restrict__ out, int C, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)5 * C * C) return;
  const int tile = (int)(t / ((size_t)16 * C)), rem = (int)(t % ((size_t)16 * C)), nn = rem / C, k = rem % C;
  out[t] = F8(__half2float(wt[(size_t)tile * C * 16 + (size_t)k * 16 + nn]) * s);
}
// the power-of-two scale that fills e4m3's range (448 / max|w| rounded down) of n halves at w, and its inverse
inline float scaleOf(const half* w, size_t n, float& inv) {
  unsigned* dm = scratch<unsigned>("f8a.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  f8aAbsMaxHalfK<<<256, 256, 0, STREAM>>>(w, n, dm);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
  inv = ldexpf(1.f, -k);
  return ldexpf(1.f, k);
}
inline std::map<std::string, E4>& cache() {
  static LF_TLS std::map<std::string, E4> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}
// an f16 [in][out] weight by name as e4m3 [out][in]
inline const E4& weight(const std::string& key, const half* w, int in, int out) {
  auto& c = cache();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  E4 r; const float s = scaleOf(w, (size_t)in * out, r.inv);
  F8* o = poolAllocT<F8>((size_t)in * out);
  f8aToF8TK<<<blocks((size_t)in * out), 256, 0, STREAM>>>(w, o, in, out, s);
  r.wt = o;
  return c[key] = r;
}
// the triangle's tiled f16 weights (triInTiles) as e4m3 tiles
inline const E4& triTiles8(const std::string& key, const half* wt, int C) {
  auto& c = cache();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const size_t n = (size_t)5 * C * C;
  E4 r; const float s = scaleOf(wt, n, r.inv);
  F8* o = poolAllocT<F8>(n);
  f8aTriTilesK<<<blocks(n), 256, 0, STREAM>>>(wt, o, C, s);
  r.wt = o;
  return c[key] = r;
}
inline bool on() { return fp8Tensor(); }
// the grid attention's LN + q/k/v/gate (and the pair bias) through gridIn8K: gridIn128's call at C 128 and 32-wide heads;
// false where the form does not apply. qb: the gate's bias, offset as gridInRaw takes it (gateBias - 3 C)
inline bool gridIn8(const std::string& pre, const std::string& wq, const float* pair, half* out, int n, size_t q0, size_t rows, bool tr,
                    const std::string& wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, const float* qb,
                    size_t wlo, size_t whi, int C, int NQ) {
  if (!on() || C != 128 || NQ != 512 || (bias && heads > 16)) return false;
  const int warps = rows >= (size_t)128 * 188 ? 8 : 4;
  if (!fitsSmem(gridIn8Smem(warps))) return false;
  const E4& w = weight(wq + "#8", Wh(wq), C, NQ);
  const E4* b = bias ? &weight(wb + "#8", Wh(wb), C, 16) : nullptr;
  launchGridIn8(PAIR16, warps, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), w.wt, w.inv / XN_SCALE, out, n, q0, rows, tr,
                b ? b->wt : nullptr, b ? b->inv / XN_SCALE : 0.f, bias, heads, stride, swap, qb, kv8, nullptr, wlo, whi, STREAM);
  return true;
}
inline bool triIn8Applies(int C) { return on() && C == 128 && fitsSmem(triIn8Smem()); }
// the triangle multiplication's input through triIn8K (a and b e4m3, t2 f16 or e4m3): false where it does not apply
inline bool triIn8(const std::string& pre, const half* wt, const float* pair, const float* mask, F8* a, F8* b, void* t2, bool t2e4m3,
                   int n, int np, size_t cs, RectMap rm, int C) {
  if (!triIn8Applies(C)) return false;
  const E4& w = triTiles8(pre + ".triIn#8", wt, C);
  Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  launchTriIn8(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), w.wt, w.inv / XN_SCALE, a, b, t2, t2e4m3,
               n, np, cs, r, STREAM);
  return true;
}
// the triangle's output with its gate made there (triout8g.cuh): asked BEFORE triIn8, which then writes no gate. prod, pair: 16-byte aligned.
// (whole block, RTX PRO 4000: +0.9% at 208 to 224 tokens, level at 232 and 240, -0.7% at 256, -1.7% at 263, -2.4% at 400, -2.9% at 1,000)
inline bool triOutG8Takes(const void* prod, const void* pair, int np, int C) {
  if (!LF_TRIOUT_G8 || LF_PAIR_FP16 || !PAIR16 || !((ccOf() == 120 && gemm16Sms() < 114) || (LF_TRIOUT_G8_SM89 && ccOf() == 89)) || C != 128 || np < 240 || np % 16 || !triIn8Applies(C) ||
      !fitsSmem(triOutG8Smem()) || (((uintptr_t)prod | (uintptr_t)pair) & 15)) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;          // (a kernel first met inside a capture is refused in the graph; pass 0 is eager)
    ready = triOutG8Compiled();
  }
  return ready == 1;
}
inline void triOutG8(const std::string& pre, const half* wt, const __nv_bfloat16* prod, float* pair, int n, int np, bool tr) {
  const E4& w = triTiles8(pre + ".triIn#8", wt, 128);
  launchTriOutG8(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), triangleOutTiles(Wh(pre + ".outputProjection"), 128, 32),
                 W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), w.wt + 4 * 128 * 128, w.inv / XN_SCALE, pair, n, np, tr, gemm16Sms(), STREAM);
}
// the pair transition x += SwiGLU(LN(x) W1) W2 at C 128 through pairTransition8K's SwiGLU form; false where it does not apply
inline bool transition8(float* x, size_t rows, int C, int I, const std::string& pre) {
  constexpr int WM = 8;
  // (--approx only, and never on a B200. Its e4m3 first product pushes pTM up: against the f16 kernel, OpenBind-0 on an L40S,
  // three seeds, +0.015 over ten mid-confidence FoldBench proteins (up in 9) and +0.007 over ten more (up in 8). The f16
  // kernel costs an L40S 1-2% of a fold; on a B200 its own (pair_tc5.cuh) is the faster of the two: OpenBind-0 at 1,000 tokens
  // 3,338 -> 3,066 ms, five passes)
  if (!on() || !haccAllowed() || ccMajor() == 10 || C != 128 || I % 32 || !fitsSmem(transition8Smem(WM))) return false;
  const E4& w1 = weight(pre + ".transition1#8", Wh(pre + ".transition1"), C, 2 * I);     // [2 I][C]: a's rows then b's
#if LF_PTRANS8H_SM12 && !LF_PAIR_FP16
  if (lfmath::allowApprox() && ((LF_HACC_SM89 && ccOf() == 89) || ccOf() == 120 || ccOf() == 121) && fitsSmem(transition8hSmem()) && transition8hReady()) {
    if (unsigned* ovf = pvHaccAcquire()) {
      launchTransition8h(PAIR16, x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                         w1.wt, Wh(pre + ".transition2"), rows, I, w1.inv / XN_SCALE_H, ovf, STREAM);
      return true;
    }
  }
#endif
  launchTransition8(PAIR16, WM, x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1.wt, Wh(pre + ".transition2"), rows, I,
                    w1.inv / XN_SCALE, STREAM);
  return true;
}
}  // namespace f8a
