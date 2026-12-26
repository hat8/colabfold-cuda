// AF3's unit of the pair track's e4m3 kernels (fp8kern.cuh): gridIn8K, triIn8K without biases, pairTransition8K's SwiGLU
// form - a translation unit of its own (a kernel's code depends on the size of the unit it is compiled in: dev/af2.md).
// The host side (fp8host.cuh, in af3.cu's unit) prepares the weights and calls the launchers below.
#include "fp8kern.cuh"
#include "fp8pair.h"
#if LF_TRIOUT_G8
#include "triout8g.cuh"
#endif
namespace f8a {
using namespace f8k;
template <class K> static void smemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}
void launchGridIn8(bool pairBf16, int warps, const float* pair, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W8,
                   float alpha, half* out, int n, size_t q0, size_t rows, bool tr, const __nv_fp8_e4m3* Wb8, float alphaB, half* bias,
                   int heads, int stride, bool swap, const float* qb, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, cudaStream_t stream) {
  const size_t smem = gridIn8Smem(warps);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WARPS = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(gridIn8K<WARPS, PT>, done, smem);
    gridIn8K<WARPS, PT><<<(unsigned)((rows + 16 * WARPS - 1) / (16 * WARPS)), 32 * WARPS, smem, stream>>>(
      pair, lnScale, lnOffset, W8, alpha, out, n, q0, rows, tr, Wb8, alphaB, bias, heads, stride, swap, qb, kv8, vt8, wlo, whi);
  };
  struct BF { using type = P16; }; struct FL { using type = float; };
  if (warps == 8) { if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
void launchTriIn8(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* Wt8,
                  float alpha, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs, Rect rm,
                  cudaStream_t stream) {
  const size_t smem = triIn8Smem();
  f8k::Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  auto go = [&](auto ptag, auto ttag) {
    using PT = typename decltype(ptag)::type; using T2 = typename decltype(ttag)::type;
    static thread_local bool done = false;
    smemOnce(triIn8K<PT, T2, false>, done, smem);
    triIn8K<PT, T2, false><<<(unsigned)((cs + 127) / 128), 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, (T2*)t2, n, np, cs, nullptr, r);
  };
  struct BF { using type = P16; }; struct FL { using type = float; }; struct TH { using type = half; }; struct T8 { using type = F8; };
  if (pairBf16) { if (t2e4m3) go(BF{}, T8{}); else go(BF{}, TH{}); }
  else { if (t2e4m3) go(FL{}, T8{}); else go(FL{}, TH{}); }
}
bool triOutG8Compiled() {
#if LF_TRIOUT_G8
  cudaFuncAttributes a{};
  return cudaFuncGetAttributes(&a, triOutG8K) == cudaSuccess && (a.ptxVersion == 120 || (LF_TRIOUT_G8_SM89 && a.ptxVersion == 89)) &&
         cudaFuncSetAttribute(triOutG8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)triOutG8Smem()) == cudaSuccess;
#else
  return false;
#endif
}
void launchTriOutG8(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset, const half* Wo, const float* lnScale, const float* lnOffset,
                    const __nv_fp8_e4m3* Wg8, float alpha, float* pair, int n, int np, bool tr, int sms, cudaStream_t stream) {
#if LF_TRIOUT_G8
  const unsigned tiles = ((unsigned)n + 15) / 16 * (unsigned)n, blocks = (tiles + TOG_WARPS - 1) / TOG_WARPS;
  triOutG8K<<<blocks < (unsigned)sms ? blocks : (unsigned)sms, 32 * TOG_WARPS, triOutG8Smem(), stream>>>(prod, cnScale, cnOffset, Wo, lnScale, lnOffset, Wg8, alpha,
                                                                                                        reinterpret_cast<__nv_bfloat16*>(pair), n, np, tr);
#endif
}
void launchTriProd8(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, __nv_bfloat16* p, int np, int ld, size_t csA, int ldC, size_t csC,
                    int C, float alpha, cudaStream_t stream) {
  static_assert(tp8Smem<8, 1, 1, 8, 64, 3>() == (int)triProd8Smem(), "fp8pair.h's size is this form's");
  static thread_local bool done = false;
  smemOnce(triProd8K<8, 1, 1, 8, 64, 3, 2>, done, triProd8Smem());
  // tiles of 128 or less, all of one size (in 16s): 208 is 2 x 112 a side, 400 is 4 x 112
  const int tiles = (np + 127) / 128, tm = ((np + tiles - 1) / tiles + 15) / 16 * 16;
  triProd8K<8, 1, 1, 8, 64, 3, 2><<<(unsigned)(C * tiles * tiles), 256, triProd8Smem(), stream>>>(a, b, p, np, ld, csA, ldC, csC, alpha, tm, tm, tiles, tiles);
}
size_t transition8Smem(int wm) {
  const size_t R = (size_t)16 * wm, hs = (size_t)2 * R * PT8_NC * 2, xs = R * 128 > hs ? R * 128 : hs;
  const size_t stage = (size_t)2 * PT8_NC * 128 + (size_t)PT8_NC * 128 * 2;      // a's and b's e4m3 tiles, W2's f16 chunk
  const size_t ys = (size_t)2 * wm * 16 * (32 + 4) * 4;        // the residual's staging, a warp 16 rows of 32 columns
  return xs + 2 * stage > ys ? xs + 2 * stage : ys;
}
void launchTransition8(bool pairBf16, int wm, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                       const half* W2h, size_t rows, int I, float s1, cudaStream_t stream) {
  const void* W2t = W2h; const float s2 = 1.f;
  const size_t smem = transition8Smem(wm);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WM = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(pairTransition8K<WM, PT, true>, done, smem);
    pairTransition8K<WM, PT, true><<<(unsigned)((rows + 16 * WM - 1) / (16 * WM)), 64 * WM, smem, stream>>>(x, lnScale, lnOffset, W1t, W2t, rows, I, nullptr, nullptr, s1, s2);
  };
  struct BF { using type = P16; }; struct FL { using type = float; };
  if (wm == 8) { if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
bool transition8hReady() {
#if LF_PTRANS8H_SM12 && !LF_PAIR_FP16
  static_assert(f8a::XN_SCALE_H == f8k::XN_SCALE_H, "XN_SCALE_H mismatch between host and device");
  static thread_local const bool ready = [] {
    cudaFuncAttributes a{};
    return cudaFuncGetAttributes(&a, pairTransition8hK<__nv_bfloat16>) == cudaSuccess && ((a.ptxVersion == 89 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208) || a.ptxVersion >= 120);
  }();
  return ready;
#else
  return false;
#endif
}
void launchTransition8h(bool pairBf16, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                        const half* W2h, size_t rows, int I, float s1, unsigned* pvOvf, cudaStream_t stream) {
#if LF_PTRANS8H_SM12
  if (rows == 0 || I <= 0) return;
  const size_t smem = transition8hSmem();
  auto go = [&](auto ptag) {
    using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(pairTransition8hK<PT>, done, smem);
    pairTransition8hK<PT><<<(unsigned)((rows + 127) / 128), 256, smem, stream>>>(x, lnScale, lnOffset, W1t, W2h, rows, I, s1, pvOvf);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) go(BF{}); else go(FL{});
#else
  (void)pairBf16; (void)x; (void)lnScale; (void)lnOffset; (void)W1t; (void)W2h; (void)rows; (void)I; (void)s1; (void)pvOvf; (void)stream;
#endif
}
}  // namespace f8a
