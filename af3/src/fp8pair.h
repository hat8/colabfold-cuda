// AF3's unit of the pair track's e4m3 kernels (fp8kern.cuh, compiled in fp8pair.cu): what af3.cu's unit calls. The host
// side (fp8host.cuh) decides when a form applies and prepares the e4m3 weights.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
namespace f8a {
struct Rect { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; };
// gridInK's form at C 128, NQ 512, NC 64 columns a stage (64 x 128 bytes), one row tile a warp
constexpr size_t gridIn8Smem(int warps) {
  const size_t st = (size_t)64 * 128, xs = (size_t)16 * warps * 128, ys = (size_t)16 * warps * (64 + 8) * 2;
  return 2 * st + (xs > st + ys ? xs : st + ys);
}
// triIn256K's form at C 128, 4 warps x 2 row tiles, two e4m3 tiles a stage
constexpr size_t triIn8Smem() {
  const size_t rows = (size_t)128 * 128, stage = (size_t)2 * 16 * 128, ab = (size_t)2 * 8 * (128 + 8), t2s = (size_t)4 * 16 * 32 * 2;
  const size_t main = 2 * stage + (ab > t2s ? ab : t2s);
  return rows > main ? rows : main;
}
// sm_120/sm_89: the triangle's output kernel makes the gate itself (triout8g.cuh), which triIn8K then neither computes nor writes. Off: -DLF_TRIOUT_G8=0
#ifndef LF_TRIOUT_G8
#define LF_TRIOUT_G8 1
#endif
#ifndef LF_TRIOUT_G8_SM89
#define LF_TRIOUT_G8_SM89 1
#endif
constexpr size_t triOutG8Smem() { return (size_t)32768 + 16384 + 1024 + 8 * 6144; }
bool triOutG8Compiled();      // (the kernel for this card is in the binary; its shared memory is set)
// pair += (LN_c(prod) Wout) sigmoid(LN(pair) Wg): Wo Wout's 32-column tiles, Wg8 the gating linear's part of triIn8K's e4m3 tiles, tr: triIn8K read the pair transposed
void launchTriOutG8(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset, const half* Wo, const float* lnScale, const float* lnOffset,
                    const __nv_fp8_e4m3* Wg8, float alpha, float* pair, int n, int np, bool tr, int sms, cudaStream_t stream);
// sm_120: the triangle's e4m3 contraction on triProd8K (fp8kern.cuh) where triProd8Takes says. Off: -DLF_TRI8_PROD12=0
#ifndef LF_TRI8_PROD12
#define LF_TRI8_PROD12 1
#endif
constexpr size_t triProd8Smem() { return (size_t)3 * (128 + 128) * 64; }
// p[c][i][j] = alpha sum_k a[c][i][k] b[c][j][k] over C channels: a, b e4m3 [np][ld] at stride csA, p bf16 [np][ldC] at stride csC
void launchTriProd8(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, __nv_bfloat16* p, int np, int ld, size_t csA, int ldC, size_t csC,
                    int C, float alpha, cudaStream_t stream);
// the SwiGLU transition at C 128, wm row tiles of 16 a block: the rows, two stages of a's, b's and W2's chunks, the
// residual's staging
size_t transition8Smem(int wm);
void launchGridIn8(bool pairBf16, int warps, const float* pair, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W8,
                   float alpha, half* out, int n, size_t q0, size_t rows, bool tr, const __nv_fp8_e4m3* Wb8, float alphaB, half* bias,
                   int heads, int stride, bool swap, const float* qb, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, cudaStream_t stream);
// t2: the gate, f16 or (t2e4m3) e4m3; no biases (AF3's lineage)
void launchTriIn8(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* Wt8,
                  float alpha, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs, Rect rm,
                  cudaStream_t stream);
// x += SwiGLU(LN(x) W1) W2 at C 128, the hybrid form: W1t [2 I][C] e4m3 (a's rows then b's) at scale s1 (with the rows'),
// the intermediate f16 and W2 f16 as stored ([I][C], W2h)
void launchTransition8(bool pairBf16, int wm, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                       const half* W2h, size_t rows, int I, float s1, cudaStream_t stream);
#ifndef LF_PTRANS8H_SM12
#define LF_PTRANS8H_SM12 1
#endif
constexpr float XN_SCALE_H = 1.f;
constexpr size_t transition8hSmem() { return 32768; }
bool transition8hReady();
void launchTransition8h(bool pairBf16, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                        const half* W2h, size_t rows, int I, float s1, unsigned* pvOvf, cudaStream_t stream);
}
