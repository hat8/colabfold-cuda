// The pair track's e4m3 kernels, shared by the ports that have one (af2/src/fp8pair.cu, af3/src/fp8pair.cu - each a
// translation unit of its own with its launchers; a kernel's code depends on the size of the unit it is compiled in,
// dev/af2.md): gridInK's form (the grid attention's LN + q/k/v/gate and the pair bias, k and v e4m3 for flash8),
// triIn256K's at 128 channels (the triangle multiplication's LN + a/b projection and gate + the gating linear, with
// AlphaFold 2's biases or without), and the pair transition (ReLU with biases, AlphaFold 2's; or SwiGLU, AF3's
// lineage's). The LayerNorm'd rows e4m3 at XN_SCALE as A fragments of m16n8k32 e4m3 MMAs, the weights e4m3 at a
// power-of-two scale and K-contiguous, f32 accumulators scaled back by alpha; the few device helpers copied in, nothing
// of the ports' headers. Measured on a Colab RTX PRO 6000 (dev/af2.md, dev/af3.md).
#pragma once
#include "ln8.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "pair16.h"
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>
#include <type_traits>
namespace f8k {
// (RectMap's fields, fused256.cuh: a rectangle of the pair's rows, read transposed under T, the a/b steps this launch makes)
struct Rect { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; };
using F8 = __nv_fp8_e4m3;
constexpr float XN_SCALE = 16.f;      // (= f8m::XN_SCALE, fp8msa.cuh: the LayerNorm'd rows' e4m3 scale)
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204
#define LF_P8_DEVICE 1
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
#define LF_P8_DEVICE 0
#endif
// GeForce Blackwell (sm_120 RTX 5090 / sm_121 GB10): 2x-rate f16-accum e4m3/f16 MMAs for SwiGLU pair transition
// (--approx only; --define=LF_PTRANS8H_SM12=0 restores base bit-exact).
#ifndef LF_PTRANS8H_SM12
#define LF_PTRANS8H_SM12 1
#endif
#if LF_PTRANS8H_SM12 && LF_P8_DEVICE && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LF_P8H_DEVICE 1
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t swigluH2(uint32_t a, uint32_t b, __half2 hsa, __half2 hsb) {
  const __half2 h05 = __float2half2_rn(0.5f);
  const __half2 va = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&a), hsa), hsb);
  const __half2 vb = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&b), hsa), hsb);
  const __half2 vx = __hmul2(va, h05);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&vx)));
  const __half2 sig = __hfma2(h05, *reinterpret_cast<const __half2*>(&t), h05);
  const __half2 res = __hmul2(__hmul2(va, sig), vb);
  return *reinterpret_cast<const uint32_t*>(&res);
}
#else
#define LF_P8H_DEVICE 0
#endif
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
template <class PT> __device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float4*>(p + i);
  else {
    uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    float2 a, b;
    if constexpr (std::is_same_v<PT, half>) { a = __half22float2(*reinterpret_cast<half2*>(&w.x)); b = __half22float2(*reinterpret_cast<half2*>(&w.y)); }
    else { a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w.x)); b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w.y)); }
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
__host__ __device__ inline int vtPerm64(int lk) {     // (a key's place in flash8's transposed V: flash.cuh's)
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
template <int C, int R, int WARPS, class PT, class RowOf>
__device__ __forceinline__ void ln8Rows(const float* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                        const float* __restrict__ offset, unsigned char* Xs, int warp, int lane) {
  static_assert(C == 128, "four channels a lane: one 32-bit word of e4m3");
#if LN8_DEVICE
  if constexpr (std::is_same_v<PT, __nv_bfloat16> && (R / WARPS) % 8 == 0) {
    ln8Group<R / WARPS, WARPS>(reinterpret_cast<const __nv_bfloat16*>(x), rowOf, scale, offset, warp, lane, [&](int r, int c, float4 y) {
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x * XN_SCALE, y.y * XN_SCALE), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z * XN_SCALE, y.w * XN_SCALE), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(Xs + r * C + ((((c >> 4) ^ r) & 7) << 4) + (c & 15)) = (lo & 0xFFFFu) | hi << 16;
    });
    return;
  }
#endif
  constexpr int K = C / 32, RPW = R / WARPS, B = RPW % 4 == 0 ? 4 : (RPW % 2 == 0 ? 2 : 1);
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = scale[lane + 32 * k]; of[k] = offset[lane + 32 * k]; }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = rowOf(warp + (base + b) * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C + 1e-5f);
      const int r = warp + (base + b) * WARPS;
      // the lane's channels lane + 32 k: four 8-bit stores (a lane's four channels are 32 apart - scalar, as the f16 form's)
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int c = lane + 32 * k;
        const float y = ((v[k] - mean) * inv * sc[k] + of[k]) * XN_SCALE;
        Xs[r * C + ((((c >> 4) ^ r) & 7) << 4) + (c & 15)] = (unsigned char)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
}
__device__ __forceinline__ int swx8(int r, int c) { return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15); }   // (C 128 rows)
__device__ __forceinline__ uint32_t h2e4(uint32_t h) {    // two f16 (a half2 word) -> two e4m3 in the low 16 bits
  __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
// the triangle's gate t2 as f16 or e4m3 (fused256.cuh's T2: the output kernel decodes either)
template <class T2> __device__ __forceinline__ void t2St(T2* p, float x, float y) {
  if constexpr (sizeof(T2) == 1) *reinterpret_cast<unsigned short*>(p) = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
  else *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
}
template <class PT> __device__ __forceinline__ void pairSt4(float* p, size_t i, float4 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float4*>(p + i) = v;
  else {
    uint2 w;
    if constexpr (std::is_same_v<PT, half>) {
      half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
    } else {
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
    }
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(p) + i) = w;
  }
}
// an e4m3 [N][C] weight's n-tile fragments for a k32 step: lanes 0-7 rows n0..7 at k lo, 8-15 the same rows at k hi,
// 16-23 rows n0+8..15 at k lo, 24-31 at k hi -> {b0, b1} of n-tile 0, {b0, b1} of n-tile 1
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int n0, int ks, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}

template <int WARPS, class PT>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 2 : 3) gridIn8K(const float* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const F8* __restrict__ W8, float alpha, half* __restrict__ out, int n, size_t q0,
    size_t rows, bool tr, const F8* __restrict__ Wb8, float alphaB, half* __restrict__ bias, int heads, int stride, bool swap,
    const float* __restrict__ qb, uint8_t* __restrict__ kv8, uint8_t* __restrict__ vt8, size_t wlo, size_t whi) {
#if LF_P8_DEVICE
  constexpr int C = 128, NQ = 512, NC = 64, R = 16 * WARPS, NTH = 32 * WARPS, LDW = NC + 8, KS = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Wst = smem;                                 // two stages of [NC n][C k] bytes
  unsigned char* Xs = smem + NC * C;                         // [R][C] bytes in the prologue
  half* YsBase = reinterpret_cast<half*>(smem + 2 * NC * C);   // [WARPS * 16][LDW] halves in the chunk loop
  unsigned char* Wbs = smem;                                 // [16 n][C k] bytes, the bias projection (after the chunks)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  constexpr int ITER = NC * (C / 16) / NTH;
  static_assert(NC * (C / 16) % NTH == 0, "whole stage loads");
  auto issue = [&](int j, int st) {
    unsigned char* w = Wst + st * NC * C;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int t = it * NTH + (int)threadIdx.x, nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(w + swx8(nn, c), W8 + ((size_t)j * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[KS][4];
  ln8Rows<C, R, WARPS, PT>(pair, [&](int r) {
      size_t q = row0 + r;
      if (q >= rows) return (size_t)SIZE_MAX;
      size_t Q = q0 + q;
      if (!tr) return Q;
      unsigned u = (unsigned)Q, a = u / (unsigned)n;
      return (size_t)(u - a * (unsigned)n) * n + a;
    }, lnScale, lnOffset, Xs, warp, lane);
  cpWait<0>();
  __syncthreads();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], Xs, warp * 16, ks, lane);
  __syncthreads();                     // every warp has its fragments: stage 1 and Ys take the rows' memory
  constexpr int chunks = NQ / NC;
  const size_t wRows = (whi < rows ? whi : rows) - wlo;
  auto loadWb = [&] {
    for (int t = threadIdx.x; t < 16 * (C / 16); t += NTH) {
      const int nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(Wbs + swx8(nn, c), Wb8 + (size_t)nn * C + c, true);
    }
    cpCommit();
  };
  if (row0 >= wlo + wRows || row0 + R <= wlo) {       // a block of rows wholly outside the window: its bias alone
    if (!bias) return;
    loadWb();
    goto biasOnly;
  }
  {
  if (1 < chunks) issue(1, 1);
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    float2 qbv[NC / 8];
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2));
    }
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (j + 1 < chunks) issue(j + 1, st ^ 1);
      else if (bias) loadWb();
    }
    const unsigned char* w = Wst + st * NC * C;
    float acc[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        uint32_t fb[4];
        ldB8(fb, w, n2 * 16, ks, lane);
        mma8f(acc[2 * n2], xa[ks], fb[0], fb[1]); mma8f(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] *= alpha; acc[nt][1] *= alpha; acc[nt][2] *= alpha; acc[nt][3] *= alpha; }
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y; acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y; }
    }
    half* Ys = YsBase + warp * 16 * LDW;
    constexpr int WQ = NQ / 4;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const size_t tileRow0 = row0 + warp * 16;
    if (kv8 && j * NC >= WQ && j * NC < 3 * WQ) {        // k or v: e4m3, 8 bytes a lane
      const bool isV = j * NC >= 2 * WQ;
      uint8_t* dst = kv8 + (isV ? wRows * WQ : (size_t)0) + (j * NC) % WQ;
      auto e2 = [](uint32_t h) -> uint32_t {
        __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
        return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
      };
#pragma unroll
      for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
        const int r = i * (32 / (NC / 8)) + lane / (NC / 8), c = (lane % (NC / 8)) * 8;
        size_t row = tileRow0 + r;
        if (row < rows && row >= wlo && row - wlo < wRows) {
          row -= wlo;
          const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * LDW + c);
          const uint2 v8 = make_uint2(e2(h.x) | e2(h.y) << 16, e2(h.z) | e2(h.w) << 16);
          if (isV && vt8) {
            const unsigned nk = ((unsigned)n + 63u) & ~63u, gr = (unsigned)row / (unsigned)n, pos = (unsigned)row - gr * (unsigned)n;
            uint8_t* col = vt8 + ((size_t)gr * WQ + (j * NC) % WQ + c) * nk + (pos & ~63u);
#pragma unroll
            for (int e = 0; e < 8; ++e)
              col[(size_t)e * nk + vtPerm64(pos & 63u)] = (uint8_t)((e < 4 ? v8.x >> (8 * e) : v8.y >> (8 * (e - 4))) & 0xFFu);
            if (pos == (unsigned)n - 1)
              for (unsigned lk = (pos & 63u) + 1; lk < 64 && (pos & ~63u) + lk < nk; ++lk)
#pragma unroll
                for (int e = 0; e < 8; ++e) col[(size_t)e * nk + vtPerm64(lk)] = 0;
          } else *reinterpret_cast<uint2*>(dst + row * WQ + c) = v8;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
        const int r = i * (32 / (NC / 8)) + r_base;
        const size_t row = tileRow0 + r;
        if (row < rows && row >= wlo && row - wlo < wRows)
          *reinterpret_cast<uint4*>(out + (row - wlo) * NQ + j * NC + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDW + c_out);
      }
    }
    __syncwarp();
  }
  }
  if (bias) {
  biasOnly:
    cpWait<0>();
    __syncthreads();
    float acc[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fb[4];
      ldB8(fb, Wbs, 0, ks, lane);
      mma8f(acc[0], xa[ks], fb[0], fb[1]);
      if (heads > 8) mma8f(acc[1], xa[ks], fb[2], fb[3]);
    }
    if (swap == tr) {
      half* Ys = YsBase + warp * 16 * 20;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        const int h = nt * 8 + tig * 2;
        Ys[h * 20 + g] = __float2half(LOG2E * alphaB * acc[nt][0]);
        Ys[(h + 1) * 20 + g] = __float2half(LOG2E * alphaB * acc[nt][1]);
        Ys[h * 20 + g + 8] = __float2half(LOG2E * alphaB * acc[nt][2]);
        Ys[(h + 1) * 20 + g + 8] = __float2half(LOG2E * alphaB * acc[nt][3]);
      }
      __syncwarp();
      const int r = lane & 15;
      const size_t q = row0 + warp * 16 + r;
      if (q < rows) {
        const unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qbb = Q - qa * (unsigned)n;
        const size_t base = (size_t)qa * stride + qbb, hStep = (size_t)n * stride;
        for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Ys[h * 20 + r];
      }
    } else {
      const size_t r0 = row0 + warp * 16 + g;
#pragma unroll
      for (int half8 = 0; half8 < 2; ++half8) {
        const size_t q = r0 + half8 * 8;
        if (q >= rows) continue;
        const unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qbb = Q - qa * (unsigned)n;
        const unsigned a = tr ? qbb : qa, b = tr ? qa : qbb;
        const size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = nt * 8 + tig * 2 + e;
            if (h < heads) bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * alphaB * acc[nt][half8 * 2 + e]);
          }
      }
    }
  }
#endif
}

// The triangle multiplication's e4m3 contraction by hand: P[c][i][j] = alpha sum_k a[c][i][k] b[c][j][k], f32 sums, bf16 out -
// cuBLASLt's product (fp8GemmTN) and its bytes. On sm_120 that one runs a plane under 496 at 10-33% of what the tensor cores take
// (37-123 of 369 TFLOP/s on an RTX PRO 4000), worst where the rows are 16 mod 32 bytes; triProd8Takes (tricontract.cuh) says where this one is taken.
// A block is one channel's tm x tn tile on WM x WN warps, a warp MT row tiles of 16 (a's rows, A fragments) by NT2 * 16 columns
// (b's rows, a B fragment load feeding 2 MT MMAs); a's and b's rows come KC k at a time by cp.async through ST stages; the output
// goes through shared memory, 16 bytes a store. The planes' rows and np are multiples of 16; rows and k from np on are not read.
// Timed: 8 x 1 warps of 16 x 128, 64 k, 3 stages (48 KB, two blocks an SM) - glu80::upK's block. 2 x 2 warps of 64 x 64 (cuBLASLt's
// own shape), 4 x 2 of 32 x 64, 256 x 128 tiles, 32 or 128 k a stage and blocks that stay and store while they compute: level or slower.
template <int WM, int WN, int MT, int NT2, int KC, int ST> constexpr int tp8Smem() {
  const int st = ST * (WM * MT * 16 + WN * NT2 * 16) * KC, y = WM * WN * MT * 16 * NT2 * 32;
  return st > y ? st : y;
}
template <int WM, int WN, int MT, int NT2, int KC, int ST, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB) triProd8K(const F8* __restrict__ a, const F8* __restrict__ b, __nv_bfloat16* __restrict__ p,
    int np, int ld, size_t csA, int ldC, size_t csC, float alpha, int tm, int tn, int tilesM, int tilesN) {
#if LF_P8_DEVICE
  constexpr int RA = WM * MT * 16, RB = WN * NT2 * 16, NTH = WM * WN * 32, CP = KC / 16, STAGE = (RA + RB) * KC;
  static_assert(CP == 2 || CP == 4 || CP == 8, "a stage row is 2, 4 or 8 pieces of 16 bytes");
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3, wm = warp % WM, wn = warp / WM;
  const unsigned bx = blockIdx.x, tj = bx % (unsigned)tilesN, ti = (bx / (unsigned)tilesN) % (unsigned)tilesM, c = bx / (unsigned)(tilesN * tilesM);
  const int i0 = (int)ti * tm, j0 = (int)tj * tn;
  const int mLive = tm < np - i0 ? tm : np - i0, nLive = tn < np - j0 ? tn : np - j0;
  const F8* ap = a + (size_t)c * csA + (size_t)i0 * ld;
  const F8* bp = b + (size_t)c * csA + (size_t)j0 * ld;
  const int S = (np + KC - 1) / KC;
  // (the 16-byte pieces of eight consecutive rows at one k in 32 different banks: ldmatrix reads them together)
  auto sw = [](int r, int k) { return r * KC + ((((k >> 4) ^ (r / (8 / CP))) & (CP - 1)) << 4) + (k & 15); };
  auto issue = [&](int s, int st) {
    if (s < S) {
      unsigned char* A = smem + st * STAGE; unsigned char* B = A + RA * KC;
      constexpr int NCH = (RA + RB) * CP;
#pragma unroll
      for (int q = 0; q < (NCH + NTH - 1) / NTH; ++q) {
        const int idx = tid + q * NTH;
        if (idx < RA * CP) {
          const int r = idx / CP, k16 = (idx % CP) * 16, k = s * KC + k16;
          if (r < mLive) f8k::cpAsync16(A + sw(r, k16), ap + (size_t)r * ld + k, k < np);
        } else if (idx < NCH) {
          const int r = (idx - RA * CP) / CP, k16 = (idx % CP) * 16, k = s * KC + k16;
          if (r < nLive) f8k::cpAsync16(B + sw(r, k16), bp + (size_t)r * ld + k, k < np);
        }
      }
    }
    cpCommit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue(s, s);
  float acc[MT][NT2 * 2][4] = {};
  const int r0 = wm * MT * 16, c0 = wn * NT2 * 16;
  const bool live = r0 < mLive && c0 < nLive;
  int st = 0;
  for (int s = 0; s < S; ++s) {
    cpWait<ST - 2>();                  // step s has landed; the barrier also frees step s - 1's stage for step s + ST - 1
    __syncthreads();
    issue(s + ST - 1, st == 0 ? ST - 1 : st - 1);
    const unsigned char* A = smem + st * STAGE; const unsigned char* B = A + RA * KC;
    st = st == ST - 1 ? 0 : st + 1;
    if (!live) continue;
#pragma unroll
    for (int ks = 0; ks < KC / 32; ++ks) {
      uint32_t xa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) f8k::ldsm4(xa[mt], A + sw(r0 + mt * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
#pragma unroll
      for (int n2 = 0; n2 < NT2; ++n2) {
        if (c0 + n2 * 16 < nLive) {
          uint32_t f[4];
          f8k::ldsm4(f, B + sw(c0 + n2 * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) { mma8f(acc[mt][2 * n2], xa[mt], f[0], f[1]); mma8f(acc[mt][2 * n2 + 1], xa[mt], f[2], f[3]); }
        }
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  if (!live) return;
  constexpr int CH = NT2 * 2, YR = CH * 16;      // a warp's [MT * 16][NT2 * 16] bf16, a row's 16-byte pieces XOR-swizzled by the row
  unsigned char* Y = smem + warp * (MT * 16 * YR);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < CH; ++nt) {
      const int off = ((nt ^ (g & (CH - 1))) << 4) + tig * 4;
      *reinterpret_cast<__nv_bfloat162*>(Y + (mt * 16 + g) * YR + off) = __floats2bfloat162_rn(alpha * acc[mt][nt][0], alpha * acc[mt][nt][1]);
      *reinterpret_cast<__nv_bfloat162*>(Y + (mt * 16 + g + 8) * YR + off) = __floats2bfloat162_rn(alpha * acc[mt][nt][2], alpha * acc[mt][nt][3]);
    }
  __syncwarp();
  __nv_bfloat16* pp = p + (size_t)c * csC + (size_t)(i0 + r0) * ldC + j0 + c0;
#pragma unroll
  for (int it = 0; it < MT * CH / 2; ++it) {
    const int q = lane + 32 * it, r = q / CH, ch = q % CH;
    if (r0 + r < mLive && c0 + ch * 8 < nLive)
      *reinterpret_cast<uint4*>(pp + (size_t)r * ldC + ch * 8) = *reinterpret_cast<const uint4*>(Y + r * YR + ((ch ^ (r & 7 & (CH - 1))) << 4));
  }
#endif
}

template <class PT, class T2, bool BIAS = true>
__global__ void __launch_bounds__(128, 4) triIn8K(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, T2* __restrict__ t2, int n, int np, size_t cs,
    const float* __restrict__ bias, Rect rm) {
#if LF_P8_DEVICE
  constexpr int C = 128, WARPS = 4, MT = 2, NC = 16, CH = NC / 2, R = 16 * WARPS * MT, NTH = 32 * WARPS, KS = C / 32, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * NC * C;        // two e4m3 tiles [16 n][C k]
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = q, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
    if (rm.T) { unsigned x = i; i = j; j = x; }
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    unsigned u = q, iq = u / Jr; return (size_t)(u - iq * Jr) * (pp / Jr) + iq;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;                                        // [R][C] bytes in the prologue
  auto W0 = [&](int s) { return smem + s * STAGE; };
  auto W1 = [&](int s) { return W0(s) + NC * C; };
  F8* Ta = (F8*)(smem + 2 * STAGE);
  F8* Tb = Ta + CH * LDT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  const int abSteps = C / CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C / NC / 2 : 0);
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };
  constexpr int ITER = NC * (C / 16) / NTH;
  static_assert(NC * (C / 16) % NTH == 0, "whole tile loads");
  // step j's two tiles: a/b step j -> the projection's tile j and the gate's tile j (2 C C halves on); gating step ->
  // the gating linear's tiles 2 (j - abSteps) and + 1 (4 C C halves on)
  auto issue = [&](int j, int st) {
    const size_t t0 = j < abSteps ? (size_t)j : (size_t)4 * C / NC + 2 * (j - abSteps);
    const size_t t1 = j < abSteps ? (size_t)2 * C / NC + j : t0 + 1;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int t = it * NTH + (int)threadIdx.x, nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(W0(st) + swx8(nn, c), Wt8 + (t0 * NC + nn) * C + c, true);
      cpAsync16(W1(st) + swx8(nn, c), Wt8 + (t1 * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][KS][4];
  ln8Rows<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, warp, lane);
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldA8(xa[mt][ks], Xs, (warp * MT + mt) * 16, ks, lane);
  __syncthreads();                    // every warp has its fragments: the stages take the rows' memory
  issue(stepOf(0), 0);
  const int lrBase = warp * (16 * MT) + g;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f; m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
    const unsigned char *w0 = W0(st), *w1 = W1(st);
    float p[MT][NC / 8][4] = {}, q[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t f0[4], f1[4];
      ldB8(f0, w0, 0, ks, lane); ldB8(f1, w1, 0, ks, lane);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8f(p[mt][0], xa[mt][ks], f0[0], f0[1]); mma8f(p[mt][1], xa[mt][ks], f0[2], f0[3]);
        mma8f(q[mt][0], xa[mt][ks], f1[0], f1[1]); mma8f(q[mt][1], xa[mt][ks], f1[2], f1[3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) { p[mt][nt][e] *= alpha; q[mt][nt][e] *= alpha; }
    if constexpr (BIAS) {        // (AlphaFold 2's biases: [4C, projection | gate][C, the gating linear's]; AF3's lineage has none)
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int col = gating ? 4 * C + 2 * (j - abSteps) * NC + nt * 8 + tig * 2 : j * NC + nt * 8 + tig * 2;
      const int qcol = gating ? col + NC : 2 * C + col;
      const float2 bp = __ldg(reinterpret_cast<const float2*>(bias + col));
      const float2 bq = __ldg(reinterpret_cast<const float2*>(bias + qcol));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        p[mt][nt][0] += bp.x; p[mt][nt][1] += bp.y; p[mt][nt][2] += bp.x; p[mt][nt][3] += bp.y;
        q[mt][nt][0] += bq.x; q[mt][nt][1] += bq.y; q[mt][nt][2] += bq.x; q[mt][nt][3] += bq.y;
      }
    }
    }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * NC;
      if (!rm.T) {
        half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
        const int sw0 = (g >> 1) & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
            *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
            *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
            const unsigned qa = row0 + (warp * MT + mt) * 16 + r;
            if (qa < pp) {
              const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
              if constexpr (sizeof(T2) == 1)
                *reinterpret_cast<uint2*>(t2 + (size_t)qa * C + c0 + c) = make_uint2(h2e4(h.x) | h2e4(h.y) << 16, h2e4(h.z) | h2e4(h.w) << 16);
              else *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = h;
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = c0 + nt * 8 + tig * 2;
            const unsigned qa = row0 + lr0, qb = row0 + lr1;
            const size_t ra = t2Row(qa), rb = t2Row(qb);
            if (qa < pp) t2St(t2 + ra * C + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St(t2 + ra * C + c + NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c + NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
      }
    } else {
      // column 2ch is a's channel ch, 2ch+1 b's: the thread's columns nt*8 + 2 tig are channel nt*4 + tig
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int ch = nt * 4 + tig;
          Ta[ch * LDT + lr0] = F8(p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt]);
          Tb[ch * LDT + lr0] = F8(p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt]);
          Ta[ch * LDT + lr1] = F8(p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt]);
          Tb[ch * LDT + lr1] = F8(p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int it_ = 0; it_ < (CH * (R / 8) + NTH - 1) / NTH; ++it_) {
        if ((CH * (R / 8)) % NTH != 0 && it_ * NTH + (int)threadIdx.x >= CH * (R / 8)) break;
        const int ch = ch0 + it_ * (NTH / (R / 8));
        const unsigned row = row0 + r8;
        if (row < cs) {
          const size_t at = (size_t)(j * CH + ch) * cs + row;
          if (a) *reinterpret_cast<uint2*>(a + at) = *reinterpret_cast<const uint2*>(Ta + ch * LDT + r8);
          if (b) *reinterpret_cast<uint2*>(b + at) = *reinterpret_cast<const uint2*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
#endif
}

// The pair transition on e4m3 MMAs: x += ReLU(LN(x) W1 + b1) W2 + b2 at C 128 (fp8msa.cuh's transition8K, the MSA's at
// 256, re-laid for the pair: a pair of warps shares 16 rows and splits each 32-column chunk of the intermediate, then
// meets at a named barrier and each takes the whole chunk against its 64 columns of W2). The LayerNorm'd rows e4m3 at
// XN_SCALE (ln8Rows), W1 [I][C] and W2 [C][I] e4m3 and K-contiguous, the ReLU'd intermediate e4m3 at MID_SCALE in
// shared memory, f32 accumulators (32 a lane) scaled back before the biases; the residual through the shared memory
// 32 columns a pass. WM row tiles of 16 (2 WM warps).
constexpr float MID_SCALE = 8.f;      // (= f8m::MID_SCALE)
constexpr int PT8_NC = 32;
template <int WM, class PT, bool SWIGLU = false>
__global__ void __launch_bounds__(WM * 64, WM == 4 ? 2 : 1) pairTransition8K(float* __restrict__ xf, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const F8* __restrict__ W1t, const void* __restrict__ W2p, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2, float s1, float s2) {
#if LF_P8_DEVICE
  // SWIGLU (AF3's lineage): the HYBRID form - W1t [2 I][C] e4m3 (a's rows then b's), no biases, h = a sigmoid(a) b written
  // f16 and the second GEMM on f16 MMAs over W2 f16 as stored ([I][C], W2p, s2 1): the intermediate in e4m3 was the whole
  // of a 3x trunk deviation whatever its scale (dev/af3.md). Else (AlphaFold 2's) ReLU(a + b1) with b2, the intermediate
  // e4m3 at MID_SCALE and W2 e4m3 [C][I]
  constexpr int C = 128, NC = PT8_NC, WARPS = 2 * WM, NTH = 32 * WARPS, R = 16 * WM, KS = C / 32, NTO = C / 16;
  constexpr size_t HS = SWIGLU ? (size_t)2 * R * NC * 2 : (size_t)2 * R * NC;      // the intermediate's two buffers
  constexpr size_t XS = (size_t)R * C > HS ? (size_t)R * C : HS;
  constexpr int T1 = SWIGLU ? 2 : 1;
  constexpr size_t W2S = SWIGLU ? (size_t)NC * C * 2 : (size_t)C * NC;             // a chunk of W2: f16 [NC k][C n], or e4m3 [C n][NC k]
  constexpr size_t STAGE = (size_t)T1 * NC * C + W2S;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;                    // [R][C] bytes (swx8), then the intermediate [2][R][NC]
  unsigned char* stages = smem + XS;
  auto W1s = [&](int s) { return stages + s * STAGE; };              // [NC n][C k] (SWIGLU: a's tile then b's), swx8
  auto W2s = [&](int s) { return stages + s * STAGE + T1 * NC * C; };     // [C n][NC k], chunk ^ ((n >> 2) & 1)
  const F8* W2t = static_cast<const F8*>(W2p);
  const half* W2h = static_cast<const half*>(W2p);
  // (SWIGLU) W2's f16 chunk [NC k][C n]: 16-byte pieces XOR-swizzled by k's low three bits (fusedtransition.cuh's w2Sw);
  // the f16 intermediate [R][NC] halves, 64-byte rows, each piece ^ ((r >> 1) & 3)
  auto w2h = [](int k, int c) { return k * C + (c ^ ((k & 7) << 3)); };
  auto swHh = [](int r, int c) { return r * NC + ((((c >> 3) ^ (r >> 1)) & 3) << 3) + (c & 7); };
  auto swH = [](int r, int c) { return r * NC + ((((c >> 4) ^ (r >> 2)) & 1) << 4) + (c & 15); };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  constexpr int N1 = NC * (C / 16), N2 = C * (NC / 16);
  auto issue = [&](int j, int st) {
    unsigned char *a = W1s(st), *w2 = W2s(st);
    for (int t = (int)threadIdx.x; t < N1; t += NTH) {
      const int n = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(a + swx8(n, c), W1t + ((size_t)j * NC + n) * C + c, true);
      if constexpr (SWIGLU) cpAsync16(a + NC * C + swx8(n, c), W1t + ((size_t)I + (size_t)j * NC + n) * C + c, true);
    }
    if constexpr (SWIGLU) {
      for (int t = (int)threadIdx.x; t < NC * (C / 8); t += NTH) {
        const int k = t / (C / 8), c = (t % (C / 8)) * 8;
        cpAsync16(reinterpret_cast<half*>(w2) + w2h(k, c), W2h + ((size_t)j * NC + k) * C + c, true);
      }
    } else {
      for (int t = (int)threadIdx.x; t < N2; t += NTH) {
        const int n = t / (NC / 16), c = (t % (NC / 16)) * 16;
        cpAsync16(w2 + swH(n, c), W2t + (size_t)n * I + (size_t)j * NC + c, true);
      }
    }
    cpCommit();
  };
  issue(0, 0);
  ln8Rows<C, R, WARPS, PT>(xf, [&](int r) { const size_t row = row0 + r; return row < rows ? row : SIZE_MAX; }, lnScale, lnOffset, Xs, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], Xs, wm * 16, ks, lane);
  float acc[NTO][4] = {};
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();                 // chunk j's weights landed; every warp done with chunk j - 1's stage and j - 2's intermediate
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char *a = W1s(st), *w2 = W2s(st);
    unsigned char* Hs = Xs + st * R * NC;
    half* Hsh = reinterpret_cast<half*>(Xs) + st * R * NC;
    float ha[2][4] = {}, hb[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {            // this warp's 16 of the chunk's 32 columns
      uint32_t fb[4];
      ldB8(fb, a, wn * 16, ks, lane);
      mma8f(ha[0], xa[ks], fb[0], fb[1]); mma8f(ha[1], xa[ks], fb[2], fb[3]);
      if constexpr (SWIGLU) {
        ldB8(fb, a + NC * C, wn * 16, ks, lane);
        mma8f(hb[0], xa[ks], fb[0], fb[1]); mma8f(hb[1], xa[ks], fb[2], fb[3]);
      }
    }
    auto gate = [&](int nt, int e, float bb) {
      if constexpr (SWIGLU) { const float v = ha[nt][e] * s1; return v * sigmH(v) * (hb[nt][e] * s1); }
      else return fmaxf(ha[nt][e] * s1 + bb, 0.f) * MID_SCALE;
    };
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = wn * 16 + nt * 8 + tig * 2;
      const float bb0 = SWIGLU ? 0.f : b1[j * NC + c], bb1 = SWIGLU ? 0.f : b1[j * NC + c + 1];
      const float2 lo = make_float2(gate(nt, 0, bb0), gate(nt, 1, bb1));
      const float2 hi = make_float2(gate(nt, 2, bb0), gate(nt, 3, bb1));
      if constexpr (SWIGLU) {
        *reinterpret_cast<half2*>(Hsh + swHh(wm * 16 + g, c)) = __floats2half2_rn(lo.x, lo.y);
        *reinterpret_cast<half2*>(Hsh + swHh(wm * 16 + g + 8, c)) = __floats2half2_rn(hi.x, hi.y);
      } else {
        *reinterpret_cast<unsigned short*>(Hs + swH(wm * 16 + g, c)) = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<unsigned short*>(Hs + swH(wm * 16 + g + 8, c)) = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
      }
    }
    asm volatile("barrier.cta.sync %0, 64;" ::"r"(1 + wm) : "memory");     // the pair's two halves
    if constexpr (SWIGLU) {
      // the second GEMM on f16 MMAs: the chunk's 32 k as two k16 steps, this warp's 64 columns as 8 n-tiles
      const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
      const half* w2f = reinterpret_cast<const half*>(w2);
#pragma unroll
      for (int t = 0; t < NC / 16; ++t) {
        uint32_t pa[4];
        ldsm4(pa, Hsh + swHh(wm * 16 + (lane & 15), t * 16 + (lane >> 4) * 8));
#pragma unroll
        for (int et = 0; et < NTO; et += 2) {
          uint32_t vb[4];
          ldsm4t(vb, w2f + w2h(t * 16 + kl, (wn * NTO + et) * 8 + cl));
          mma16816(acc[et], pa, vb[0], vb[1]); mma16816(acc[et + 1], pa, vb[2], vb[3]);
        }
      }
    } else {
      uint32_t pa[4];
      ldsm4(pa, Hs + swH(wm * 16 + (lane & 15), (lane >> 4) * 16));
#pragma unroll
      for (int et = 0; et < NTO; et += 2) {
        uint32_t vb[4];
        ldsm4(vb, w2 + swH(wn * (C / 2) + et * 8 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16));
        mma8f(acc[et], pa, vb[0], vb[1]); mma8f(acc[et + 1], pa, vb[2], vb[3]);
      }
    }
  }
  // the residual, 32 columns a pass through the shared memory (free once every warp is past its last chunk)
  __syncthreads();
  constexpr int CW = 32, LDY = CW + 4, IPR = CW / 4, RPI = 32 / IPR;
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * LDY;
#pragma unroll
  for (int q = 0; q < (C / 2) / CW; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < CW / 8; ++e8) {
      const int c = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[q * (CW / 8) + e8][0], acc[q * (CW / 8) + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[q * (CW / 8) + e8][2], acc[q * (CW / 8) + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16 / RPI; ++i) {
      const int rl = i * RPI + lane / IPR, cl = (lane % IPR) * 4, c = wn * (C / 2) + q * CW + cl;
      const size_t row = row0 + wm * 16 + rl;
      if (row >= rows) continue;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl);
      float4 v = pairLd4<PT>(xf, row * C + c);
      if constexpr (SWIGLU) { v.x += a4.x * s2; v.y += a4.y * s2; v.z += a4.z * s2; v.w += a4.w * s2; }
      else { v.x += a4.x * s2 + b2[c]; v.y += a4.y * s2 + b2[c + 1]; v.z += a4.z * s2 + b2[c + 2]; v.w += a4.w * s2 + b2[c + 3]; }
      pairSt4<PT>(xf, row * C + c, v);
    }
    __syncwarp();
  }
#endif
}

#if LF_PTRANS8H_SM12
// GeForce Blackwell (sm_120/sm_121) register-direct SwiGLU pair transition (C=128, I%32==0, --approx only):
// Exploits the exact register-layout identity between mma8h D-fragment and mma16816h A-fragment to pass the SwiGLU
// intermediate straight from W1 to W2 in registers (zero Hsh SMEM, zero warp-pair barrier, 32 KB SMEM -> 2 blk/SM =
// 16 warps/SM). Uses XN_SCALE_H=1.0, exact two-pass vectorized LayerNorm, split normal-range s1, and an epilogue
// non-finite check wired to fl90::pvOvfDev() so any FP16 overflow triggers af3.cu's clean f32 pvRedo fallback.
constexpr float XN_SCALE_H = 1.f;
template <class PT>
__global__ void __launch_bounds__(256, 2) pairTransition8hK(float* __restrict__ xf, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const F8* __restrict__ W1t, const half* __restrict__ W2h, size_t rows, int I,
    float s1, unsigned* __restrict__ pvOvf) {
#if LF_P8H_DEVICE
  constexpr int C = 128, NC = 32, WARPS = 8, R = 16 * WARPS, NTH = 32 * WARPS;
  constexpr size_t STG = (size_t)2 * NC * C + (size_t)NC * C * 2;          // 16 KB/stage -> 32 KB total (2 blk/SM)
  static_assert(STG == 16384 && (size_t)WARPS * 16 * 32 * 4 <= STG && (size_t)WARPS * 16 * 64 * 4 <= 2 * STG, "smem layout");
  extern __shared__ __align__(16) unsigned char sm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R + (size_t)w * 16;
  const bool warpLive = row0 < rows;
  uint32_t* Xw = reinterpret_cast<uint32_t*>(sm + STG) + w * 16 * 32;      // prologue LN lives in stage 1 while stage 0 loads
  auto w2h = [](int k, int c) { return k * C + (c ^ ((k & 7) << 3)); };
  auto load = [&](int c) {
    unsigned char* S = sm + (c & 1) * STG;
    half* S2 = reinterpret_cast<half*>(S + 2 * NC * C);
#pragma unroll
    for (int it = 0; it < (NC * (C / 16)) / NTH; ++it) {
      const int u = it * NTH + tid, nn = u / (C / 16), col = (u % (C / 16)) * 16;
      cpAsync16(S + swx8(nn, col), W1t + ((size_t)c * NC + nn) * C + col, true);
      cpAsync16(S + NC * C + swx8(nn, col), W1t + ((size_t)I + (size_t)c * NC + nn) * C + col, true);
    }
#pragma unroll
    for (int it = 0; it < (NC * (C / 8)) / NTH; ++it) {
      const int u = it * NTH + tid, kk = u / (C / 8), col = (u % (C / 8)) * 8;
      cpAsync16(S2 + w2h(kk, col), W2h + ((size_t)c * NC + kk) * C + col, true);
    }
    cpCommit();
  };
  load(0);
  uint32_t xa[4][4];
  if (warpLive) {
#if LN8_DEVICE && __CUDA_ARCH__ != 890
    // (ln8.cuh's eight rows at once, for this LayerNorm's own tree: a lane takes channels 4 t .. + 3 of every 16, so the first
    // three of its five levels across the row are in the lane - 2 shuffles a statistic for eight rows where a row took 5)
    float4 sc[8], of[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { sc[i] = *reinterpret_cast<const float4*>(lnScale + 4 * t + 16 * i); of[i] = *reinterpret_cast<const float4*>(lnOffset + 4 * t + 16 * i); }
    for (int r = g; r < 16; r += 8) {
      const bool ok = row0 + r < rows;
      float4 v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = ok ? pairLd4<PT>(xf, (row0 + r) * C + 4 * t + 16 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
      auto tree = [&](const float* s) {
        float a = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        a += __shfl_xor_sync(~0u, a, 2);
        return a + __shfl_xor_sync(~0u, a, 1);
      };
      float s[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i] = (v[i].x + v[i].y) + (v[i].z + v[i].w);
      const float mean = tree(s) * (1.f / 128.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
        s[i] = (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
      }
      const float rstd = rsqrtf(tree(s) * (1.f / 128.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[i].x * rstd * sc[i].x + of[i].x, v[i].y * rstd * sc[i].y + of[i].y), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[i].z * rstd * sc[i].z + of[i].z, v[i].w * rstd * sc[i].w + of[i].w), __NV_SATFINITE, __NV_E4M3);
        Xw[r * 32 + t + 4 * i] = ok ? lo | (hi << 16) : 0u;
      }
    }
#else
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = lnScale[4 * lane + i] * XN_SCALE_H; of[i] = lnOffset[4 * lane + i] * XN_SCALE_H; }
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      uint32_t q = 0;
      if (row0 + r < rows) {
        const float4 v = pairLd4<PT>(xf, (row0 + r) * C + 4 * lane);
        float s = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
        const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(d0 * rstd * sc[0] + of[0], d1 * rstd * sc[1] + of[1]), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(d2 * rstd * sc[2] + of[2], d3 * rstd * sc[3] + of[3]), __NV_SATFINITE, __NV_E4M3);
        q = lo | (hi << 16);
      }
      Xw[r * 32 + lane] = q;
    }
#endif
    __syncwarp();
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      xa[kt][0] = Xw[g * 32 + 8 * kt + t];       xa[kt][1] = Xw[(g + 8) * 32 + 8 * kt + t];
      xa[kt][2] = Xw[g * 32 + 8 * kt + 4 + t];   xa[kt][3] = Xw[(g + 8) * 32 + 8 * kt + 4 + t];
    }
  }
  uint32_t acch[16][2] = {};
  const float sa = s1 < 1e-3f ? 0.015625f : 1.f;
  const __half2 hsa = __float2half2_rn(sa), hsb = __float2half2_rn(s1 / sa);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int nch = I / NC;
  for (int c = 0; c < nch; ++c) {
    cpWait<0>();
    __syncthreads();
    if (c + 1 < nch) load(c + 1);
    if (!warpLive) continue;
    const unsigned char* S = sm + (c & 1) * STG;
    const half* S2 = reinterpret_cast<const half*>(S + 2 * NC * C);
    uint32_t ha[4][2] = {}, hb[4][2] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t fb[4];
        const int rowB = nt * 8 + (lane & 7), colB = k2 * 64 + (lane >> 3) * 16;
        ldsm4(fb, S + swx8(rowB, colB));
        mma8h(ha[nt], xa[2 * k2], fb[0], fb[1]); mma8h(ha[nt], xa[2 * k2 + 1], fb[2], fb[3]);
        ldsm4(fb, S + NC * C + swx8(rowB, colB));
        mma8h(hb[nt], xa[2 * k2], fb[0], fb[1]); mma8h(hb[nt], xa[2 * k2 + 1], fb[2], fb[3]);
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int tt = 0; tt < 2; ++tt)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        pa[tt][j] = swigluH2(ha[2 * tt + (j >> 1)][j & 1], hb[2 * tt + (j >> 1)][j & 1], hsa, hsb);
#pragma unroll
    for (int tt = 0; tt < 2; ++tt)
#pragma unroll
      for (int et = 0; et < 16; et += 2) {
        uint32_t vb[4];
        ldsm4t(vb, S2 + w2h(tt * 16 + kl, et * 8 + cl));
        mma16816h(acch[et], pa[tt], vb[0], vb[1]); mma16816h(acch[et + 1], pa[tt], vb[2], vb[3]);
      }
  }
  __syncthreads();
  if (!warpLive) return;
  uint32_t* St = reinterpret_cast<uint32_t*>(sm) + w * 16 * 64;
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    St[g * 64 + 4 * n + t] = acch[n][0];
    St[(g + 8) * 64 + 4 * n + t] = acch[n][1];
  }
  __syncwarp();
  bool ovf = false;
#pragma unroll 4
  for (int r = 0; r < 16; ++r) {
    if (row0 + r >= rows) break;
    const uint2 d = *reinterpret_cast<const uint2*>(&St[r * 64 + 2 * lane]);
    if (((d.x & 0x7C00u) == 0x7C00u) || ((d.x & 0x7C000000u) == 0x7C000000u) ||
        ((d.y & 0x7C00u) == 0x7C00u) || ((d.y & 0x7C000000u) == 0x7C000000u)) {
      ovf = true;
      continue;
    }
    const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&d.x));
    const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&d.y));
    float4 v = pairLd4<PT>(xf, (row0 + r) * C + 4 * lane);
    v.x += d0.x; v.y += d0.y; v.z += d1.x; v.w += d1.y;
    pairSt4<PT>(xf, (row0 + r) * C + 4 * lane, v);
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#endif
}
#endif

}  // namespace f8k
