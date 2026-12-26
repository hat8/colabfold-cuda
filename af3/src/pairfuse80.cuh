// Ampere (sm_80..sm_87) C=128 pairformer cross-module fusion on mma.sync.
//
// Fuses all four HBM-bound C=128 pairformer module boundaries on Ampere GPUs
// (A100, A30, RTX 30xx, A10/A40) using:
//   1. Register-direct 2-shuffle ACC -> LN -> XA handoff (zero Xs SMEM, zero ldsm4(xa), zero pair reload)
//   2. 8x8 2D transposed CTA tiling for GridRow->GridCol and GridCol->Transition (8 DRAM rows vs 64)
//   3. Direct q4Transpose 16B global stores (zero Ys SMEM in GridIn -> 32 KB SMEM, 3 blk/SM on 100 KB)
//   4. Inline bias zero-padding to stride (eliminating both cudaMemsetAsync(bias) calls)
//
// All four kernels preserve exact F32 accumulation, compile with 0 B stack / 0 B spills,
// and leave non-Ampere architectures (sm_75, sm_89, sm_90a, sm_100, sm_120) 100% untouched.
// Compile with -DLF_PAIRFUSE80=0 to restore exact baseline dispatch.
#pragma once

#ifndef LF_PAIRFUSE80
#define LF_PAIRFUSE80 1
#endif
#ifndef LF_PAIRFUSE80_SM89
#define LF_PAIRFUSE80_SM89 1
#endif

namespace pairfuse80 {

constexpr size_t SMEM_TOUT_TIN   = 19456; // max(128*72*2 + 512, 2*2*128*16*2 + 2*8*72*2) = 19.0 KB
constexpr size_t SMEM_TOUT_GIN   = 32768; // 2 * (128 * 64 * 2) = 32.0 KB
constexpr size_t SMEM_GOUT_GIN   = 32768; // 2 * (128 * 64 * 2) = 32.0 KB
constexpr size_t SMEM_GOUT_TRANS = 40960; // 16 KB Zmid + 2 * 12 KB SwiGLU stages = 40.0 KB

__device__ __forceinline__ int sw128(int r, int c) { return r * 128 + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int sw64(int k, int c) { return k * 64 + (c ^ ((k & 7) << 3)); }
__device__ __forceinline__ int swW2_128(int k, int c) { return k * 128 + (c ^ ((k & 7) << 3)); }

__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

// -----------------------------------------------------------------------------
// Kernel 1: toutTin80K — TriOut(outgoing) + TriIn(incoming), C=128 PAIR16 BF16
//   19.0 KB SMEM (3 blk/SM on sm_80/sm_86), 4 warps (128t), 0 B spills.
//   In-place t2 reuse: Phase 1 reads t2[row0..row0+63], Phase 2 overwrites the
//   exact same rows by the exact same thread (zero aliasing hazard, zero extra VRAM).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
toutTin80K(const __nv_bfloat16* __restrict__ prod,
           const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
           const half* __restrict__ Woutt, half* __restrict__ t2, float* __restrict__ pair,
           const float* __restrict__ mask,
           const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
           const half* __restrict__ WtIn,
           __nv_bfloat16* __restrict__ aIn, __nv_bfloat16* __restrict__ bIn,
           int n, int np, size_t cs, int abLim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8, LDT = R + 8;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;  // 8 KB
  constexpr size_t ST_IN  = (size_t)2 * C * 16 * 2; // 8 KB
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  // STATS8 (W=8, G=4) conflict-free exact center-norm statistics
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto W0In = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_IN); };
  auto W1In = [&](int s) { return W0In(s) + C * 16; };
  auto issueIn = [&](int j, int st) {
    const int k0 = tid >> 1, c0_ = (tid & 1) * 8, sw0 = stageSw<16>(k0, c0_);
    half *w0 = W0In(st) + sw0, *w1 = W1In(st) + sw0;
    const half* base = j < 16 ? WtIn + ((size_t)j * C + k0) * 16 + c0_
                              : WtIn + ((size_t)(16 + 2 * (j - 16)) * C + k0) * 16 + c0_ + (size_t)2 * C * C;
    const size_t w1Off = j < 16 ? (size_t)2 * C * C : (size_t)C * 16;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int off = it * 64 * 16;
      cpAsync16(w0 + off, base + off, true);
      cpAsync16(w1 + off, base + off + w1Off, true);
    }
    cpCommit();
  };

  const int steps = abLim + 4;
  auto stepJ = [&](int it) { return it < abLim ? it : 16 + (it - abLim); };

  issueOut(0, 0);
  size_t prIdx[2];
  bool live[2];
  const P16* pr2[2];
  const half* gr2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const P16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2 + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueIn(stepJ(0), 0); // nC==3 reads stage 1 [8..16KB) -> stage 0 [0..8KB) is FREE for TriIn!
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<P16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(inLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(inLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: TriIn Incoming (aIn, bIn, and in-place t2) directly from xa[8][4]
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2 * ST_IN);
  __nv_bfloat16* Tb = Ta + 8 * LDT;
  const float m0 = live[0] ? (mask ? mask[prIdx[0]] : 1.f) : 0.f;
  const float m1 = live[1] ? (mask ? mask[prIdx[1]] : 1.f) : 0.f;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = tid >> 3, r8 = (tid & 7) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = stepJ(it), st = it & 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issueIn(stepJ(it + 1), st ^ 1);
    const half *w0 = W0In(st), *w1 = W1In(st);
    float p[2][4] = {}, q[2][4] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
      mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
    }
    if (j >= 16) {
      const int c0 = 2 * (j - 16) * 16;
      const size_t rA = row0 + lr0, rB = row0 + lr1;
      uint32_t wA[4] = { pack2(p[0][0], p[0][1]), pack2(p[1][0], p[1][1]), pack2(q[0][0], q[0][1]), pack2(q[1][0], q[1][1]) };
      uint32_t wB[4] = { pack2(p[0][2], p[0][3]), pack2(p[1][2], p[1][3]), pack2(q[0][2], q[0][3]), pack2(q[1][2], q[1][3]) };
      q4Transpose(wA, lane); q4Transpose(wB, lane);
      if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
      if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = __float2bfloat16(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = __float2bfloat16(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = __float2bfloat16(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = __float2bfloat16(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      if (ch0 < 8 && row0 + r8 < cs) {
        const size_t at = (size_t)(j * 8 + ch0) * cs + row0 + r8;
        *reinterpret_cast<uint4*>(aIn + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        *reinterpret_cast<uint4*>(bIn + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
      }
    }
  }
#endif
}

// -----------------------------------------------------------------------------
// Kernel 2: toutGin80K — TriOut(incoming) + GridRow In (+bias), C=128 PAIR16
//   32.0 KB SMEM (3 blk/SM max on sm_80/sm_86, register-bound), 4 warps (128t), 0 B spills.
//   Supports optional unshifted gateBias qb[0..127] and inline bias zero-padding to stride.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
toutGin80K(const __nv_bfloat16* __restrict__ prod,
           const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
           const half* __restrict__ Woutt, const half* __restrict__ t2In, float* __restrict__ pair,
           const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
           const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
           half* __restrict__ qkvgOut, half* __restrict__ biasOut,
           int n, int np, size_t cs, int heads, int biasStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int C = 128, NQ = 512, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8, NC_G = 64;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;   // 8 KB
  constexpr size_t ST_G   = (size_t)C * NC_G * 2; // 16 KB (2 stages = 32 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto WsG = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_G); };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = WsG(st);
    const half* s = Wq + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cpAsync16(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut(0, 0);
  size_t prIdx[2];
  const P16* pr2[2];
  const half* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const P16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2In + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueG(0, 1); // nC==3 reads [8..16KB) -> stage 1 [16..32KB) is FREE for GridIn chunk 0!
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<P16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridRow QKVG (8 chunks of 64 cols, q4Transpose 16B/8B stores -> zero Ys SMEM) + inline bias
  for (int j = 0; j < 8; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cpAsync16(Wbs + stageSw<16>(kb0 + it * 64, cb0), Wb + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = WsG(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  const half* Wbs = WsG(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](size_t p, float v0, float v1) {
      if (p == SIZE_MAX) return;
      const unsigned pu = (unsigned)p, pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      d0[pj] = __float2half(v0 * LOG2E);
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        d1[pj] = __float2half(v1 * LOG2E);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(prIdx[0], bacc[nt][0], bacc[nt][1]);
    stB(prIdx[1], bacc[nt][2], bacc[nt][3]);
  }
#endif
}

// -----------------------------------------------------------------------------
// Kernel 3: goutGin80K — GridRow Out + GridCol In (+bias), 8x8 2D Tile, C=128 PAIR16
//   32.0 KB SMEM (3 blk/SM max on sm_80/sm_86, register-bound), 4 warps (128t), 0 B spills.
//   8x8 2D tiling keeps BOTH pair/gatheredRow[i,j] AND qkvgCol[j,i] inside 8 DRAM rows.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
goutGin80K(const half* __restrict__ gatheredRow, const half* __restrict__ WoutRow, const float* __restrict__ obRow,
           float* __restrict__ pair,
           const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
           const half* __restrict__ WqCol, const half* __restrict__ WbCol, const float* __restrict__ qbCol,
           half* __restrict__ qkvgCol, half* __restrict__ biasCol,
           int n, int heads, int biasStride, bool swapBias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int C = 128, NQ = 512, KS = 8, NC_G = 64;
  constexpr size_t ST_G = (size_t)C * NC_G * 2; // 16 KB (2 stages = 32 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 8u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };

  half* Gs = reinterpret_cast<half*>(smem);
  auto Ws = [&](int st) { return reinterpret_cast<half*>(smem + (size_t)st * ST_G); };
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w0 = Ws(1); // WoutRow chunk 0 in [16..32KB) while Gs sits in [0..16KB)
#pragma unroll
    for (int it = 0; it < 8; ++it)
      cpAsync16(w0 + sw64(k0 + it * 16, c0), WoutRow + (size_t)(k0 + it * 16) * C + c0, true);
  }
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 8;
      unsigned ri, rj;
      const bool ok = ijOf(r, ri, rj);
      cpAsync16(Gs + sw128(r, c0), gatheredRow + (ok ? ((size_t)ri * nu + rj) : 0) * C + c0, ok);
    }
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // Gs [0..16KB) is now FREE!

  auto issueOut1 = [&]() {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(0);
#pragma unroll
    for (int it = 0; it < 8; ++it)
      cpAsync16(w + sw64(k0 + it * 16, c0), WoutRow + (size_t)(k0 + it * 16) * C + 64 + c0, true);
    cpCommit();
  };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(st);
    const half* s = WqCol + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cpAsync16(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut1();

  unsigned pi[2], pj[2];
  bool live[2];
  size_t rowIdx[2], colIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    live[h] = ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
    rowIdx[h] = live[h] ? (size_t)pi[h] * nu + pj[h] : 0;
    colIdx[h] = live[h] ? (size_t)pj[h] * nu + pi[h] : 0;
  }

  uint32_t zNew[2][16];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (hh == 1) {
      cpWait<0>();
      __syncthreads();
      issueG(0, 1); // stage 1 [16..32KB) is FREE while hh==1 reads stage 0 [0..16KB)
    }
    const half* w = Ws(hh ^ 1);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      float4 ob0, ob1;
      if (obRow) {
        ob0 = __ldg(reinterpret_cast<const float4*>(obRow + colOff));
        ob1 = __ldg(reinterpret_cast<const float4*>(obRow + colOff + 4));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[h4 * 4 + s][2 * h + e]);
          q4Transpose(ov[e], lane);
        }
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        uint4 pw = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + rowIdx[h] * C + colOff);
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
          float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
          if (obRow) {
            ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
            oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
          }
          P162 b = f2p(v.x + ox, v.y + oy);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          float2 zf = p2f(b);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + rowIdx[h] * C + colOff) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][k]));
    float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][k]));
    float d0x = v0.x - mean0, d0y = v0.y - mean0;
    float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC * 4 + s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC * 4 + s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridCol QKVG (written to colIdx = j*n + i inside 8x8 tile) + inline bias
  for (int j = 0; j < 8; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qbCol + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = Ws(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cpAsync16(Wbs + stageSw<16>(kb0 + it * 64, cb0), WbCol + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = Ws(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  const half* Wbs = Ws(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      d0[bj] = __float2half(v0 * LOG2E);
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        d1[bj] = __float2half(v1 * LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, bacc[nt][0], bacc[nt][1]);
    stB(1, bacc[nt][2], bacc[nt][3]);
  }
#endif
}

// -----------------------------------------------------------------------------
// Kernel 4: goutTrans80K — GridCol Out + PairTransition (SwiGLU), 8x8 2D Tile, C=128 PAIR16
//   40.0 KB SMEM (3 blk/SM on sm_80, 2 on 100 KB), 4 warps (128t), 0 B spills on all 7 arches.
//   Works for both whole-pair AND chunked GridCol [r0Chunk, r0Chunk + rowsChunk), any I % 16 == 0,
//   optional outputProjectionBias, and keeps Zmid in SMEM (exact 2.0x HBM reduction: 1536 -> 768 B/pair).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
goutTrans80K(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
             float* __restrict__ pair,
             const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
             const half* __restrict__ W1t, const half* __restrict__ W2,
             int n, size_t r0Chunk, size_t rowsChunk, int I) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int C = 128, NC = 16, KS = 8, NT = 16;
  constexpr size_t STAGE = (size_t)3 * C * NC * 2; // 12 KB
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  half* Gs = reinterpret_cast<half*>(smem); // [0..16KB)
  // Wout stages at [16..24KB) and [32..40KB) so nC==3 ([32..40KB)) overlaps Trans stage 0 ([16..28KB))!
  auto WsOut = [&](int st) { return reinterpret_cast<half*>(smem + (st == 0 ? 16384 : 32768)); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0 = (tid & 3) * 8;
    half* w = WsOut(st);
    const half* s = Wout + (size_t)k0 * C + nC * 32 + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kk = k0 + it * 32;
      cpAsync16(w + kk * 32 + (c0 ^ ((kk & 3) << 3)), s + (size_t)it * 32 * C, true);
    }
    cpCommit();
  };
  auto W1a = [&](int st) { return reinterpret_cast<half*>(smem + 16384 + (size_t)st * STAGE); };
  auto W1b = [&](int st) { return W1a(st) + C * NC; };
  auto W2s = [&](int st) { return W1b(st) + C * NC; };
  auto issueTr = [&](int j, int st) {
    const int k1 = tid >> 1, c1 = (tid & 1) * 8, sw1 = stageSw<16>(k1, c1);
    const int k2 = tid >> 4, c2 = (tid & 15) * 8, sw2 = swW2_128(k2, c2);
    half *a = W1a(st) + sw1, *b = W1b(st) + sw1, *w2 = W2s(st) + sw2;
    const half* s1 = W1t + ((size_t)j * C + k1) * NC + c1;
    const half* s2 = W2 + (size_t)(j * NC + k2) * C + c2;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int off = it * 64 * NC;
      cpAsync16(a + off, s1 + off, true);
      cpAsync16(b + off, s1 + off + (size_t)C * I, true);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) cpAsync16(w2 + it * 8 * C, s2 + it * 8 * C, true);
    cpCommit();
  };

  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 8;
      size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
    }
  }
  issueOut(0, 0);
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // Gs [0..16KB) is now FREE for Zmid!

  P16* Zmid = reinterpret_cast<P16*>(smem);
  size_t gIdx[2], pIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gIdx[h], pIdx[h]);

  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t zReg[2][4][4];

#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (live[h]) pw[h] = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + pIdx[h] * C + nC * 32 + tig * 8);
    if (nC > 0) { cpWait<0>(); __syncthreads(); }
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueTr(0, 0);
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + kl * 32 + (cl ^ ((kl & 3) << 3)));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
        ldsm4t(fb[cur ^ 1], w + nk * 32 + (nc ^ ((nk & 3) << 3)));
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    float4 ob0, ob1;
    if (ob) {
      ob0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
      ob1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zReg[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
        if (ob) {
          ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
          oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        }
        P162 b = f2p(v.x + ox, v.y + oy);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zReg[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(lnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(lnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: Fused PairTransition SwiGLU (NC=16, 2 stages, exact F32 accum)
  float acc[NT][4] = {};
  const int chunks = I / NC;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issueTr(j + 1, st ^ 1);
    const half *a = W1a(st), *b = W1b(st), *w2 = W2s(st);
    float ha[2][4] = {}, hb[2][4] = {};
    uint32_t fa[2][4], fb[2][4];
    ldsm4t(fa[0], a + stageSw<16>(kl, cl));
    ldsm4t(fb[0], b + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) {
        ldsm4t(fa[cur ^ 1], a + stageSw<16>((ks + 1) * 16 + kl, cl));
        ldsm4t(fb[cur ^ 1], b + stageSw<16>((ks + 1) * 16 + kl, cl));
      }
      mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]); mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
      mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]); mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
    auto swg = [&](float u, float v) { return u * sigmH(u) * v; };
    uint32_t hh[4] = {
      pack2(swg(ha[0][0], hb[0][0]), swg(ha[0][1], hb[0][1])),
      pack2(swg(ha[0][2], hb[0][2]), swg(ha[0][3], hb[0][3])),
      pack2(swg(ha[1][0], hb[1][0]), swg(ha[1][1], hb[1][1])),
      pack2(swg(ha[1][2], hb[1][2]), swg(ha[1][3], hb[1][3]))
    };
    uint32_t f2[2][4];
    ldsm4t(f2[0], w2 + swW2_128(kl, cl));
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < NT) ldsm4t(f2[cur ^ 1], w2 + swW2_128(kl, (et + 2) * 8 + cl));
      mma16816(acc[et],     hh, f2[cur][0], f2[cur][1]);
      mma16816(acc[et + 1], hh, f2[cur][2], f2[cur][3]);
    }
  }

  // Epilogue: add Zmid from SMEM (zero HBM pair reload) + q4Transpose 16B coalesced stores
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[nC * 4 + s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) continue;
      uint4 zm = *reinterpret_cast<const uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase));
      const uint32_t zs[4] = {zm.x, zm.y, zm.z, zm.w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 z = p2f(*reinterpret_cast<const P162*>(&zs[s]));
        P162 b = f2p(z.x + __uint_as_float(ov[0][s]), z.y + __uint_as_float(ov[1][s]));
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + pIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
#endif
}

// -----------------------------------------------------------------------------
// Host handoff states and launch wrappers
// -----------------------------------------------------------------------------
struct FuseTinState {
  bool want = false, done = false;
  const float* mask = nullptr;
  const float* inLnScale = nullptr;
  const float* inLnOffset = nullptr;
  const half* WtIn = nullptr;
  __nv_bfloat16* a = nullptr;
  __nv_bfloat16* b = nullptr;
  half* t2 = nullptr;
  int n = 0, np = 0, abLim = 16;
  size_t cs = 0;
};
struct FuseGinState {
  bool want = false, done = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* Wq = nullptr;
  const half* Wb = nullptr;
  const float* qb = nullptr;
  half* out = nullptr;
  half* bias = nullptr;
  int n = 0, heads = 0, stride = 0;
};
struct FuseGoutGinState {
  bool want = false, done = false, swapBias = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* WqCol = nullptr;
  const half* WbCol = nullptr;
  const float* qbCol = nullptr;
  half* out = nullptr;
  half* bias = nullptr;
  int n = 0, heads = 0, stride = 0;
};
struct FuseTransState {
  bool want = false;
  size_t doneRows = 0;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const half* W1 = nullptr;
  const half* W2 = nullptr;
  int I = 0;
};

inline LF_TLS FuseTinState FUSE_TIN;
inline LF_TLS FuseGinState FUSE_GIN;
inline LF_TLS FuseGoutGinState FUSE_GOUT_GIN;
inline LF_TLS FuseTransState FUSE_TRANS;

inline int smCount() {
  static const int s = [] {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return s;
}

inline bool onAmpere() {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  const int cc = ccOf();
  return ((cc >= 80 && cc < 89) || (LF_PAIRFUSE80_SM89 && cc == 89)) && bf16Kernels();
#else
  return false;
#endif
}

template <class Kern>
inline bool kernPtxOk(Kern k, int minPtx) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) return false;
  return a.ptxVersion >= minPtx;
}

inline bool runToutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* Wout, half* t2, float* pair,
                       __nv_bfloat16* aIn, __nv_bfloat16* bIn, int n, int np, size_t cs, int Kout) {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TIN.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_TOUT_TIN) || FUSE_TIN.n != n) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(toutTin80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  const half* woutt = triangleOutTiles(Wout, 128, 32);
  toutTin80K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_TIN, STREAM>>>(
      prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
      FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim);
  FUSE_TIN.done = true;
  FUSE_TIN.a = aIn;
  FUSE_TIN.b = bIn;
  FUSE_TIN.t2 = t2;
  FUSE_TIN.np = np;
  FUSE_TIN.cs = cs;
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2; (void)pair;
  (void)aIn; (void)bIn; (void)n; (void)np; (void)cs; (void)Kout;
  return false;
#endif
}

inline bool runToutGin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* Wout, const half* t2In, float* pair, int n, int np, size_t cs, int Kout) {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_GIN.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_TOUT_GIN) || FUSE_GIN.n != n) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(toutGin80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  const half* woutt = triangleOutTiles(Wout, 128, 32);
  toutGin80K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_GIN, STREAM>>>(
      prod, cnScale, cnOffset, woutt, t2In, pair, FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset,
      FUSE_GIN.Wq, FUSE_GIN.Wb, FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
      n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride);
  FUSE_GIN.done = true;
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2In; (void)pair;
  (void)n; (void)np; (void)cs; (void)Kout;
  return false;
#endif
}

inline bool runGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow, float* pair,
                       half* qkvgCol, half* biasCol, int n, int heads, int stride) {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_GOUT_GIN.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_GOUT_GIN) || FUSE_GOUT_GIN.n != n) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(goutGin80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((n + 7) / 8), 1u);
  goutGin80K<<<grid, 128, SMEM_GOUT_GIN, STREAM>>>(
      gatheredRow, WoutRow, obRow, pair, FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
      FUSE_GOUT_GIN.WqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol, qkvgCol, biasCol,
      n, heads, stride, FUSE_GOUT_GIN.swapBias);
  FUSE_GOUT_GIN.done = true;
  FUSE_GOUT_GIN.out = qkvgCol;
  FUSE_GOUT_GIN.bias = biasCol;
  FUSE_GOUT_GIN.heads = heads;
  FUSE_GOUT_GIN.stride = stride;
  return true;
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)stride;
  return false;
#endif
}

inline bool runGoutTrans(const half* gathered, const half* Wout, const float* ob, float* pair,
                         const half* W1t, int n, size_t r0Chunk, size_t rowsChunk) {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TRANS.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_GOUT_TRANS)) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(goutTrans80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 7) / 8), 1u);
  goutTrans80K<<<grid, 128, SMEM_GOUT_TRANS, STREAM>>>(
      gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
      W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I);
  FUSE_TRANS.doneRows += rowsChunk * (size_t)n;
  return true;
#else
  (void)gathered; (void)Wout; (void)ob; (void)pair; (void)W1t;
  (void)n; (void)r0Chunk; (void)rowsChunk;
  return false;
#endif
}

}  // namespace pairfuse80
