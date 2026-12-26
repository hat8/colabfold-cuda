#pragma once
// toutgtin3wg.cuh - the outgoing triangle's output and gate with the incoming one's planes, in one kernel (toutgTin90K16) on THREE consumer
// warpgroups and a weight producer: a third fewer waves on a card of 132 or more SMs. WARP's toutgTin90K16_3WG (opus-55-opt-h100, 75856ede and
// 5acbae33), with this tree's rounding of the planes under --approx. Included by tout90_tu.cu alone; inside namespace tout90.

#define TT3_X2 "bf16x2"
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
namespace tt3 {      // (the pair's stored format, bf16)
constexpr uint32_t HALF2 = 0x3f003f00u;
__device__ __forceinline__ float lo(uint32_t v) { return tr90::bflo(v); }
__device__ __forceinline__ float hi(uint32_t v) { return tr90::bfhi(v); }
__device__ __forceinline__ uint32_t pk(float a, float b) { return tr90::packB(a, b); }
__device__ __forceinline__ uint32_t fromH2(uint32_t h) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h)); return pk(f.x, f.y); }
}
template <class... M> __device__ __forceinline__ void pfTmaps(const M*... m) {
  (([&] { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); })(), ...);
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt16Mma64f(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt16Mma64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int KSTR>
__device__ __forceinline__ void tt16Chain64f(float (&acc)[32], const uint32_t (&af)[8][4], uint32_t lo, uint32_t hi) {
  tt16Mma64f<0, 0>(acc, af[0], lo, hi);       tt16Mma64f<32>(acc, af[1], lo, hi);
  tt16Mma64f<64>(acc, af[2], lo, hi);         tt16Mma64f<96>(acc, af[3], lo, hi);
  tt16Mma64f<KSTR>(acc, af[4], lo, hi);       tt16Mma64f<KSTR + 32>(acc, af[5], lo, hi);
  tt16Mma64f<KSTR + 64>(acc, af[6], lo, hi);  tt16Mma64f<KSTR + 96>(acc, af[7], lo, hi);
}
template <int KSTR>
__device__ __forceinline__ void tt16Chain64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint32_t lo, uint32_t hi) {
  tt16Mma64h<0, 0>(acc, af[0], lo, hi);       tt16Mma64h<32>(acc, af[1], lo, hi);
  tt16Mma64h<64>(acc, af[2], lo, hi);         tt16Mma64h<96>(acc, af[3], lo, hi);
  tt16Mma64h<KSTR>(acc, af[4], lo, hi);       tt16Mma64h<KSTR + 32>(acc, af[5], lo, hi);
  tt16Mma64h<KSTR + 64>(acc, af[6], lo, hi);  tt16Mma64h<KSTR + 96>(acc, af[7], lo, hi);
}
__device__ __forceinline__ void tt16FenceF32(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ void tt16FenceR16(uint32_t (&a)[16]) {
  asm volatile("" : "+r"(a[0]),"+r"(a[1]),"+r"(a[2]),"+r"(a[3]),"+r"(a[4]),"+r"(a[5]),"+r"(a[6]),"+r"(a[7]),
                    "+r"(a[8]),"+r"(a[9]),"+r"(a[10]),"+r"(a[11]),"+r"(a[12]),"+r"(a[13]),"+r"(a[14]),"+r"(a[15]) :: "memory");
}
#endif

template <bool HACC = false>
__global__ void __launch_bounds__(LayTT16_3::NTHR, 1) toutgTin90K16_3WG(const __grid_constant__ ParamsTT16_3 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  constexpr int R = LayTT16_3::R, KS = 8, WR = 4;
  constexpr int SP_O  = 0;        // 3 x 16 KB = 49,152 (per-WG sP: pair load + pair store)
  constexpr int SXY_O = 49152;    // 3 x 16 KB = 49,152 (per-WG sXY: prod load + a/b store)
  constexpr int WO_O  = 98304;    // 32,768 (resident Wo[0:128])
  constexpr int WG_O  = 131072;   // 32,768 (resident Wg[0:128])
  constexpr int WR_O  = 163840;   // 4 x 16,384 = 65,536 (4-slot Win ring)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo   = smem + WO_O;
  uint8_t* sWg   = smem + WG_O;
  uint8_t* sWinR = smem + WR_O;
  float* sOb     = reinterpret_cast<float*>(smem + LayTT16_3::F_O);
  uint32_t* sObH = reinterpret_cast<uint32_t*>(smem + LayTT16_3::F_O);
  uint32_t* sGb  = reinterpret_cast<uint32_t*>(sOb + tout90::C);
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT16_3::BAR_O); // 3
  uint64_t* fullProd = fullP + R;                                            // 3
  uint64_t* wBarRes  = fullProd + R;                                         // 1
  uint64_t* winFull  = wBarRes + 1;                                          // 4
  uint64_t* winEmpty = winFull + WR;                                         // 4 (total 15 * 8 = 120 B <= 160 B)

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if constexpr (HACC) {
    if (tid < tout90::C / 2) {
      sObH[tid] = packH(p.ob[2 * tid], p.ob[2 * tid + 1]);
      sGb[tid]  = packH(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
    }
  } else {
    if (tid < tout90::C) sOb[tid] = p.ob[tid];
    if (tid < tout90::C / 2) sGb[tid] = tt3::pk(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  }
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto ldN64 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* b, int nOff) {
    load3(dst,        m, b, 0,  nOff, 0);
    load3(dst + 8192, m, b, 64, nOff, 0);
  };
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg, &p.mwin, &p.ma, &p.mb);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarRes, 1);
    for (int s = 0; s < WR; ++s) { barInit(winFull + s, 1); barInit(winEmpty + s, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarRes, 65536);
    ldN64(su(sWo),         &p.mwo, wBarRes, 0);
    ldN64(su(sWo) + 16384, &p.mwo, wBarRes, 64);
    ldN64(su(sWg),         &p.mwg, wBarRes, 0);
    ldN64(su(sWg) + 16384, &p.mwg, wBarRes, 64);
#pragma unroll
    for (int s = 0; s < WR; ++s) {
      barExpect(winFull + s, 16384);
      ldN64(su(sWinR) + (uint32_t)s * 16384u, &p.mwin, winFull + s, s * 64);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int stride = (int)gridDim.x * R, first0 = (int)blockIdx.x, first = first0 + wg * (int)gridDim.x;
  const int maxIter = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  if (wg == R) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (wiw == 0 && lane == 0) {
      for (int wIdx = WR; wIdx < 8 * maxIter; ++wIdx) {
        const int sl = wIdx & 3;
        const uint32_t ph = ((uint32_t)(wIdx - WR) >> 2) & 1u;
        barWait(winEmpty + sl, ph);
        barExpect(winFull + sl, 16384);
        ldN64(su(sWinR) + (uint32_t)sl * 16384u, &p.mwin, winFull + sl, (wIdx & 7) * 64);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int nIter   = first  < p.tiles ? (p.tiles - first  + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  const uint32_t uP  = su(smem + SP_O  + wg * 16384);
  const uint32_t uXY = su(smem + SXY_O + wg * 16384);

  auto issueP = [&](int k) {
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullP + wg, 16384);
    load3(uP,        &p.mp, fullP + wg, 0,  i, j0);
    load3(uP + 8192, &p.mp, fullP + wg, 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, 16384);
    load3(uXY, &p.mprod, fullProd + wg, j0, i, 0);
  };

  if (issuer && nIter > 0) { issueP(0); issueProd(0); }

  auto releaseWin = [&](int wIdx) __attribute__((always_inline)) {
    const int sl = wIdx & 3;
    __syncwarp();
    if (lane == 0) barArrive(winEmpty + sl);
  };

  for (int k = 0; k < maxIter; ++k) {
    const bool active = k < nIter;
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const int wBase = 8 * k;
    if (active) {
      uint32_t pOrig[KS][4];
      float saY, sbY, vaY, vbY;
      {
        uint32_t g16[32];
        barWait(fullP + wg, k & 1);
        uint32_t af[KS][4];
        {
          const int m = lane >> 3, r8 = lane & 7;
          const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
          auto (&srcP)[KS][4] = [&]() -> uint32_t (&)[KS][4] { if constexpr (HACC) return af; else return pOrig; }();
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(srcP[ks][0]),"=r"(srcP[ks][1]),"=r"(srcP[ks][2]),"=r"(srcP[ks][3])
                         : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
          }

          float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const float a0 = tt3::lo(srcP[ks][0]), a1 = tt3::hi(srcP[ks][0]), a2 = tt3::lo(srcP[ks][2]), a3 = tt3::hi(srcP[ks][2]);
            const float b0 = tt3::lo(srcP[ks][1]), b1 = tt3::hi(srcP[ks][1]), b2 = tt3::lo(srcP[ks][3]), b3 = tt3::hi(srcP[ks][3]);
            sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
            sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
          }
          sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
          sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
          va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
          vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
          const float mA = sa * (1.f / 128.f), mB = sb * (1.f / 128.f);
          const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 128.f)), 0.f) + 1e-5f);
          const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            af[ks][0] = packH(fmaf(tt3::lo(srcP[ks][0]), rA, mArA), fmaf(tt3::hi(srcP[ks][0]), rA, mArA));
            af[ks][1] = packH(fmaf(tt3::lo(srcP[ks][1]), rB, mBrB), fmaf(tt3::hi(srcP[ks][1]), rB, mBrB));
            af[ks][2] = packH(fmaf(tt3::lo(srcP[ks][2]), rA, mArA), fmaf(tt3::hi(srcP[ks][2]), rA, mArA));
            af[ks][3] = packH(fmaf(tt3::lo(srcP[ks][3]), rB, mBrB), fmaf(tt3::hi(srcP[ks][3]), rB, mBrB));
            fenceR4(af[ks]);
          }
        }
        if (k == 0) barWait(wBarRes, 0);
        if constexpr (HACC) {
          uint32_t accH0[16], accH1[16];
          { const uint64_t dw = desc(su(sWg)); wgFence(); tt16Chain64h<8192>(accH0, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          { const uint64_t dw = desc(su(sWg) + 16384u); wgFence(); tt16Chain64h<8192>(accH1, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait1(); tt16FenceR16(accH0);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * nb + q)));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH0[2 * nb]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb]) : "r"(t0), "r"(0x38003800u));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH0[2 * nb + 1]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb + 1]) : "r"(t1), "r"(0x38003800u));
          }
          wgWait0(); tt16FenceR16(accH1);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * (8 + nb) + q)));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH1[2 * nb]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb]) : "r"(t0), "r"(0x38003800u));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH1[2 * nb + 1]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb + 1]) : "r"(t1), "r"(0x38003800u));
          }
        } else {
          float acc[32];
          { const uint64_t dw = desc(su(sWg)); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t v0 = tt3::pk(acc[4 * nb], acc[4 * nb + 1]), v1 = tt3::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * nb + q)));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %3;\n" : "=r"(h0) : "r"(v0), "r"(tt3::HALF2), "r"(gb));
            asm("tanh.approx." TT3_X2 " %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %2;\n" : "=r"(g16[2 * nb]) : "r"(t0), "r"(tt3::HALF2));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %3;\n" : "=r"(h1) : "r"(v1), "r"(tt3::HALF2), "r"(gb));
            asm("tanh.approx." TT3_X2 " %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %2;\n" : "=r"(g16[2 * nb + 1]) : "r"(t1), "r"(tt3::HALF2));
          }
          { const uint64_t dw = desc(su(sWg) + 16384u); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t v0 = tt3::pk(acc[4 * nb], acc[4 * nb + 1]), v1 = tt3::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * (8 + nb) + q)));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %3;\n" : "=r"(h0) : "r"(v0), "r"(tt3::HALF2), "r"(gb));
            asm("tanh.approx." TT3_X2 " %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb]) : "r"(t0), "r"(tt3::HALF2));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %3;\n" : "=r"(h1) : "r"(v1), "r"(tt3::HALF2), "r"(gb));
            asm("tanh.approx." TT3_X2 " %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn." TT3_X2 " %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb + 1]) : "r"(t1), "r"(tt3::HALF2));
          }
        }

        barWait(fullProd + wg, k & 1);
        {
          const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                         : "r"(uXY + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
          }
          float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
            const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
            sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
            sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
          }
          sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
          sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
          va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
          vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
          const float mA = sa * (1.f / 128.f), mB = sb * (1.f / 128.f);
          const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 128.f)), 0.f) + 1e-5f);
          const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            af[ks][0] = packH(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
            af[ks][1] = packH(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
            af[ks][2] = packH(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
            af[ks][3] = packH(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
            fenceR4(af[ks]);
          }
        }
        saY = 0.f; sbY = 0.f; vaY = 0.f; vbY = 0.f;
        barSync(1 + wg);
        if constexpr (HACC) {
          auto resHalfH = [&](int halfIdx, const uint32_t (&a16)[16]) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              const int npG = 4 * halfIdx + np;
              const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * npG + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
              const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
              uint32_t pr[4];
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                           : "=r"(pr[0]),"=r"(pr[1]),"=r"(pr[2]),"=r"(pr[3]) : "r"(addr) : "memory");
              uint32_t y[4];
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int nbL = 2 * np + h, nb = 8 * halfIdx + nbL;
                uint32_t boH, u0, u1, d0, d1;
                asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(boH) : "r"(su(sObH + 4 * nb + q)));
                asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u0) : "r"(a16[2 * nbL]), "r"(boH));
                asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u1) : "r"(a16[2 * nbL + 1]), "r"(boH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d0) : "r"(u0), "r"(g16[2 * nb]));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d1) : "r"(u1), "r"(g16[2 * nb + 1]));
                uint32_t b0 = tt3::fromH2(d0), b1 = tt3::fromH2(d1);
                asm("add.rn." TT3_X2 " %0, %1, %2;\n" : "=r"(y[2 * h]) : "r"(b0), "r"(pr[2 * h]));
                asm("add.rn." TT3_X2 " %0, %1, %2;\n" : "=r"(y[2 * h + 1]) : "r"(b1), "r"(pr[2 * h + 1]));
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
              pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
              const float a0 = tt3::lo(y[0]), a1 = tt3::hi(y[0]), a2 = tt3::lo(y[2]), a3 = tt3::hi(y[2]);
              const float b0 = tt3::lo(y[1]), b1 = tt3::hi(y[1]), b2 = tt3::lo(y[3]), b3 = tt3::hi(y[3]);
              saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
              sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
            }
          };
          uint32_t accH0[16], accH1[16];
          { const uint64_t dw = desc(su(sWo)); wgFence(); tt16Chain64h<8192>(accH0, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          { const uint64_t dw = desc(su(sWo) + 16384u); wgFence(); tt16Chain64h<8192>(accH1, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait1(); tt16FenceR16(accH0);
          resHalfH(0, accH0);
          wgWait0(); tt16FenceR16(accH1);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
          resHalfH(1, accH1);
        } else {
          auto resHalf = [&](int halfIdx, const float (&a32)[32]) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              const int npG = 4 * halfIdx + np;
              const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * npG + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
              const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
              uint32_t y[4];
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int nbL = 2 * np + h, nb = 8 * halfIdx + nbL;
                const float2 bo = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
                uint32_t u0 = tt3::pk(a32[4 * nbL] + bo.x, a32[4 * nbL + 1] + bo.y);
                uint32_t u1 = tt3::pk(a32[4 * nbL + 2] + bo.x, a32[4 * nbL + 3] + bo.y);
                asm("fma.rn." TT3_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(pOrig[npG][2 * h]));
                asm("fma.rn." TT3_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(pOrig[npG][2 * h + 1]));
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
              pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
              const float a0 = tt3::lo(y[0]), a1 = tt3::hi(y[0]), a2 = tt3::lo(y[2]), a3 = tt3::hi(y[2]);
              const float b0 = tt3::lo(y[1]), b1 = tt3::hi(y[1]), b2 = tt3::lo(y[3]), b3 = tt3::hi(y[3]);
              saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
              sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
            }
          };
          float acc[32];
          { const uint64_t dw = desc(su(sWo)); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
          resHalf(0, acc);
          { const uint64_t dw = desc(su(sWo) + 16384u); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
          resHalf(1, acc);
        }

        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.mp, uP, 0, i, j0); store3(&p.mp, uP + 8192u, 64, i, j0);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
      saY += __shfl_xor_sync(~0u, saY, 1); saY += __shfl_xor_sync(~0u, saY, 2);
      sbY += __shfl_xor_sync(~0u, sbY, 1); sbY += __shfl_xor_sync(~0u, sbY, 2);
      vaY += __shfl_xor_sync(~0u, vaY, 1); vaY += __shfl_xor_sync(~0u, vaY, 2);
      vbY += __shfl_xor_sync(~0u, vbY, 1); vbY += __shfl_xor_sync(~0u, vbY, 2);
      const float meanA = saY * (1.f / 128.f), meanB = sbY * (1.f / 128.f);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, vaY * (1.f / 128.f)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vbY * (1.f / 128.f)), 0.f) + 1e-5f);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        pOrig[ks][0] = packH(fmaf(tt3::lo(pOrig[ks][0]), rA, mArA), fmaf(tt3::hi(pOrig[ks][0]), rA, mArA));
        pOrig[ks][1] = packH(fmaf(tt3::lo(pOrig[ks][1]), rB, mBrB), fmaf(tt3::hi(pOrig[ks][1]), rB, mBrB));
        pOrig[ks][2] = packH(fmaf(tt3::lo(pOrig[ks][2]), rA, mArA), fmaf(tt3::hi(pOrig[ks][2]), rA, mArA));
        pOrig[ks][3] = packH(fmaf(tt3::lo(pOrig[ks][3]), rB, mBrB), fmaf(tt3::hi(pOrig[ks][3]), rB, mBrB));
        fenceR4(pOrig[ks]);
      }

      const int jA = j0 + 16 * wiw + g, jB = jA + 8;
      const float mA = (i < p.L && jA < p.L) ? (p.mask ? p.mask[(size_t)jA * p.L + i] : 1.f) : 0.f;
      const float mB = (i < p.L && jB < p.L) ? (p.mask ? p.mask[(size_t)jB * p.L + i] : 1.f) : 0.f;

      auto planes64H = [&](auto pcTag, uint32_t (&hacc)[16]) {
        constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
        tt16FenceR16(hacc);
        if constexpr (pc == 4) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + wg);
        }
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
        uint32_t pA[4], pB[4];
        auto maskBf = [&](uint32_t u) -> uint32_t {
          if constexpr (HACC) return p.bfMask == 0xffffffffu ? u : ((u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask);
          else return u;                      // (the rounding and the f16 sums both come with --approx)
        };
        auto gate2H = [](uint32_t p2, uint32_t g2, uint32_t hm) {
          uint32_t tv, r;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
          return packB(f.x, f.y);
        };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          pA[m] = gate2H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA);
          pB[m] = gate2H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
          pA[m] = maskBf(pA[m]); pB[m] = maskBf(pB[m]);
        }
        const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
        const uint32_t at = uXY + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * wiw) ^ (ch & 7u)) << 4);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
        if constexpr (pc == 3 || pc == 7) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            store3(&p.ma, uXY, j0, i, 64 * blk); store3(&p.mb, uXY + 8192u, j0, i, 64 * blk);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if constexpr (pc == 1) {     // (#647, ChatGPT 20:10: the next pair tile's load issued two plane groups earlier; only the pair write is outstanding here)
          if (issuer && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            issueP(k + 1);
          }
        }
      };

      auto p64Ring = [&](int u, uint32_t (&d)[16]) __attribute__((always_inline)) {
        const int wIdx = wBase + u, sl = wIdx & 3;
        const uint32_t ph = ((uint32_t)wIdx >> 2) & 1u;
        barWait(winFull + sl, ph);
        const uint64_t dd = desc(su(sWinR) + (uint32_t)sl * 16384u);
        wgFence(); tt16Chain64h<8192>(d, pOrig, (uint32_t)dd, (uint32_t)(dd >> 32)); wgCommit();
      };
      uint32_t accAH[16], accBH[16];
      p64Ring(0, accAH);
      p64Ring(1, accBH); wgWait1(); releaseWin(wBase + 0); planes64H(std::integral_constant<int, 0>{}, accAH);
      p64Ring(2, accAH); wgWait1(); releaseWin(wBase + 1); planes64H(std::integral_constant<int, 1>{}, accBH);
      p64Ring(3, accBH); wgWait1(); releaseWin(wBase + 2); planes64H(std::integral_constant<int, 2>{}, accAH);
      p64Ring(4, accAH); wgWait1(); releaseWin(wBase + 3); planes64H(std::integral_constant<int, 3>{}, accBH);
      p64Ring(5, accBH); wgWait1(); releaseWin(wBase + 4); planes64H(std::integral_constant<int, 4>{}, accAH);
      p64Ring(6, accAH); wgWait1(); releaseWin(wBase + 5); planes64H(std::integral_constant<int, 5>{}, accBH);
      p64Ring(7, accBH); wgWait1(); releaseWin(wBase + 6); planes64H(std::integral_constant<int, 6>{}, accAH);
      wgWait0(); releaseWin(wBase + 7);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(pOrig[ks]);
      planes64H(std::integral_constant<int, 7>{}, accBH);

      if (k + 1 < nIter) {
        if (issuer) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issueProd(k + 1);
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int wIdx = wBase + u, sl = wIdx & 3;
        barWait(winFull + sl, ((uint32_t)wIdx >> 2) & 1u);
        releaseWin(wIdx);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

