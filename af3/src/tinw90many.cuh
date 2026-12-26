// tinw90many.cuh - the wide 8-bit triangle input (tinw90Fp8K256PP) with three consumer warpgroups on one stream of weights in place of two:
// the same products, sums and stores, so the same bytes. The weights (five times the pair's channels) come from L2 again for every item;
// 192 rows an item in place of 128 bring them a third less often, and a third warpgroup shares the scaling, gating and storing that the
// products wait for. A 128-column weight tile at a time: 64 sums a thread, 128 x 128 slots. (tinw90_tu.cu's: after tinw90.cuh.)
#pragma once
namespace tinw90 {
template <int C, int NW = 3> struct LayMany {
  static constexpr int KC = (C + 127) / 128, NAB = C / 32, NT = NAB + KC, NTH = 128 * (NW + 1), SLOT = 16384, SLAB = NW * 8192;
  static constexpr int X = KC * SLAB, OUT = NW * 4096;
  static constexpr int NSL = (232448 - 1024 - 256 - X - OUT) / SLOT < 8 ? (232448 - 1024 - 256 - X - OUT) / SLOT : 8;
  static constexpr int SMEM = 1024 + X + NSL * SLOT + OUT + 256;
  static_assert(NSL >= 3 && SMEM <= 232448, "tinw90ManyK shared memory");
};

template <int C, bool T2_E8, int NW = 3>
__global__ void __launch_bounds__(LayMany<C, NW>::NTH, 1) tinw90ManyK(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayMany<C, NW>;
  constexpr int KC = L::KC, NSL = L::NSL, SLOT = L::SLOT, NSL64 = C / 64;
  const int NL = L::NT - p.idle, LIVE = L::NAB - p.idle;      // (the weight tiles read, and those of them that are planes)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sA = smem;                                         // NW x 64 rows of KC x 128 e4m3, 128 channels after 128 channels
  uint8_t* sW = sA + L::X;
  uint8_t* sO0 = sW + NSL * SLOT;
  uint64_t* wFull = reinterpret_cast<uint64_t*>(sO0 + L::OUT);
  uint64_t* wEmpty = wFull + NSL;
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int items = (p.rowTiles + NW - 1) / NW;
  const int count = items > (int)blockIdx.x ? (items - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (tid == 0) {
      uint32_t w = 0;
      for (int it = 0; it < count; ++it) {
        for (int tt = 0; tt < NL; ++tt) {
          const int t = tt < LIVE ? tt : tt + p.idle;
#pragma unroll
          for (int ks = 0; ks < KC; ++ks, ++w) {
            const uint32_t s = w % NSL, u = w / NSL;
            if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
            barExpect(wFull + s, (uint32_t)SLOT);
            tma3(su(sW) + s * SLOT, &p.mw, wFull + s, ks * 128, t * 128);
          }
        }
      }
    }
    __syncwarp();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2;
  const uint32_t sA_u = su(sA) + (uint32_t)(wg * 8192), sW_u = su(sW);
  uint16_t* sOa = reinterpret_cast<uint16_t*>(sO0 + wg * 4096);
  const float inv = 1.f / (16.f * scaleOf(p.mxBits));
  const int rowInW = lane >> 3, sub = lane & 7;
  auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
  auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };

  uint32_t w = 0;
  for (int it = 0; it < count; ++it) {
    const long long row0 = ((long long)((int)blockIdx.x + it * (int)gridDim.x) * NW + wg) * 64;
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    auto maskOf = [&](long long qq) -> float {
      if (qq >= p.pp) return 0.f;
      const unsigned u = (unsigned)qq, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
      if (i >= (unsigned)p.n || j >= (unsigned)p.n) return 0.f;
      return p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f;
    };
    const float m0 = maskOf(qa), m1 = maskOf(qb);

#pragma unroll 1
    for (int r4 = 0; r4 < 16; r4 += 4) {
      const uint32_t trow = (uint32_t)(16 * warp + r4 + rowInW);
      const long long qq = row0 + (long long)trow;
      const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
      const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
      const __nv_bfloat16* rp = p.pair + (p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj)) * C;
      uint4 raw[NSL64];
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl)
        raw[sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
      float sm1 = 0.f, ss = 0.f;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t v[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v0 = bflo(v[k]), v1 = bfhi(v[k]);
          sm1 += v0 + v1;
          ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
        ss  += __shfl_xor_sync(0xffffffffu, ss, o);
      }
      const float mean = sm1 * (1.f / (float)C);
      const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
      const float nmr = -mean * rstd;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
        const uint32_t cb = h64 * 64u + (uint32_t)(sub << 3);
        const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
        uint32_t q0 = 0u, q1 = 0u;
        if (ok) {
          const int ch = sl * 64 + (sub << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
          auto q2 = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
            return e8x2(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba) * 16.f,
                        fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb) * 16.f);
          };
          q0 = q2(raw[sl].x, g0.x, g0.y, b0.x, b0.y) | (q2(raw[sl].y, g0.z, g0.w, b0.z, b0.w) << 16);
          q1 = q2(raw[sl].z, g1.x, g1.y, b1.x, b1.y) | (q2(raw[sl].w, g1.z, g1.w, b1.z, b1.w) << 16);
        }
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + s128 * (uint32_t)L::SLAB + off), "r"(q0), "r"(q1) : "memory");
      }
      if constexpr (NSL64 & 1) {
        const uint32_t cb = 64u + (uint32_t)(sub << 3);
        const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + (uint32_t)((KC - 1) * L::SLAB) + off), "r"(0u), "r"(0u) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);

#pragma unroll 1
    for (int tt = 0; tt < NL; ++tt) {
      const int t = tt < LIVE ? tt : tt + p.idle;
      float acc[64];
#pragma unroll
      for (int ks = 0; ks < KC; ++ks, ++w) {
        const uint32_t s = w % NSL;
        barWait(wFull + s, (w / NSL) & 1);
        wgFence();
        const uint64_t da = desc(sA_u + (uint32_t)(ks * L::SLAB)), db = desc(sW_u + s * SLOT);
        if (ks == 0) slab<true, 0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
        else if (LF_TRI_KTAIL && (C & 127) && ks == KC - 1) slab<false, 0, 1>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
        else slab<false, 0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
        wgCommit();
        if (ks) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(wEmpty + (w - 1) % NSL);
        }
      }
      wgWait0();
      fenceF(acc);
      if (lane == 0) barArrive(wEmpty + (w - 1) % NSL);
      if (row0 < p.pp) store8_256<C, T2_E8>(p, acc, inv, m0, m1, row0, t, wg, sOa);
    }
  }
#endif
}
}  // namespace tinw90
