// triout8g.cuh - the triangle multiplication's output kernel making its own gate (sm_120 under 114 SMs; included by fp8pair.cu)
//
// triIn8K wrote the output gate's logits (128 bytes a pair) and triangleOutK, held up by memory, read them back. triOutG8K makes them
// from the pair rows it reads for the residual: triIn8K's LayerNorm, e4m3 products and roundings, then triangleOutK's centre norm,
// product and epilogue in their order: the same bytes. A block an SM stays: every weight resident, each warp walks tiles of 16
// positions of one row, four warps in step, no block barrier after the weights. -DLF_TRIOUT_G8=0: the two kernels as before
#pragma once
namespace f8k {
constexpr int TOG_WARPS = 8;
constexpr size_t TOG_WG = 32768, TOG_CN = TOG_WG + 16384, TOG_ROWS = TOG_CN + 1024, TOG_ROW = 4096 + 2048;    // Wout, the gate's weight, the centre norm, a warp's rows
static_assert(TOG_ROWS + TOG_WARPS * TOG_ROW == f8a::triOutG8Smem(), "fp8pair.h's size");
// prod [C][np][np]; Wo: Wout's 32-column tiles; Wg8: triIn8K's tiles from the gating linear on. direct: the logits go to e4m3 straight
// from f32 (triIn8K on the transposed pair), else by way of f16
__global__ void __launch_bounds__(TOG_WARPS * 32, 1) triOutG8K(const __nv_bfloat16* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wo, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const F8* __restrict__ Wg8, float alpha, __nv_bfloat16* __restrict__ pair, int n, int np, bool direct) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_TRIOUT_G8_SM89 && __CUDA_ARCH__ == 890)) && LF_P8_DEVICE      // (not LF_LN8's switch: this kernel has no other form)
  constexpr int C = 128, NTH = TOG_WARPS * 32, KS = C / 16, KG = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = reinterpret_cast<half*>(smem);                    // [4 tiles][C k][32 n], a row's 16-byte chunks ^ ((k >> 1) & 3)
  unsigned char* Wg = smem + TOG_WG;                           // [C n][C k], swx8
  float* cn = reinterpret_cast<float*>(smem + TOG_CN);         // scale, offset
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Ps = smem + TOG_ROWS + warp * TOG_ROW;        // the product's tile [row / 8][C][8 rows]
  unsigned char* Xs = Ps + 4096;                               // the pair's rows, normed: [16][C] e4m3, swx8
  auto wo = [](int k, int c) { return k * 32 + (c ^ (((k >> 1) & 3) << 3)); };
  for (int t = tid; t < 4 * C * 4; t += NTH) {
    const int k = t >> 2, c = (t & 3) * 8;                     // (k runs over the four tiles, whole rows of 32)
    cpAsync16(Ws + wo(k, c), Wo + (size_t)k * 32 + c, true);
  }
  for (int t = tid; t < C * (C / 16); t += NTH) {
    const int r = t >> 3, c = (t & 7) * 16;
    cpAsync16(Wg + swx8(r, c), Wg8 + (size_t)r * C + c, true);
  }
  if (tid < C) { cn[tid] = cnScale[tid]; cn[C + tid] = cnOffset[tid]; }
  cpCommit(); cpWait<0>();
  __syncthreads();
  float4 sc[8], of[8];
  ln8Weights(lnScale, lnOffset, lane, sc, of);
#pragma unroll
  for (int i = 0; i < 8; ++i) { sc[i].x *= XN_SCALE; sc[i].y *= XN_SCALE; sc[i].z *= XN_SCALE; sc[i].w *= XN_SCALE; of[i].x *= XN_SCALE; of[i].y *= XN_SCALE; of[i].z *= XN_SCALE; of[i].w *= XN_SCALE; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  auto turn = [&](uint32_t (&w)[4]) {                          // four lanes' column pairs to a lane's eight columns (fused256.cuh's triangleOutTranspose)
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };
  auto bf2 = [](uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); };
  const unsigned per = ((unsigned)n + 15) / 16, tiles = per * (unsigned)n;
  const size_t plane = (size_t)np * np;
  // four warps copy their four tiles' product together, whole 128-byte lines of a plane an instruction; the next four tiles' as soon as
  // these are in registers
  const int grp = warp >> 2, w4 = warp & 3, t4 = tid & 127, cw = (t4 & 7) >> 1, ch = t4 & 1;
  auto meet = [&] { asm volatile("barrier.cta.sync %0, 128;" :: "r"(1 + grp) : "memory"); };
  auto copy = [&](unsigned t0) {                               // t0: the first of the four
    const unsigned u = t0 + cw, ui = u / per;
    const bool ok = u < tiles;
    const __nv_bfloat16* src = prod + (ok ? (size_t)ui * np + (u - ui * per) * 16 + ch * 8 : 0) + (size_t)(t4 >> 3) * plane;
    unsigned char* dst = smem + TOG_ROWS + (grp * 4 + cw) * TOG_ROW + ch * 2048 + (t4 >> 3) * 16;
#pragma unroll
    for (int it = 0; it < C / 16; ++it) cpAsync16(dst + it * 256, src + (size_t)(it * 16) * plane, ok);
    cpCommit();
  };
  const unsigned step = gridDim.x * TOG_WARPS;
  unsigned t0 = blockIdx.x * TOG_WARPS + grp * 4;
  if (t0 < tiles) copy(t0);
  for (; t0 < tiles; t0 += step) {
    const unsigned t = t0 + w4, i = t / per, j0 = (t - i * per) * 16;       // positions (i, j0 ..)
    const int len = t >= tiles ? 0 : j0 + 16 > (unsigned)n ? n - (int)j0 : 16;
    __nv_bfloat16* pr = pair + (len ? ((size_t)i * n + j0) * C : 0);
    uint4 res[2][4] = {};                                      // rows g and g + 8, columns 32 q + 8 tig ..
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (g + 8 * h < len)
#pragma unroll
        for (int q = 0; q < 4; ++q) res[h][q] = *reinterpret_cast<const uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8);
    ln8Rows8<16, 1>([&](int r) {
        const bool ok = r < len;
        const __nv_bfloat16* x = pr + (ok ? r * C : 0);
        return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
      }, sc, of, 0, lane, [&](int r, int c, float4 y) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x, y.y), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z, y.w), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(Xs + swx8(r, c)) = (lo & 0xFFFFu) | hi << 16;
      });
    cpWait<0>();
    meet();
    uint32_t la[KG][4], xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KG; ++ks) ldA8(la[ks], Xs, 0, ks, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4t(xa[ks], Ps + ((lane >> 3) & 1) * 2048 + (ks * 16 + (lane & 7) + cl) * 16);
    meet();
    if (t0 + step < tiles) copy(t0 + step);
    if (!len) continue;
    // the centre norm, triangleOutK's 32-lane tree over the fragments: a lane has 32 of the 128 channels of rows g and g + 8
    float m[2], inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto sum = [&](auto f) {
        float s[2][2][2] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
          for (int e = 0; e < 2; ++e) { const float2 v = bf2(xa[ks][h + 2 * e]); s[ks & 1][e][0] = f(s[ks & 1][e][0], v.x); s[ks & 1][e][1] = f(s[ks & 1][e][1], v.y); }
        float a = (s[0][0][0] + s[1][0][0]) + (s[0][1][0] + s[1][1][0]), b = (s[0][0][1] + s[1][0][1]) + (s[0][1][1] + s[1][1][1]);
        a += __shfl_xor_sync(~0u, a, 2); b += __shfl_xor_sync(~0u, b, 2);
        a += __shfl_xor_sync(~0u, a, 1); b += __shfl_xor_sync(~0u, b, 1);
        return a + b;
      };
      const float mean = sum([](float s, float v) { return s + v; }) / C;
      m[h] = mean;
      inv[h] = rsqrtf(sum([=](float s, float v) { const float d = v - mean; return fmaf(d, d, s); }) / C + 1e-5f);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = ks * 16 + e * 8 + tig * 2;
        const float2 s = *reinterpret_cast<const float2*>(cn + k), o = *reinterpret_cast<const float2*>(cn + C + k);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = bf2(xa[ks][h + 2 * e]);
          const half2 y = __floats2half2_rn((v.x - m[h]) * inv[h] * s.x + o.x, (v.y - m[h]) * inv[h] * s.y + o.y);
          xa[ks][h + 2 * e] = *reinterpret_cast<const uint32_t*>(&y);
        }
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {                              // 32 output columns
      float gl[4][4] = {}, acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < KG; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4];
          ldB8(f, Wg, q * 32 + e * 16, ks, lane);
          mma8f(gl[2 * e], la[ks], f[0], f[1]); mma8f(gl[2 * e + 1], la[ks], f[2], f[3]);
        }
      uint32_t gw[4];                                          // column pair: row g low, row g + 8 high
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = gl[s][e] * alpha;
        uint32_t lo, hi;
        if (direct) {
          lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0], v[1]), __NV_SATFINITE, __NV_E4M3);
          hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2], v[3]), __NV_SATFINITE, __NV_E4M3);
        } else {
          const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
          lo = h2e4(*reinterpret_cast<const uint32_t*>(&a)); hi = h2e4(*reinterpret_cast<const uint32_t*>(&b));
        }
        gw[s] = (lo & 0xFFFFu) | hi << 16;
      }
      turn(gw);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4];
          ldsm4t(f, Ws + q * C * 32 + wo(ks * 16 + kl, e * 16 + cl));
          mma16816(acc[2 * e], xa[ks], f[0], f[1]); mma16816(acc[2 * e + 1], xa[ks], f[2], f[3]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];                                     // [e][s]: column 2 s + e of the lane's eight
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
          turn(ov[e]);
        }
        if (g + 8 * h >= len) continue;
        const uint32_t ps[4] = {res[h][q].x, res[h][q].y, res[h][q].z, res[h][q].w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(h ? gw[s] >> 16 : gw[s] & 0xFFFFu), __NV_E4M3);
          const float2 l = __half22float2(*reinterpret_cast<const half2*>(&r));
          float2 v = bf2(ps[s]);
          v.x += __uint_as_float(ov[0][s]) * sigmH(l.x); v.y += __uint_as_float(ov[1][s]) * sigmH(l.y);
          const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    __syncwarp();                                              // (every lane's fragments read before the next tile's rows)
  }
#endif
}
}  // namespace f8k
