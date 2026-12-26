// ginw90.cuh - Hopper (sm_90a) wide-pair grid-attention input projection (C = 384, 512; NQ = 4*C):
// OpenDDE (C=384, heads=12, D=32), OpenDDE-v2 (C=512, heads=8, D=64), IntelliFold-2 (C=512, heads=8, D=64).
// Fuses bf16 LayerNorm (row or transposed column) + e4m3 wgmma Q/K/V/G projection + gate bias + pair bias layout
// into one persistent TMA+wgmma kernel, optionally writing K8/Q8/G8 directly into flash90's gated e4m3 path.
// Controls: AF3_GINW90=0 disables; AF3_GINW90_Q8=0 writes f16 Q/K/V/G instead of e4m3 Q/K/G + f16 V.
#pragma once
#include "tu_common.cuh"

namespace ginw90 {
#ifndef LF_GIN_KTAIL
#define LF_GIN_KTAIL 1
#endif

constexpr int BM = 128, BN = 128, BK = 128;
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);
constexpr int NSLOT = 6, SLOT_BYTES = BN * BK;          // 6 x 16 KB = 96 KB weight ring
constexpr int STG_BUF = 8192, STG_N = 3;                // 3-deep 8 KB staging ring per compute WG (48 KB total)
constexpr int STAGE_BYTES = NCWG * STG_N * STG_BUF;
constexpr int MAX_HEADS = 16;

template <int C> __host__ __device__ constexpr int smemBytes() {
  constexpr int CP = (C + 127) & ~127;
  return BM * CP + NSLOT * SLOT_BYTES + STAGE_BYTES + 2 * C * 4 + 256;
}
static_assert(smemBytes<320>() <= 232448 && smemBytes<384>() <= 232448 &&
              smemBytes<448>() <= 232448 && smemBytes<512>() <= 232448, "ginw90 shared memory");

#include "q16bytes.h"
struct Params {
  CUtensorMap tm_w;
  CUtensorMap tm_o;
  CUtensorMap tm_o8;
  CUtensorMap tm_wb;
  const __nv_bfloat16* pair;
  const float* gamma;
  const float* beta;
  const float* qb;
  half* bias;
  const unsigned* mxQBits;
  const unsigned* mxBBits;
  float qScaleLog2e;
  float vs = 1.f;            // (V written as vs x V: flash90's 16-bit sums of the gated 4 x 4 kernel)
  size_t q0, rows, wRows;
  int n, heads, stride, tiles;
  bool tr, swap;
  CUtensorMap tm_vt;           // (PACK: the values' halves of the blocks, as words [block][4][512], a 4 KB box: two heads)
  uint8_t* kvPack = nullptr;
  float q8s = 0.f;             // (LF_Q16_BYTES: ginw90F16K256 with f16 sums stores the queries times this, and the gates times 16, as e4m3, tm_vt, in the 8-bit mode's places)
};

#if !defined(LF_AF3_MAIN_TU)
#define GW90_DEVI __device__ __forceinline__
GW90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
GW90_DEVI uint32_t swz128(uint32_t r, uint32_t cb) { return r * 128u + (cb ^ ((r & 7u) << 4)); }
GW90_DEVI uint64_t smem_desc128(uint32_t s) { return ((uint64_t)(s >> 4) & 0x3fffULL) | (64ULL << 32) | (1ULL << 62); }
GW90_DEVI float bflo(uint32_t u) { return __uint_as_float(u << 16); }
GW90_DEVI float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
GW90_DEVI uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
GW90_DEVI float scaleOf(const unsigned* bits) {
  float mx = __uint_as_float(__ldg(bits));
  return mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
}
GW90_DEVI float2 lds64f(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
GW90_DEVI uint32_t cvt_e4x2(float a, float b) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
}
GW90_DEVI void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt) : "memory"); }
GW90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
GW90_DEVI void mbar_expect(uint64_t* b, uint32_t nb) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(nb) : "memory"); }
GW90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory"); }
GW90_DEVI void mbar_wait(uint64_t* b, uint32_t ph) {
  uint32_t a = smem_u32(b);
  asm volatile("{\n.reg .pred p;\nL_WAIT:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1, 10000000;\n@!p bra L_WAIT;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
// (barrier.cta, not bar.sync: bar.sync is the .aligned form, which PTX allows only when every thread of the block runs it)
GW90_DEVI void named_bar_sync(int id, int cnt) { asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
GW90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
GW90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
GW90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
GW90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
GW90_DEVI void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> GW90_DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> GW90_DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
GW90_DEVI void prefetch_map(const CUtensorMap* tm) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(tm)); }
GW90_DEVI void tma_load_3d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
GW90_DEVI void tma_store_3d(const CUtensorMap* tm, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(tm), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
GW90_DEVI void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
GW90_DEVI void tma_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory"); }
GW90_DEVI void tma_wait_all() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
GW90_DEVI void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
GW90_DEVI void bulk_store(uint64_t d, uint32_t s, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(d), "r"(s), "r"(bytes) : "memory");
}
template <int N> GW90_DEVI void fence_regs(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int OA, int OB, int SD>
GW90_DEVI void mma128s8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, %70, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4), "n"(SD));
}
template <int FIRST>
GW90_DEVI void chunk128s8(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma256s8(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk256s8(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
// (the K tail of a C % 128 == 64 width - Mol-1's 320 and 448: sX's upper 64 channels of the last slab are stored as zeros
//  and the W boxes past C are TMA zero fill, so offsets 64 and 96 add exact zeros; skipped - KITE)
GW90_DEVI void chunk256s8Half(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma16s8(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk16s8(float (&acc)[8], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma16s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma16s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma128f16(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk128f16(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128f16<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma128f16<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128f16<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128f16<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma256f16(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk256f16(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256f16<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256f16<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256f16<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256f16<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma256f16h(uint32_t (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk256f16h(uint32_t (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256f16h<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256f16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256f16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256f16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
GW90_DEVI void fence_regs_u64(uint32_t (&d)[64]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
    "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
    "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
    "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
    "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
    "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
    "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63]) :: "memory");
}
template <int OA, int OB, int SD>
GW90_DEVI void mma16f16(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk16f16(float (&acc)[8], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma16f16<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma16f16<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma16f16<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma16f16<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
#endif

template <int C, bool K8Q8>
__global__ void __launch_bounds__(NTHR, 1) ginw90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int CP = (C + 127) & ~127;  // 384 (320/384) or 512 (448/512)
  constexpr int KC = CP / 128;          // 3 or 4
  constexpr int Q_NB = CP / 128;        // 3 or 4 blocks per Q/K/V/G section
  constexpr int NB = 4 * Q_NB;          // 12 or 16
  constexpr int E_PER_LANE = C / 32;    // 10, 12, 14, or 16
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 48/64 KB: KC slabs of [128 rows][128 ch] e4m3
  uint8_t* sW = sX + BM * CP;                             // 6 x 16 KB = 96 KB weight ring
  uint8_t* sStage = sW + NSLOT * SLOT_BYTES;              // 2 x 3 x 8 KB = 48 KB staging ring
  float* sG = reinterpret_cast<float*>(sStage + STAGE_BYTES);
  float* sB = sG + C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + C);
  uint64_t *wFull = bars, *wEmpty = bars + NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < C; i += NTHR) { sG[i] = 16.f * p.gamma[i]; sB[i] = 16.f * p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) prefetch_map(&p.tm_o8);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSLOT; const uint32_t u = w / NSLOT;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, SLOT_BYTES);
            tma_load_3d(sW + s * SLOT_BYTES, &p.tm_w, wFull + s, 128 * kc, 128 * b, 0);
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * 0.25f), invK = inv * 4.f, invG = inv * 16.f;
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0, eb = 0, ordStep = 0;

  float gm[E_PER_LANE], bt[E_PER_LANE];
  if constexpr (C == 512) {
    const uint32_t c0 = (uint32_t)(lane << 3), c1 = 256u + c0;
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const float2 g0 = lds64f(smem_u32(sG) + 4u * (c0 + e)), b0 = lds64f(smem_u32(sB) + 4u * (c0 + e));
      const float2 g1 = lds64f(smem_u32(sG) + 4u * (c1 + e)), b1 = lds64f(smem_u32(sB) + 4u * (c1 + e));
      gm[e] = g0.x; gm[e + 1] = g0.y; bt[e] = b0.x; bt[e + 1] = b0.y;
      gm[8 + e] = g1.x; gm[9 + e] = g1.y; bt[8 + e] = b1.x; bt[9 + e] = b1.y;
    }
  } else if constexpr (C == 320 || C == 448) {
    constexpr int NSL64 = C / 64;
#pragma unroll
    for (int sl = 0; sl < NSL64; ++sl) {
      const uint32_t ch = (uint32_t)(sl * 64 + lane * 2);
      const float2 g0 = lds64f(smem_u32(sG) + 4u * ch), b0 = lds64f(smem_u32(sB) + 4u * ch);
      gm[2 * sl + 0] = g0.x; gm[2 * sl + 1] = g0.y;
      bt[2 * sl + 0] = b0.x; bt[2 * sl + 1] = b0.y;
    }
  } else {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const uint32_t ch = (uint32_t)(sl * 128 + lane * 4);
      const float2 g0 = lds64f(smem_u32(sG) + 4u * (ch + 0)), b0 = lds64f(smem_u32(sB) + 4u * (ch + 0));
      const float2 g1 = lds64f(smem_u32(sG) + 4u * (ch + 2)), b1 = lds64f(smem_u32(sB) + 4u * (ch + 2));
      gm[4 * sl + 0] = g0.x; gm[4 * sl + 1] = g0.y; bt[4 * sl + 0] = b0.x; bt[4 * sl + 1] = b0.y;
      gm[4 * sl + 2] = g1.x; gm[4 * sl + 3] = g1.y; bt[4 * sl + 2] = b1.x; bt[4 * sl + 3] = b1.y;
    }
  }

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 4-row batched LayerNorm into swizzled e4m3 sX (x16)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][E_PER_LANE], s[4], ss[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const size_t qq = base + u4 + k;
          size_t src = p.q0 + qq;
          if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
          const bool ok = qq < p.rows;
          const __nv_bfloat16* rp = p.pair + src * C;
          if constexpr (C == 512) {
            const uint4 x0 = ok ? __ldg(reinterpret_cast<const uint4*>(rp + (lane << 3))) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = ok ? __ldg(reinterpret_cast<const uint4*>(rp + 256 + (lane << 3))) : make_uint4(0u, 0u, 0u, 0u);
            v[k][0] = bflo(x0.x); v[k][1] = bfhi(x0.x); v[k][2] = bflo(x0.y); v[k][3] = bfhi(x0.y);
            v[k][4] = bflo(x0.z); v[k][5] = bfhi(x0.z); v[k][6] = bflo(x0.w); v[k][7] = bfhi(x0.w);
            v[k][8] = bflo(x1.x); v[k][9] = bfhi(x1.x); v[k][10] = bflo(x1.y); v[k][11] = bfhi(x1.y);
            v[k][12] = bflo(x1.z); v[k][13] = bfhi(x1.z); v[k][14] = bflo(x1.w); v[k][15] = bfhi(x1.w);
          } else if constexpr (C == 320 || C == 448) {
            constexpr int NSL64 = C / 64;
#pragma unroll
            for (int sl = 0; sl < NSL64; ++sl) {
              const uint32_t u = ok ? __ldg(reinterpret_cast<const uint32_t*>(rp + sl * 64 + (lane << 1))) : 0u;
              v[k][2 * sl] = bflo(u); v[k][2 * sl + 1] = bfhi(u);
            }
          } else {
            const uint2 x0 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + (lane << 2))) : make_uint2(0u, 0u);
            const uint2 x1 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + 128 + (lane << 2))) : make_uint2(0u, 0u);
            const uint2 x2 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + 256 + (lane << 2))) : make_uint2(0u, 0u);
            v[k][0] = bflo(x0.x); v[k][1] = bfhi(x0.x); v[k][2] = bflo(x0.y); v[k][3] = bfhi(x0.y);
            v[k][4] = bflo(x1.x); v[k][5] = bfhi(x1.x); v[k][6] = bflo(x1.y); v[k][7] = bfhi(x1.y);
            v[k][8] = bflo(x2.x); v[k][9] = bfhi(x2.x); v[k][10] = bflo(x2.y); v[k][11] = bfhi(x2.y);
          }
          s[k] = 0.f; ss[k] = 0.f;
#pragma unroll
          for (int e = 0; e < E_PER_LANE; ++e) { s[k] += v[k][e]; ss[k] = fmaf(v[k][e], v[k][e], ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
            ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
          }
        }
        float r[4], nmr[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float mean = s[k] * (1.f / C);
          r[k] = rsqrtf(fmaxf(ss[k] * (1.f / C) - mean * mean, 0.f) + 1e-5f);
          nmr[k] = -mean * r[k];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + k);
          if constexpr (C == 512) {
            const uint32_t slab0 = (uint32_t)(lane >> 4), cb = (uint32_t)((lane & 15) * 8);
            const uint32_t w0 = cvt_e4x2(fmaf(fmaf(v[k][0], r[k], nmr[k]), gm[0], bt[0]), fmaf(fmaf(v[k][1], r[k], nmr[k]), gm[1], bt[1])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][2], r[k], nmr[k]), gm[2], bt[2]), fmaf(fmaf(v[k][3], r[k], nmr[k]), gm[3], bt[3])) << 16);
            const uint32_t w1 = cvt_e4x2(fmaf(fmaf(v[k][4], r[k], nmr[k]), gm[4], bt[4]), fmaf(fmaf(v[k][5], r[k], nmr[k]), gm[5], bt[5])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][6], r[k], nmr[k]), gm[6], bt[6]), fmaf(fmaf(v[k][7], r[k], nmr[k]), gm[7], bt[7])) << 16);
            const uint32_t w2 = cvt_e4x2(fmaf(fmaf(v[k][8], r[k], nmr[k]), gm[8], bt[8]), fmaf(fmaf(v[k][9], r[k], nmr[k]), gm[9], bt[9])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][10], r[k], nmr[k]), gm[10], bt[10]), fmaf(fmaf(v[k][11], r[k], nmr[k]), gm[11], bt[11])) << 16);
            const uint32_t w3 = cvt_e4x2(fmaf(fmaf(v[k][12], r[k], nmr[k]), gm[12], bt[12]), fmaf(fmaf(v[k][13], r[k], nmr[k]), gm[13], bt[13])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][14], r[k], nmr[k]), gm[14], bt[14]), fmaf(fmaf(v[k][15], r[k], nmr[k]), gm[15], bt[15])) << 16);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + slab0 * 16384u + off), "r"(w0), "r"(w1) : "memory");
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (slab0 + 2u) * 16384u + off), "r"(w2), "r"(w3) : "memory");
          } else if constexpr (C == 320 || C == 448) {
            constexpr int NSL64 = C / 64;
#pragma unroll
            for (int sl = 0; sl < NSL64; ++sl) {
              const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
              const uint32_t cb = h64 * 64u + (uint32_t)(lane << 1);
              const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
              const uint16_t e2 = (uint16_t)cvt_e4x2(
                  fmaf(fmaf(v[k][2 * sl + 0], r[k], nmr[k]), gm[2 * sl + 0], bt[2 * sl + 0]),
                  fmaf(fmaf(v[k][2 * sl + 1], r[k], nmr[k]), gm[2 * sl + 1], bt[2 * sl + 1]));
              asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(sX_u + s128 * 16384u + off), "h"(e2) : "memory");
            }
            {
              const uint32_t cb = 64u + (uint32_t)(lane << 1);
              const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
              asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(sX_u + (uint32_t)(KC - 1) * 16384u + off), "h"((uint16_t)0) : "memory");
            }
          } else {
            const uint32_t cb = (uint32_t)(lane * 4);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) {
              const uint32_t wv =
                  cvt_e4x2(fmaf(fmaf(v[k][4 * sl + 0], r[k], nmr[k]), gm[4 * sl + 0], bt[4 * sl + 0]),
                           fmaf(fmaf(v[k][4 * sl + 1], r[k], nmr[k]), gm[4 * sl + 1], bt[4 * sl + 1])) |
                  (cvt_e4x2(fmaf(fmaf(v[k][4 * sl + 2], r[k], nmr[k]), gm[4 * sl + 2], bt[4 * sl + 2]),
                            fmaf(fmaf(v[k][4 * sl + 3], r[k], nmr[k]), gm[4 * sl + 3], bt[4 * sl + 3])) << 16);
              asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(wv) : "memory");
            }
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne = [&](float (&a)[64]) {
      const int s0 = w % NSLOT;
      mbar_wait(wFull + s0, (w / NSLOT) & 1);
      wgmma_fence();
      chunk128s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT_BYTES)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSLOT, ps = (w - 1) % NSLOT;
        mbar_wait(wFull + s, (w / NSLOT) & 1);
        wgmma_fence();
        chunk128s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT_BYTES)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSLOT); }
    };

    auto epilogue8 = [&](float (&acc)[64], int b, int kind) {
      fence_regs(acc);
      uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
      ++eb;
      const uint32_t sb_u = smem_u32(sbuf);
      const float sc = (kind == 0) ? invQ : (kind == 1 ? invK : invG);
      const int gateOff = 128 * (b - 3 * Q_NB);
      uint32_t pA[8], pB[8];
#pragma unroll
      for (int c = 0; c < 16; c += 2) {
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        if (kind == 2 && p.qb) {
          const int gCol = gateOff + 8 * c + 4 * q;
          if (gCol < C) {
            const float4 bv = *reinterpret_cast<const float4*>(p.qb + gCol);
            b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
          }
        }
        const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * c], sc, b0), fmaf(acc[4 * c + 1], sc, b1));
        const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * c + 2], sc, b0), fmaf(acc[4 * c + 3], sc, b1));
        const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (c + 1)], sc, b2), fmaf(acc[4 * (c + 1) + 1], sc, b3));
        const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (c + 1) + 2], sc, b2), fmaf(acc[4 * (c + 1) + 3], sc, b3));
        pA[c >> 1] = eA0 | (eA1 << 16);
        pB[c >> 1] = eB0 | (eB1 << 16);
      }
      // gridByteColumn placed both pairs on the lane that stores them (H100A 081b0ca).
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
        stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                pA[2 * c2], pB[2 * c2], pA[2 * c2 + 1], pB[2 * c2 + 1]);
      }
      fence_proxy_async();
      if (elect) tma_wait_read1();
      named_bar_sync(bar, 128);
      const int col8 = (kind == 0) ? (128 * b) : (kind == 1 ? (2 * C + 128 * (b - Q_NB)) : (6 * C + 128 * (b - 3 * Q_NB)));
      if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
    };

    auto epilogue16 = [&](float (&acc)[64], int b, bool checkGate) {
      fence_regs(acc);
      const int sec = b / Q_NB, locB = b - sec * Q_NB;
      const bool gate = checkGate && p.qb && sec == 3;
      const int gateOff = 128 * locB;
      const int outCol0 = sec * C + 128 * locB;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (128 * locB + 64 * h >= C) break;
        uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * cc + 2 * q);
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], inv, b0), fmaf(acc[4 * cc + 1], inv, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], inv, b0), fmaf(acc[4 * cc + 3], inv, b1));
        }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, outCol0 + 64 * h, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias = [&](float (&acc)[64]) {
      fence_regs(acc);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    float acc[64];
    if (row0 < p.wRows) {
      if constexpr (K8Q8) {
#pragma unroll 1
        for (int b = 0; b < Q_NB; ++b) { runOne(acc); epilogue8(acc, b, 0); }
#pragma unroll 1
        for (int b = Q_NB; b < 2 * Q_NB; ++b) { runOne(acc); epilogue8(acc, b, 1); }
#pragma unroll 1
        for (int b = 2 * Q_NB; b < 3 * Q_NB; ++b) { runOne(acc); epilogue16(acc, b, false); }
#pragma unroll 1
        for (int b = 3 * Q_NB; b < NB; ++b) { runOne(acc); epilogue8(acc, b, 2); }
      } else {
#pragma unroll 1
        for (int b = 0; b < NB; ++b) { runOne(acc); epilogue16(acc, b, true); }
      }
    }
    if (p.bias) { runOne(acc); storeBias(acc); }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

constexpr int SLOT8_256 = 256 * 128; // 32 KB per 256x128 e4m3 weight slot
constexpr int NSL8_256 = 4, STGN8_256 = 2;
template <int C> __host__ __device__ constexpr int smemBytes8_256() {
  constexpr int CP = (C + 127) & ~127;
  return BM * CP + NSL8_256 * SLOT8_256 + NCWG * STGN8_256 * STG_BUF + 256;
}
static_assert(smemBytes8_256<320>() <= 232448 && smemBytes8_256<384>() <= 232448 &&
              smemBytes8_256<448>() <= 232448 && smemBytes8_256<512>() <= 232448, "ginw90 e8 256 shared memory");

// 8-bit Hopper WGMMA (m64n256k32.f32.e4m3.e4m3 + m64n16k32 bias, zero section padding, 8-lane LDG.128/STS.64 LN).
// PACK (--approx, the gated 4 x 4 attention): a tile is 64 keys of one row, not 64 pairs in line. Keys and values go to the attention's own
// 16 KB blocks, [row / 4][key tile][head]: four rows' e4m3 keys x4, then their e4m3 values / 16, transposed. Queries and gates: [pair][2 C] e4m3.
template <int C, bool K8Q8, bool PP = false, bool PACK = false>
__global__ void __launch_bounds__(NTHR, 1) ginw90K256(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int CP = (C + 127) & ~127;
  constexpr int KC = CP / 128;          // 3 or 4 slabs of [128][128] e4m3 (16 KB each)
  constexpr int NSL64 = C / 64;         // 5, 6, 7, or 8
  constexpr int NB = (4 * C) / 256;     // 5, 6, 7, or 8 exact 256-col blocks (zero padding!)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 48/64 KB
  uint8_t* sW = sX + BM * CP;                               // 4 x 32 KB = 128 KB
  uint8_t* sStage = sW + NSL8_256 * SLOT8_256;              // 2 x 2 x 8 KB = 32 KB
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + NCWG * STGN8_256 * STG_BUF);
  uint64_t *wFull = bars, *wEmpty = bars + NSL8_256, *order = wEmpty + NSL8_256;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL8_256; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    if constexpr (PP) { mbar_init(order + 0, 1); mbar_init(order + 1, 1); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) { prefetch_map(&p.tm_o8); }
    if (p.bias) { prefetch_map(&p.tm_wb); }
    if constexpr (PACK) { prefetch_map(&p.tm_vt); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      if constexpr (PP) { mbar_arrive(order + 0); }
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
          const bool isB = (b == NB);
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL8_256; const uint32_t u = w / NSL8_256;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            if (isB) {
              mbar_expect(wFull + s, 2048u);
              tma_load_3d(sW + s * SLOT8_256, &p.tm_wb, wFull + s, 128 * kc, 0, 0);
            } else {
              mbar_expect(wFull + s, SLOT8_256);
              tma_load_3d(sW + s * SLOT8_256, &p.tm_w, wFull + s, 128 * kc, 256 * b, 0);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * 0.25f), invK = inv * 4.f, invG = inv * 16.f;
  const float invV = PACK ? inv * 0.0625f : K8Q8 ? inv * p.vs : inv;   // (with 8-bit Q, K and G this store writes V alone)
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0, eb = 0, ordStep = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    const unsigned KT = (n + 63u) / 64u, wt = (unsigned)(wg0 >> 6), prow = PACK ? wt / KT : 0u, kt = PACK ? wt - prow * KT : 0u;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 8-lane/row LDG.128 -> STS.64 fused bf16->e4m3 LayerNorm (4 rows/warp in parallel, zero STS.16!)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        bool ok = qq < p.rows;
        if constexpr (PACK) {
          const unsigned tok = kt * 64u + 16u * wiw + u4 + sg;
          ok = tok < n && prow < n;
          src = p.tr ? (size_t)tok * n + prow : (size_t)prow * n + tok;
        } else if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[NSL64][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t w0 = cvt_e4x2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x) * 16.f, fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z) * 16.f, fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w) * 16.f) << 16);
          const uint32_t w1 = cvt_e4x2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x) * 16.f, fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z) * 16.f, fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w) * 16.f) << 16);
          const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
          const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
          const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + s128 * 16384u + off), "r"(w0), "r"(w1) : "memory");
        }
        if constexpr (C == 320 || C == 448) {
          const uint32_t cbz = 64u + (uint32_t)(slane << 3);
          const uint32_t offz = swz128(trow, cbz & ~15u) + (cbz & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + (uint32_t)(KC - 1) * 16384u + offz), "r"(0u), "r"(0u) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne256 = [&](float (&a)[128]) {
      if constexpr (PP) { mbar_wait(order + cw, ordStep & 1); }
      const int s0 = w % NSL8_256;
      mbar_wait(wFull + s0, (w / NSL8_256) & 1);
      wgmma_fence();
      chunk256s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT8_256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL8_256, ps = (w - 1) % NSL8_256;
        mbar_wait(wFull + s, (w / NSL8_256) & 1);
        wgmma_fence();
        if (LF_GIN_KTAIL && (C % 128) == 64 && kc == KC - 1)
          chunk256s8Half(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT8_256)));
        else
          chunk256s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT8_256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL8_256); }
      if constexpr (PP) { if (elect) { mbar_arrive(order + (1 - cw)); } ++ordStep; }
    };

    auto runBias16 = [&](float (&a)[8]) {
      if constexpr (PP) { mbar_wait(order + cw, ordStep & 1); }
      const int s0 = w % NSL8_256;
      mbar_wait(wFull + s0, (w / NSL8_256) & 1);
      wgmma_fence();
      chunk16s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT8_256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL8_256, ps = (w - 1) % NSL8_256;
        mbar_wait(wFull + s, (w / NSL8_256) & 1);
        wgmma_fence();
        chunk16s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT8_256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL8_256); }
      if constexpr (PP) { if (elect) { mbar_arrive(order + (1 - cw)); } ++ordStep; }
    };

    auto epilogue256 = [&](float (&acc)[128], int b) {
      fence_regs(acc);
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw128 = (uint32_t)(srow & 7);
      const uint32_t sw64  = (uint32_t)((srow >> 1) & 3);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int col0 = 256 * b + 64 * h;
        const int sec = col0 / C, loc0 = col0 - sec * C;
        uint8_t* sbuf = sStage + (cw * STGN8_256 + (eb % STGN8_256)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        if constexpr (K8Q8) {
          if (sec != 2) {
            const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
            const bool gate = (sec == 3) && (p.qb != nullptr);
            uint32_t pA[4], pB[4];
#pragma unroll
            for (int c = 0; c < 8; c += 2) {
              const int cc = 8 * h + c;
              float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
              if (gate) {
                const float4 bv = __ldg(reinterpret_cast<const float4*>(p.qb + loc0 + 8 * c + 4 * q));
                b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
              }
              const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * cc], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
              const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
              const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (cc + 1)], sc, b2), fmaf(acc[4 * (cc + 1) + 1], sc, b3));
              const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (cc + 1) + 2], sc, b2), fmaf(acc[4 * (cc + 1) + 3], sc, b3));
              pA[c >> 1] = eA0 | (eA1 << 16);
              pB[c >> 1] = eB0 | (eB1 << 16);
            }
            if (elect) { tma_wait_read1(); }
            named_bar_sync(bar, 128);
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
              const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
              const uint32_t at = PACK && sec == 1 ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                                   : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
              stsm_x4(sb_u + at,
                      pA[2 * c2], pB[2 * c2], pA[2 * c2 + 1], pB[2 * c2 + 1]);
            }
            fence_proxy_async();
            named_bar_sync(bar, 128);
            if constexpr (PACK) {
              if (elect) {
                if (sec != 1) tma_store_3d(&p.tm_o8, sbuf, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prow);
                else if (prow < n) {
                  const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prow >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prow & 3u) * 2048u);
                  bulk_store(d, sb_u, 2048u); bulk_store(d + 16384u, sb_u + 2048u, 2048u);
                }
                tma_commit();
              }
              continue;
            }
            const int col8 = (sec == 0) ? loc0 : (sec == 1 ? (2 * C + loc0) : (6 * C + loc0));
            if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
            continue;
          }
        }
        if constexpr (PACK) {       // (a head's 32 channels x 64 keys of e4m3, 2 KB, 64 B swizzled, one head after the other; the keys in the order a
          // register fragment of 8-bit weights holds them - 0 1 8 9 2 3 10 11 ... of each 16 - as goutgGin90K writes its own)
          uint32_t v8[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            v8[c] = cvt_e4x2(acc[4 * cc] * invV, acc[4 * cc + 1] * invV) | (cvt_e4x2(acc[4 * cc + 2] * invV, acc[4 * cc + 3] * invV) << 16);
          }
          if (elect) { tma_wait_read1(); }
          named_bar_sync(bar, 128);
          const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, v8[c], 4);
            const uint32_t u = (g & 1) ? __byte_perm(o, v8[c], 0x7351u) : __byte_perm(v8[c], o, 0x6240u);
            const uint32_t chan = (uint32_t)(8 * (c & 3) + 2 * q + (g & 1));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sb_u + (uint32_t)(c >> 2) * 2048u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4))), "r"(u) : "memory");
          }
          fence_proxy_async();
          named_bar_sync(bar, 128);
          if (elect) {
            tma_store_3d(&p.tm_vt, sbuf, (int)((prow & 3u) * 128u), 0, (int)(((prow >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5));
            tma_commit();
          }
          continue;
        }
        const bool gate = !K8Q8 && (sec == 3) && (p.qb != nullptr);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + loc0 + 8 * c + 2 * q));
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], invV, b0), fmaf(acc[4 * cc + 1], invV, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], invV, b0), fmaf(acc[4 * cc + 3], invV, b1));
        }
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw128) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias16 = [&](float (&acc)[8]) {
      fence_regs(acc);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        unsigned qa, qb_;
        if constexpr (PACK) {
          qa = prow; qb_ = kt * 64u + 16u * wiw + g + 8u * rr;
          if (qb_ >= n || qa >= n) { continue; }
        } else {
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row); qa = Q / n; qb_ = Q - qa * n;
        }
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    if (row0 < p.wRows) {
      float acc[128];
#pragma unroll 1
      for (int b = 0; b < NB; ++b) { runOne256(acc); epilogue256(acc, b); }
    }
    if (p.bias) {
      float accB[8];
      runBias16(accB);
      storeBias16(accB);
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <int C> __host__ __device__ constexpr int nslot16() { return C <= 384 ? 4 : 3; }
template <int C> __host__ __device__ constexpr int smemBytes16() {
  return BM * C * 2 + nslot16<C>() * SLOT_BYTES + STAGE_BYTES + 256;
}
static_assert(smemBytes16<320>() <= 232448 && smemBytes16<384>() <= 232448 &&
              smemBytes16<448>() <= 232448 && smemBytes16<512>() <= 232448, "ginw90 f16 shared memory");

// Pure 16-bit Hopper WGMMA (m64n128k16.f32.f16.f16, zero 8-bit ops) for wide-pair grid attention (--no-fp8).
template <int C>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int CP = (C + 127) & ~127;
  constexpr int KC = C / 64;             // 5, 6, 7, or 8 slabs of 128 x 64 half (16 KB each)
  constexpr int Q_NB = CP / 128;         // 3 or 4 blocks per Q/K/V/G section
  constexpr int NB = 4 * Q_NB;           // 12 or 16
  constexpr int NSL = nslot16<C>();
  constexpr int E_PER_LANE = 2 * KC;     // 10, 12, 14, or 16
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 80/96/112/128 KB: KC slabs of [128][64] half
  uint8_t* sW = sX + BM * C * 2;                            // NSL x 16 KB weight ring
  uint8_t* sStage = sW + NSL * SLOT_BYTES;                  // 2 x 3 x 8 KB = 48 KB staging ring
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + STAGE_BYTES);
  uint64_t *wFull = bars, *wEmpty = bars + NSL;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, SLOT_BYTES);
            tma_load_3d(sW + s * SLOT_BYTES, &p.tm_w, wFull + s, 64 * kc, 128 * b, 0);
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0;

  float gm[E_PER_LANE], bt[E_PER_LANE];
#pragma unroll
  for (int sl = 0; sl < KC; ++sl) {
    const int ch = sl * 64 + (lane << 1);
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gamma + ch));
    const float2 b0 = __ldg(reinterpret_cast<const float2*>(p.beta + ch));
    gm[2 * sl + 0] = g0.x; gm[2 * sl + 1] = g0.y;
    bt[2 * sl + 0] = b0.x; bt[2 * sl + 1] = b0.y;
  }

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 2-row batched LayerNorm into swizzled f16 sX (0 spills across C=320/384/448)
    {
      const size_t base = wg0 + 16 * wiw;
      const uint32_t cb = (uint32_t)(lane << 2);
#pragma unroll
      for (int u2 = 0; u2 < 16; u2 += 2) {
        float v[2][E_PER_LANE], s[2], ss[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const size_t qq = base + u2 + k;
          size_t src = p.q0 + qq;
          if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
          const bool ok = qq < p.rows;
          const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
          for (int sl = 0; sl < KC; ++sl) {
            const uint32_t u = ok ? __ldg(reinterpret_cast<const uint32_t*>(rp + sl * 64 + (lane << 1))) : 0u;
            v[k][2 * sl + 0] = bflo(u); v[k][2 * sl + 1] = bfhi(u);
          }
          s[k] = 0.f; ss[k] = 0.f;
#pragma unroll
          for (int e = 0; e < E_PER_LANE; ++e) { s[k] += v[k][e]; ss[k] = fmaf(v[k][e], v[k][e], ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
            ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
          }
        }
        float r[2], nmr[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float mean = s[k] * (1.f / C);
          r[k] = rsqrtf(fmaxf(ss[k] * (1.f / C) - mean * mean, 0.f) + 1e-5f);
          nmr[k] = -mean * r[k];
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u2 + k);
          const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
#pragma unroll
          for (int sl = 0; sl < KC; ++sl) {
            const uint32_t h2 = pack_h2(
                fmaf(fmaf(v[k][2 * sl + 0], r[k], nmr[k]), gm[2 * sl + 0], bt[2 * sl + 0]),
                fmaf(fmaf(v[k][2 * sl + 1], r[k], nmr[k]), gm[2 * sl + 1], bt[2 * sl + 1]));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h2) : "memory");
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne = [&](float (&a)[64]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk128f16<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT_BYTES)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk128f16<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT_BYTES)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue16 = [&](float (&acc)[64], int b) {
      fence_regs(acc);
      const int sec = b / Q_NB, locB = b - sec * Q_NB;
      const bool gate = p.qb && sec == 3;
      const int gateOff = 128 * locB;
      const int outCol0 = sec * C + 128 * locB;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (128 * locB + 64 * h >= C) { break; }
        uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * cc + 2 * q);
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(acc[4 * cc] + b0, acc[4 * cc + 1] + b1);
          hB[c] = pack_h2(acc[4 * cc + 2] + b0, acc[4 * cc + 3] + b1);
        }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, outCol0 + 64 * h, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias = [&](float (&acc)[64]) {
      fence_regs(acc);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    float acc[64];
    if (row0 < p.wRows) {
#pragma unroll 1
      for (int b = 0; b < NB; ++b) { runOne(acc); epilogue16(acc, b); }
    }
    if (p.bias) { runOne(acc); storeBias(acc); }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

constexpr int SLOT256 = 256 * 64 * 2; // 32 KB per 256x64 f16 weight slot
template <int C> __host__ __device__ constexpr int nslot16_256() { return C == 320 ? 4 : C <= 448 ? 3 : 2; }      // (320: a fourth weight slot is worth more than the second store buffer, -11%)
template <int C> __host__ __device__ constexpr int stgn16_256()  { return C == 448 || C == 320 ? 1 : 2; }
template <int C> __host__ __device__ constexpr int smemBytes16_256() {
  return BM * C * 2 + nslot16_256<C>() * SLOT256 + NCWG * stgn16_256<C>() * STG_BUF + 256;
}
static_assert(smemBytes16_256<320>() <= 232448 && smemBytes16_256<384>() <= 232448 &&
              smemBytes16_256<448>() <= 232448 && smemBytes16_256<512>() <= 232448, "ginw90 f16 256 shared memory");

// Pure 16-bit Hopper WGMMA (m64n256k16.f32/f16.f16.f16 + m64n16k16 bias, zero section padding, 8-lane LDG.128/STS.128 LN).
template <int C, bool HACC = false>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16K256(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int KC = C / 64;             // 5, 6, 7, or 8 slabs of 128 x 64 half (16 KB each)
  constexpr int NB = (4 * C) / 256;      // 5, 6, 7, or 8 exact 256-col blocks (zero padding!)
  constexpr int NSL = nslot16_256<C>();
  constexpr int STGN = stgn16_256<C>();
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 80/96/112/128 KB: KC slabs of [128][64] half
  uint8_t* sW = sX + BM * C * 2;                            // NSL x 32 KB weight ring
  uint8_t* sStage = sW + NSL * SLOT256;                     // 2 x STGN x 8 KB staging ring
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + NCWG * STGN * STG_BUF);
  uint64_t *wFull = bars, *wEmpty = bars + NSL;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
          const bool isB = (b == NB);
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            if (isB) {
              mbar_expect(wFull + s, 2048u);
              tma_load_3d(sW + s * SLOT256, &p.tm_o8, wFull + s, 64 * kc, 0, 0);
            } else {
              mbar_expect(wFull + s, SLOT256);
              tma_load_3d(sW + s * SLOT256, &p.tm_w, wFull + s, 64 * kc, 256 * b, 0);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 8-lane/row LDG.128 -> STS.128 fused bf16 LayerNorm (4 rows/warp in parallel)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[KC][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t h0 = pack_h2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x), fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z), fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x), fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z), fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne256 = [&](float (&a)[128]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk256f16<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk256f16<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto runBias16 = [&](float (&a)[8]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk16f16<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk16f16<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue256 = [&](float (&acc)[128], int b) {
      fence_regs(acc);
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int col0 = 256 * b + 64 * h;
        const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
        const int gateOff = col0 - 3 * C;
        const float m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
        uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], m, b0), fmaf(acc[4 * cc + 1], m, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], m, b0), fmaf(acc[4 * cc + 3], m, b1));
        }
        if (elect) {
          if constexpr (STGN == 1) { tma_wait_all(); }
          else { tma_wait_read1(); }
        }
        named_bar_sync(bar, 128);
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias16 = [&](float (&acc)[8]) {
      fence_regs(acc);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    auto runOne256H = [&](uint32_t (&a)[64]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk256f16h<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk256f16h<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue256H_q = [&](uint32_t (&accH)[64], int b, int h) {
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      const int col0 = 256 * b + 64 * h;
      const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
      const int gateOff = col0 - 3 * C;
      const uint32_t vsH = (p.vs != 1.f && col0 >= 2 * C && col0 < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
      uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
      ++eb;
      const uint32_t sb_u = smem_u32(sbuf);
      uint32_t hA[8], hB[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int cc = 8 * h + c;
        if (gate) {
#if LF_Q16_BYTES
          const int gc = p.q8s != 0.f ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;      // (packTransposeF16K's order)
#else
          const int gc = 8 * c + 2 * q;
#endif
          const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + gc));
          const uint32_t b2 = pack_h2(bv.x, bv.y);
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(hA[c]) : "r"(accH[2 * cc]),     "r"(b2));
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(hB[c]) : "r"(accH[2 * cc + 1]), "r"(b2));
        } else {
          hA[c] = accH[2 * cc];
          hB[c] = accH[2 * cc + 1];
          if (vsH != 0u) { asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(hA[c]) : "r"(vsH)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(hB[c]) : "r"(vsH)); }
        }
      }
      if (elect) {
        if constexpr (STGN == 1) { tma_wait_all(); }
        else { tma_wait_read1(); }
      }
      named_bar_sync(bar, 128);
#if LF_Q16_BYTES
      if (p.q8s != 0.f && (col0 < C || col0 >= 3 * C)) {      // (64 columns x 64 rows of e4m3, 64 B swizzled, as ginw90K256's epilogue stores them)
        const float s8 = col0 < C ? p.q8s : 16.f; const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srow >> 1) & 3);
        auto e4 = [&](uint32_t a, uint32_t b_) -> uint32_t {
          uint16_t u, v;
          asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(a) : "r"(qs)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(b_) : "r"(qs));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(a)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(b_));
          return (uint32_t)u | ((uint32_t)v << 16);
        };
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw64) << 4), e4(hA[4 * c2], hA[4 * c2 + 1]), e4(hB[4 * c2], hB[4 * c2 + 1]),
                  e4(hA[4 * c2 + 2], hA[4 * c2 + 3]), e4(hB[4 * c2 + 2], hB[4 * c2 + 3]));
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_vt, sbuf, col0 < C ? col0 : col0 + 3 * C, (int)wg0, 0); tma_commit(); }
        return;
      }
#endif
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
        stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)wg0, 0); tma_commit(); }
    };

    auto epilogue256H = [&](uint32_t (&accH)[64], int b) {
      fence_regs_u64(accH);
#pragma unroll
      for (int h = 0; h < 4; ++h) { epilogue256H_q(accH, b, h); }
    };

    // Overlap all 4 epilogue quarters of prev behind kc = 0..3 of cur's m64n256k16 WGMMAs (0 runtime array indexing -> 0 spill, 0 C7514).
    auto runOverlap256H = [&](uint32_t (&cur)[64], uint32_t (&prev)[64], int prevB) {
      fence_regs_u64(prev);
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk256f16h<1>(cur, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
      epilogue256H_q(prev, prevB, 0);
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk256f16h<0>(cur, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        if (kc < 4) { epilogue256H_q(prev, prevB, kc); }
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    if (row0 < p.wRows) {
      if constexpr (HACC) {
        uint32_t accH0[64], accH1[64];
        runOne256H(accH0);
        if constexpr (NB == 5) {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          epilogue256H(accH0, 4);
        } else if constexpr (NB == 6) {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          runOverlap256H(accH1, accH0, 4);
          epilogue256H(accH1, 5);
        } else if constexpr (NB == 7) {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          runOverlap256H(accH1, accH0, 4);
          runOverlap256H(accH0, accH1, 5);
          epilogue256H(accH0, 6);
        } else {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          runOverlap256H(accH1, accH0, 4);
          runOverlap256H(accH0, accH1, 5);
          runOverlap256H(accH1, accH0, 6);
          epilogue256H(accH1, 7);
        }
      } else {
        float acc[128];
#pragma unroll 1
        for (int b = 0; b < NB; ++b) { runOne256(acc); epilogue256(acc, b); }
      }
    }
    if (p.bias) {
      float accB[8];
      runBias16(accB);
      storeBias16(accB);
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

__global__ void packTransposeF16K(const half* __restrict__ src, half* __restrict__ dst, int C, int N, int secPad = 0) {
  const int dstRows = secPad > 0 ? (4 * secPad) : N;
  const size_t tot = (size_t)dstRows * C;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(idx / C), k = (int)(idx - (size_t)n * C);
    int col = n;
    if (secPad < 0) {      // (LF_Q16_BYTES: queries and gates in the order a register fragment of halves needs to store rows of bytes)
      if (n < C || n >= 3 * C) col = (n & ~15) + 4 * ((n >> 1) & 3) + 2 * ((n >> 3) & 1) + (n & 1);
    } else if (secPad) {
      const int sec = n / secPad, loc = n - sec * secPad;
      if (loc >= C) { dst[idx] = __float2half(0.f); continue; }
      col = sec * C + loc;
    }
    dst[idx] = src[(size_t)k * N + col];
  }
}

__global__ void absMaxK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0 && m > 0.f) atomicMax(out, __float_as_uint(m));
}

__global__ void packTransposeE4K(const half* __restrict__ src, uint8_t* __restrict__ dst, int C, int N, const unsigned* __restrict__ mxBits, bool bytes = false, int secPad = 0) {
  const float sc = scaleOf(mxBits);
  const int dstRows = secPad ? (4 * secPad) : N;
  const size_t tot = (size_t)dstRows * C;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(idx / C), k = (int)(idx - (size_t)n * C);
    int col = n;
    if (secPad) {
      const int sec = n / secPad, loc = n - sec * secPad;
      if (loc >= C) { dst[idx] = 0; continue; }
      const int pLoc = (bytes && sec != 2) ? ((loc & ~15) + 2 * (loc & 6) + ((loc & 8) >> 2) + (loc & 1)) : loc;
      col = sec * C + pLoc;
    } else if (bytes) {
      col = (n >= N / 2 && n < 3 * N / 4) ? n : ((n & ~15) + 2 * (n & 6) + ((n & 8) >> 2) + (n & 1));
    }
    __nv_fp8_e4m3 e(__half2float(src[(size_t)k * N + col]) * sc);
    dst[idx] = e.__x;
  }
}

#if defined(LF_GINW90_TU)
#define GW90_API
#else
#define GW90_API inline
#endif

GW90_API void launchPackF16TU(const half* Wq, const half* Wb, half* w16, int C, int NQ, int heads, int secPad, size_t eQ, cudaStream_t stream) {
  const size_t eB = (size_t)heads * C;
  packTransposeF16K<<<std::min<unsigned>(512u, (unsigned)((eQ + 255) / 256)), 256, 0, stream>>>(Wq, w16, C, NQ, secPad);
  packTransposeF16K<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, stream>>>(Wb, w16 + eQ, C, heads, 0);
}

GW90_API void launchPackE4TU(const half* Wq, const half* Wb, uint8_t* w8, unsigned* mx, int C, int NQ, int heads, int secPad, size_t eQ, size_t eQp, bool k8q8, cudaStream_t stream) {
  const size_t eB = (size_t)heads * C;
  absMaxK<<<std::min<unsigned>(256u, (unsigned)((eQ + 255) / 256)), 256, 0, stream>>>(Wq, eQ, mx);
  absMaxK<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, stream>>>(Wb, eB, mx + 1);
  packTransposeE4K<<<std::min<unsigned>(512u, (unsigned)((eQp + 255) / 256)), 256, 0, stream>>>(Wq, w8, C, NQ, mx, k8q8, secPad);
  packTransposeE4K<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, stream>>>(Wb, w8 + eQp, C, heads, mx + 1, false, 0);
}

GW90_API void launchF16_256TU(int C, unsigned grid, bool hacc, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int sm = smemBytes16_256<CC>();
    if (hacc) {
      static LF_TLS bool ah = false;
      lf_tu::setSmemOnce((ginw90F16K256<CC, true>), ah, (size_t)sm, "ginw90::ginw90F16K256<C,H>");
      ginw90F16K256<CC, true><<<grid, NTHR, sm, stream>>>(p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90F16K256<CC, false>), a, (size_t)sm, "ginw90::ginw90F16K256<C>");
      ginw90F16K256<CC, false><<<grid, NTHR, sm, stream>>>(p);
    }
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

GW90_API void launchF16_128TU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int sm = smemBytes16<CC>();
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((ginw90F16K<CC>), a, (size_t)sm, "ginw90::ginw90F16K<C>");
    ginw90F16K<CC><<<grid, NTHR, sm, stream>>>(p);
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

GW90_API void launchE4_256TU(int C, unsigned grid, bool k8q8, bool pp, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int sm = smemBytes8_256<CC>();
    if (p.kvPack) {
      static LF_TLS bool ak = false;
      lf_tu::setSmemOnce((ginw90K256<CC, true, true, true>), ak, (size_t)sm, "ginw90::ginw90K256<C,1,PP,PACK>");
      ginw90K256<CC, true, true, true><<<grid, NTHR, sm, stream>>>(p);
    } else if (k8q8) {
      if (pp) {
        static LF_TLS bool ap = false;
        lf_tu::setSmemOnce((ginw90K256<CC, true, true>), ap, (size_t)sm, "ginw90::ginw90K256<C,1,PP>");
        ginw90K256<CC, true, true><<<grid, NTHR, sm, stream>>>(p);
      } else {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((ginw90K256<CC, true, false>), a, (size_t)sm, "ginw90::ginw90K256<C,1>");
        ginw90K256<CC, true, false><<<grid, NTHR, sm, stream>>>(p);
      }
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90K256<CC, false, false>), a, (size_t)sm, "ginw90::ginw90K256<C,0>");
      ginw90K256<CC, false, false><<<grid, NTHR, sm, stream>>>(p);
    }
  };
  if (C == 256) go(std::integral_constant<int, 256>{});      // (Protenix-2's packed keys and values; the 16-bit launchers have no 256)
  else if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

GW90_API void launchE4_128TU(int C, unsigned grid, bool k8q8, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int sm = smemBytes<CC>();
    if (k8q8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90K<CC, true>), a, (size_t)sm, "ginw90::ginw90K<C,1>");
      ginw90K<CC, true><<<grid, NTHR, sm, stream>>>(p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90K<CC, false>), a, (size_t)sm, "ginw90::ginw90K<C,0>");
      ginw90K<CC, false><<<grid, NTHR, sm, stream>>>(p);
    }
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}
#undef GW90_API
#else
void launchPackF16TU(const half* Wq, const half* Wb, half* w16, int C, int NQ, int heads, int secPad, size_t eQ, cudaStream_t stream);
void launchPackE4TU(const half* Wq, const half* Wb, uint8_t* w8, unsigned* mx, int C, int NQ, int heads, int secPad, size_t eQ, size_t eQp, bool k8q8, cudaStream_t stream);
void launchF16_256TU(int C, unsigned grid, bool hacc, const Params& p, cudaStream_t stream);
void launchF16TurnTU(int C, unsigned grid, const Params& p, cudaStream_t stream);      // (ginw90pp.cuh)
void launchE4_ManyTU(int C, unsigned grid, bool pack, const Params& p, cudaStream_t stream);          // (ginw90many.cuh)
void launchF16_128TU(int C, unsigned grid, const Params& p, cudaStream_t stream);
void launchE4_256TU(int C, unsigned grid, bool k8q8, bool pp, const Params& p, cudaStream_t stream);
void launchE4_128TU(int C, unsigned grid, bool k8q8, const Params& p, cudaStream_t stream);
#endif

#if !defined(LF_GINW90_TU)

#if !defined(LF_GINW3)
#define LF_GINW3 1                       // (ginw90many.cuh; 0: ginw90K256 at every size)
#endif
struct PackedW {
  uint8_t* w8 = nullptr;
  unsigned* mx = nullptr; // [0] = mxQ, [1] = mxB
};

inline int mode16() {
  static const int m = [] {
    if (fp8Asked90() || !hopperKernels()) return 0;
    return 2;
  }();
  return m;
}

inline bool use(int C, int NQ, size_t rows, int heads) {
  const bool on8 = fp8TriHopper();        // (asked each call: Chai-1's confidence head is in 16-bit under --fp8, and run() takes no 16-bit C = 256)
  const int m16 = mode16();
  const bool ok8 = on8 && (C == 256 || C == 320 || C == 384 || C == 448 || C == 512);
  const bool ok16 = (m16 >= 2 && (C == 320 || C == 384 || C == 448 || C == 512)) ||
                    (m16 == 1 && (C == 320 || C == 448 || (C == 384 && rows <= 100000)));
  return (ok8 || ok16) && PAIR16 && NQ == 4 * C &&
         rows >= (size_t)h90Min() * h90Min() && heads > 0 && heads <= MAX_HEADS && !(rows >> 32);
}

inline bool run(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, int C, int NQ,
                const float* gateBias, half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias,
                int heads, int stride, bool swap, size_t whi, float qScaleLog2e = 0.f, float vs = 1.f, uint8_t* kvPack = nullptr, float q8s = 0.f) {
  if ((C != 320 && C != 384 && C != 448 && C != 512 && !(C == 256 && fp8TriHopper())) || NQ != 4 * C || heads <= 0 || heads > MAX_HEADS || ((q0 + rows) >> 32)) return false;
  const int CP = (C + 127) & ~127;
  const int NQp = 4 * CP;
  const size_t wRows = whi < rows ? whi : rows;
  if (vs != 1.f && (fp8TriHopper() ? !(qScaleLog2e > 0.f) : mode16() < 2)) { fprintf(stderr, "ginw90: scaled V asked of a writer without it\n"); lfExit(1); }
  if (!fp8TriHopper()) {
    const bool use256 = (mode16() >= 2);
    if (use256) {
      static std::map<std::pair<const half*, const half*>, half*> packed256[2];      // ([1]: for queries stored as bytes)
      static const bool hook256 = (FORGET_HOOKS.push_back([] { packed256[0].clear(); packed256[1].clear(); }), true);
      (void)hook256;
      half*& w16 = packed256[q8s != 0.f][{Wq, Wb}];
      const size_t eQ = (size_t)NQ * C, eB = (size_t)heads * C;
      if (!w16) {
        w16 = wpool<half>(eQ + (size_t)16 * C);
        CK(cudaMemsetAsync(w16 + eQ, 0, (size_t)16 * C * sizeof(half), STREAM));
        launchPackF16TU(Wq, Wb, w16, C, NQ, heads, q8s != 0.f ? -1 : 0, eQ, STREAM);
      }
      Params p{};
      p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                          {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16 + eQ, {(uint64_t)C, 16ULL, 1},
                           {(uint64_t)C * 2, (uint64_t)16 * C * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                          {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
      p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
      p.q0 = q0; p.rows = rows; p.wRows = wRows;
      p.n = n; p.heads = heads; p.stride = stride;
      p.tiles = (int)((rows + BM - 1) / BM);
      p.tr = tr; p.swap = swap; p.vs = vs;
      const unsigned grid = (unsigned)std::min(p.tiles, tri90::smCount());
      static const bool hacc = haccAllowed();
#if LF_Q16_BYTES
      if (q8s != 0.f) {
        if (!hacc) { fprintf(stderr, "ginw90: queries as bytes asked of the 32-bit sums\n"); lfExit(1); }
        p.q8s = q8s;
        p.tm_vt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), wRows, 1}, {(uint64_t)(2 * NQ), wRows * 2 * NQ}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      }
#endif
#if defined(LF_AF3_MAIN_TU)
      if (!hacc) {      // 32-bit sums: the warpgroups take 128-column blocks in turns
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                            {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        launchF16TurnTU(C, grid, p, STREAM);
        return true;
      }
#endif
      launchF16_256TU(C, grid, hacc, p, STREAM);
      return true;
    }
    static std::map<std::pair<const half*, const half*>, half*> packed16;
    static const bool hook16 = (FORGET_HOOKS.push_back([] { packed16.clear(); }), true);
    (void)hook16;
    half*& w16 = packed16[{Wq, Wb}];
    if (!w16) {
      const size_t eQp = (size_t)NQp * C;
      w16 = wpool<half>(eQp + (size_t)128 * C);
      CK(cudaMemsetAsync(w16 + eQp, 0, (size_t)128 * C * sizeof(half), STREAM));
      launchPackF16TU(Wq, Wb, w16, C, NQ, heads, CP, eQp, STREAM);
    }
    Params p{};
    p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)(NQp + 128), 1},
                        {(uint64_t)C * 2, (uint64_t)(NQp + 128) * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                        {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
    p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
    p.q0 = q0; p.rows = rows; p.wRows = wRows;
    p.n = n; p.heads = heads; p.stride = stride;
    p.tiles = (int)((rows + BM - 1) / BM);
    p.tr = tr; p.swap = swap;
    const unsigned grid = (unsigned)std::min(p.tiles, tri90::smCount());
    launchF16_128TU(C, grid, p, STREAM);
    return true;
  }
  static const int mode8 = 2;
  if (mode8 >= 2) {
    static std::map<std::pair<const half*, const half*>, PackedW> packed256[2];
    static const bool hook256 = (FORGET_HOOKS.push_back([] { packed256[0].clear(); packed256[1].clear(); }), true);
    (void)hook256;
    const bool k8q8 = qScaleLog2e > 0.f;
    auto& pw = packed256[k8q8][{Wq, Wb}];
    const size_t eQ = (size_t)NQ * C;
    if (!pw.w8) {
      pw.w8 = wpool<uint8_t>(eQ + (size_t)16 * C);
      pw.mx = wpool<unsigned>(2);
      CK(cudaMemsetAsync(pw.mx, 0, 2 * sizeof(unsigned), STREAM));
      CK(cudaMemsetAsync(pw.w8 + eQ, 0, (size_t)16 * C, STREAM));
      launchPackE4TU(Wq, Wb, pw.w8, pw.mx, C, NQ, heads, C, eQ, eQ, k8q8, STREAM);
    }
    Params p{};
    p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8, {(uint64_t)C, (uint64_t)NQ, 1},
                        {(uint64_t)C, (uint64_t)NQ * C}, {128, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_wb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8 + eQ, {(uint64_t)C, 16ULL, 1},
                         {(uint64_t)C, (uint64_t)16 * C}, {128, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                        {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8q8) {
      p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), wRows, 1},
                           {(uint64_t)(2 * NQ), wRows * 2 * NQ}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    }
    p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
    p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
    p.mxQBits = pw.mx; p.mxBBits = pw.mx + 1; p.qScaleLog2e = qScaleLog2e; p.vs = vs;
    p.q0 = q0; p.rows = rows; p.wRows = wRows;
    p.n = n; p.heads = heads; p.stride = stride;
    p.tiles = (int)((rows + BM - 1) / BM);
    p.tr = tr; p.swap = swap;
    if (kvPack) {
      const size_t KT = ((size_t)n + 63) / 64, N = (size_t)n;
      if (!k8q8 || q0 || rows != N * N || wRows != rows || heads * 32 != C) { fprintf(stderr, "ginw90: packed keys and values asked for a part of the pair\n"); lfExit(1); }
      p.kvPack = kvPack;
      p.tiles = (int)((N * KT + 1) / 2); p.wRows = (size_t)p.tiles * BM;
      p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * C), N, N}, {(uint64_t)(2 * C), N * 2 * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      p.tm_vt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kvPack + 8192, {512, 4, (uint64_t)((N + 3) / 4) * KT * heads}, {2048, 16384}, {128, 4, 2}, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    const unsigned grid = (unsigned)std::min(p.tiles, tri90::smCount());
    static const bool pp = true;
#if LF_GINW3 && defined(LF_AF3_MAIN_TU)
    // three consumer warpgroups where they were as fast or faster on an H100 SXM: at every length to 320 channels, from 400 tokens at 384, from
    // 700 above (448 channels at 400: +5%)
    if (k8q8 && rows >= (C <= 320 ? (size_t)0 : C == 384 ? (size_t)400 * 400 : (size_t)700 * 700)) {
      p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8, {(uint64_t)C, (uint64_t)NQ, 1},
                          {(uint64_t)C, (uint64_t)NQ * C}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      const int t64 = kvPack ? n * ((n + 63) / 64) : (int)((rows + 63) / 64);      // (its warpgroups take 64 rows each: three a tile)
      launchE4_ManyTU(C, (unsigned)std::min((t64 + 2) / 3, tri90::smCount()), kvPack != nullptr, p, STREAM);
      return true;
    }
#endif
    launchE4_256TU(C, grid, k8q8, pp, p, STREAM);
    return true;
  }
  static std::map<std::pair<const half*, const half*>, PackedW> packed[2];
  static const bool hook = (FORGET_HOOKS.push_back([] { packed[0].clear(); packed[1].clear(); }), true);
  (void)hook;
  const bool k8q8 = qScaleLog2e > 0.f;
  auto& pw = packed[k8q8][{Wq, Wb}];
  if (!pw.w8) {
    const size_t eQ = (size_t)NQ * C, eQp = (size_t)NQp * C;
    pw.w8 = wpool<uint8_t>(eQp + (size_t)128 * C);
    pw.mx = wpool<unsigned>(2);
    CK(cudaMemsetAsync(pw.mx, 0, 2 * sizeof(unsigned), STREAM));
    CK(cudaMemsetAsync(pw.w8 + eQp, 0, (size_t)128 * C, STREAM));
    launchPackE4TU(Wq, Wb, pw.w8, pw.mx, C, NQ, heads, CP, eQ, eQp, k8q8, STREAM);
  }
  Params p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8, {(uint64_t)C, (uint64_t)(NQp + 128), 1},
                      {(uint64_t)C, (uint64_t)(NQp + 128) * C}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                      {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (k8q8) {
    p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), wRows, 1},
                         {(uint64_t)(2 * NQ), wRows * 2 * NQ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
  p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
  p.mxQBits = pw.mx; p.mxBBits = pw.mx + 1; p.qScaleLog2e = qScaleLog2e;
  p.q0 = q0; p.rows = rows; p.wRows = wRows;
  p.n = n; p.heads = heads; p.stride = stride;
  p.tiles = (int)((rows + BM - 1) / BM);
  p.tr = tr; p.swap = swap;

  const unsigned grid = (unsigned)std::min(p.tiles, tri90::smCount());
  launchE4_128TU(C, grid, k8q8, p, STREAM);
  return true;
}
#endif

} // namespace ginw90
