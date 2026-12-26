#pragma once
#include "flash90_kern.cuh"
#include "q16bytes.h"
#include "flash90_long.h"

namespace fl90 {

// Sticky overflow guard for FP16-accumulating P*V kernels (both flash90_long and tok90_2x2K).
// Uses a 4-byte device allocation (works identically in split-TU and single-unit builds, zero symbol pinning).
inline LF_TLS bool PV_HACC_OFF = false;
inline LF_TLS bool PV_HACC_HOLD = false;
inline LF_TLS bool PV_HACC_USED = false;
inline LF_TLS bool PV8_APPROX = false;
inline unsigned* pvOvfDev() {
  static LF_TLS unsigned* d = nullptr;
  if (!d) { CK(cudaMalloc(&d, sizeof(unsigned))); CK(cudaMemset(d, 0, sizeof(unsigned))); }
  return d;
}
#if !defined(LF_FLASH90_TU)
inline bool pvOverflowed() {
  if (!PV_HACC_USED || PV_HACC_OFF) return false;
  unsigned v = 0u;
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaMemcpy(&v, pvOvfDev(), sizeof v, cudaMemcpyDeviceToHost));
  static LF_TLS int force = 0;
  if (force > 0) { --force; v = 1u; }
  if (v) { CK(cudaMemset(pvOvfDev(), 0, sizeof(unsigned))); }
  return v != 0u;
}
inline void resetJobPvHacc() {
  PV_HACC_OFF = false;
  PV_HACC_USED = false;
}
#endif
// Internal linkage: approxExpAllowed()/pv8ApproxOn() read TU-local gApprox under LF_FLASH90_TU and lfmath::allow*Approx() in main TUs.
// Keeping them and every plan helper that calls them static inline prevents COMDAT ODR collisions across link orders.
static inline bool approxExpAllowed() {
#if defined(LF_FLASH90_TU)
  return approxOn() && !PV_HACC_OFF && !PV_HACC_HOLD;
#else
  return lfmath::allowLegacyApprox() && !PV_HACC_OFF && !PV_HACC_HOLD;
#endif
}
// Single source of truth for PV_HACC + 4x3 + power-of-two V-scaling (2^-k, default k=4 -> 1/16):
// shared by V-producers (pvHaccVScale) and flash90::runR() dispatch so producer and consumer cannot drift.
struct PvHaccPlan {
  int mode = 0;        // 0=FP32 PV, 1=HACC+EF14, 2=HACC+EF16
  bool use4x3 = false; // true iff 4x3 or 4x4 runs (requires mode==1||2)
  bool use4x4 = false; // true iff 4x4 runs (requires use4x3 && qt1>=9)
  bool useKeepKV = false; // true iff keepKVHaccK runs (resident K+V + PV_HACC + Schraudolph)
  int vScaleK = 0;     // 0=unscaled, >0 => V written as 2^-vScaleK and undone by p.outSc = 2^vScaleK
  float vScale() const { return vScaleK > 0 ? ldexpf(1.f, -vScaleK) : 1.f; }
};
static inline bool pv8ApproxOn() {
#if defined(LF_FLASH90_TU)
  return PV8_APPROX;
#else
  return lfmath::allowApprox();
#endif
}
#ifndef LF_FL_LONG_VSCALE
#define LF_FL_LONG_VSCALE 1
#endif
static inline int pvHaccVScaleK(int n = 0) {
  static const int kEnv = 5;
  int k = kEnv > 0 ? (kEnv > 8 ? 8 : kEnv) : 0;
  if (LF_FL_LONG_VSCALE && k > 0 && n > 2048 && n <= 4096 && pv8ApproxOn()) {
    k = k < 6 ? 6 : k;
  }
  return k;
}
inline int pv8Level() {
  static const int v = 6;
  return v;
}
inline bool fl8_4x4_400On() {
  static const int v = 1;
  return v != 0;
}
// The pair attention's streamed kernels (4 x 2, 4 x 3, 4 x 4) by length: one rule for the plan, its writers and the dispatch.
// Their windows were the benchmark lengths' (577..640 and 769 up in 8-bit, 577..704 and 769 up in 16-bit), and the lengths between ran
// kernels that hold a head's keys whole (WARP's s8NewRange / s16StreamLo, C158 on, found the same). H100, OpenBind-0's trunk over 11 passes:
//   8-bit, --approx  450..512 -16 to -22%, 528..576 -24 to -27%, 642..768 -26 to -32% (its 4 x 4 form on V^T; 385..448 ran it already)
//   8-bit            450..512 -1 to -6%, 528..576 -8 to -11%, 642..768 -10 to -14%. Below 449: level
//   16-bit           450..512 -5 to -7%, 528..576 -8 to -10%, 720..768 -7 to -10%; 321..448 (4 x 2) -1 to -3% with the same atoms
constexpr int STREAM_MIN8 = 449, STREAM_MIN16 = 321;
constexpr int STREAM_4X4_QT = 8;       // (the 4 x 4 form from this many query tiles: 449 tokens)
#ifndef LF_STREAM_PACK_MIN
#define LF_STREAM_PACK_MIN 577         // (K and V packed four rows a box by the kernels before, from this length)
#endif
#ifndef LF_KEEPKV_TAIL
#define LF_KEEPKV_TAIL 1
#endif
inline bool stream8(int n) { return n >= STREAM_MIN8; }
inline bool stream16(int n) { return n >= STREAM_MIN16; }
static inline PvHaccPlan pvHaccPlan(int n, int heads, int D, bool k8, bool q8) {
  PvHaccPlan pl{};
  if (D != 32 || heads != 4 || PV_HACC_OFF || PV_HACC_HOLD) return pl;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return pl;
  static const bool s600_4x2 = true;
  static const int fl4x3Env = -1;
  static const bool long4x3On = true;
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 4) return pl;
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU) || defined(LF_TOUT90_TU) || defined(LF_GOUT90_TU)
  static const int keepKvHaccEnv = 1;
  static const int keepKvMinN = 321;
  static const int keepKvMaxN16 = 448;
  static const int keepKvMaxN8 = 448;
  if (keepKvHaccEnv != 0 && (!k8 || q8)) {
    static const bool fl192s400 = true;
    if (k8 && q8 && approxExpAllowed() && fl8_4x4_400On() && fl192s400 && pv8Level() >= 6 && n >= 385 && n <= 448) {
      const int vk = pvHaccVScaleK(n);
      if (vk > 0) {
        pl.mode = 2;
        pl.use4x3 = true;
        pl.use4x4 = true;
        pl.vScaleK = vk;
        return pl;
      }
    }
    const int maxN = k8 ? keepKvMaxN8 : keepKvMaxN16;
    if (n >= keepKvMinN && n <= maxN && (!(k8 ? stream8(n) : stream16(n)) || (!k8 && LF_KEEPKV_TAIL && n >= 385 && n <= 400))) {
      pl.mode = 2;
      pl.useKeepKV = true;
      pl.vScaleK = pvHaccVScaleK(n);
      return pl;
    }
  }
#endif
  if (!k8) {
    if (!stream16(n)) return pl;
    if (sms == 114 && n >= 769 && n <= 784) return pl; // long13Half path
    static const bool lbOn = false;
    if (lbOn && n >= 769 && n <= 832) return pl;       // balancedQueries path
    static const int s16_4x2Env = 1;
    if (s16_4x2Env == 0) return pl;
    const int mode4x3 = 2;
    static const int fl4x3MinQt = 13;
    static const int fl4x4Env = 1;
    static const int fl4x4MinQt = STREAM_4X4_QT;
    const bool want4x4 = (fl4x4Env > 0) && qt1 >= fl4x4MinQt && (fl4x4Env >= 2 || n <= 1400 || long4x3On);
    const bool want4x3 = want4x4 || (fl4x3Env > 0) || (fl4x3Env < 0 && qt1 >= fl4x3MinQt && (n <= 1400 || long4x3On));
    if (want4x3 && (mode4x3 == 1 || mode4x3 == 2)) {
      pl.mode = (fl4x3Env > 0) ? fl4x3Env : mode4x3;
      pl.use4x3 = true;
      pl.vScaleK = pvHaccVScaleK(n);
      pl.use4x4 = want4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
      return pl;
    }
    static const int flHaccEnv16 = 1;
    const bool flHacc = (n <= 2047) && (flHaccEnv16 != 0);
    const int s16Ef = flHacc ? 16 : 14;
    if (flHacc && (s16Ef == 16 || s16Ef == 14)) {
      pl.mode = (s16Ef == 14) ? 1 : 2;
      pl.vScaleK = pvHaccVScaleK(n);
    }
    return pl;
  } else {
    if (!q8) return pl;
    if (!stream8(n)) return pl;
    static const bool s8_4x2Env = true;
    if (!s8_4x2Env) return pl;
    const int mode4x3 = 2;
    static const int fl8_4x4Env = 1;
    static const int fl8_4x4MinQt = STREAM_4X4_QT;
    const bool want8_4x4 = (fl8_4x4Env > 0) && qt1 >= fl8_4x4MinQt && (fl8_4x4Env >= 2 || n <= 1400 || long4x3On);
    const bool want4x3 = want8_4x4 || (fl4x3Env > 0) || (fl4x3Env < 0 && n >= 961 && (n <= 1400 || long4x3On));
    if (want4x3 && (mode4x3 == 1 || mode4x3 == 2)) {
      pl.mode = (fl4x3Env > 0) ? fl4x3Env : mode4x3;
      pl.use4x3 = true;
      pl.vScaleK = pvHaccVScaleK(n);
      pl.use4x4 = want8_4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
      return pl;
    }
    static const int flHaccEnv8 = -1;
    const bool flHacc = (n <= 2047) && (flHaccEnv8 >= 0 ? (flHaccEnv8 != 0) : (n > 640));
    const int s8Ef = flHacc ? 16 : 14;
    if (flHacc && (s8Ef == 16 || s8Ef == 14)) {
      pl.mode = (s8Ef == 14) ? 1 : 2;
      pl.vScaleK = pvHaccVScaleK(n);
    }
    return pl;
  }
}
inline LF_TLS const uint8_t* V8T_BUF = nullptr;
inline LF_TLS int V8T_L = 0, V8T_T = 0;
inline LF_TLS bool V8T_PACK = false;
inline LF_TLS const uint8_t* KV16_BUF = nullptr;
inline LF_TLS int KV16_L = 0, KV16_T = 0;
inline LF_TLS bool BIAS_T = false;
inline LF_TLS float V_SHIFT = 0.f;
inline LF_TLS bool Q_PACKED = false;
inline LF_TLS bool Q_BYTES = false;      // (q16bytes.h)
#ifndef LF_FL8_QPACKED_961
#define LF_FL8_QPACKED_961 1
#endif
static inline bool qPackedOn(int n) {
  const int lo = (LF_FL8_QPACKED_961 && pv8ApproxOn()) ? 961 : 1152;
  if (!(lo > 0 && n >= lo && n <= 1408 && (n & 7) == 0)) return false;
  if (LF_FL8_QPACKED_961 && n < 1152) {
    const int qt1 = (n + 63) / 64;
    if ((qt1 & 3) == 1) return false;
    const int rem = n & 63;
    if (rem != 0 && rem <= 32) return false;
  }
  return true;
}
static inline bool q16PackedOn(int n) {
  static const int lo = 1345;
  return lo > 0 && n >= lo && n <= 1408 && (n & 7) == 0;
}
inline int qHintMode() { static const int v = 1; return v; }
inline int qOrderMode() { static const int v = 1; return v; }
inline int bHintMode() { static const int v = 1; return v; }
// AF3_PV8: 0 off, 3 row PV8T, 4 row+col PV8T, 5 row+col PV8T + skip FP16 V stores, 6 (default) packed 16 KiB K8+V8T single-TMA.
static inline bool kv16PackWillConsume(int n, int heads, int D) {
  static const bool on = true;
  if (!on || PV_HACC_OFF || PV_HACC_HOLD) return false;
  if (D != 32 || heads != 4 || n < LF_STREAM_PACK_MIN || n > 2048) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, false, false);
  return pl.use4x3 && pl.use4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
}
static inline bool pv8tWillConsume(int n, int heads, int D) {
  const bool ap = pv8ApproxOn();
  if (pv8Level() < 3 || !ap || PV_HACC_OFF || PV_HACC_HOLD) return false;
  const int minN = fl8_4x4_400On() ? 385 : 577;
  if (D != 32 || heads != 4 || n < minN || n > 2048) return false;
  static const bool fl192s = true;
  if (!fl192s) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, true, true);
  return pl.use4x3 && pl.use4x4 && pl.mode == 2 && pl.vScaleK > 0;
}
static inline bool kv816PackWillConsume(int n, int heads, int D) {
  static const bool on = true;
  if (!on || PV_HACC_OFF || PV_HACC_HOLD) return false;
  if (D != 32 || heads != 4 || n < LF_STREAM_PACK_MIN || n > 2048) return false;
  if (pv8tWillConsume(n, heads, D)) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, true, true);
  return pl.use4x3 && pl.use4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
}
// The gated 8-bit attentions' 4 x 4 kernel (Mol-1, OpenDDE: more than four heads): the V scale its writer must use, 1 where flash90K runs.
static inline float gated4x4VScale(int n, int heads, int D) {
#ifndef LF_GATED_4X4
#define LF_GATED_4X4 1
#endif
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  constexpr int lo = 513;   // (H100: even at 400 tokens, -3 to -7% of a fold at 600, -7 to -13% at 1,000)
  if (!LF_GATED_4X4 || D != 32 || heads <= 4 || sms < 114 || n < lo || n > 2047 || PV_HACC_OFF || PV_HACC_HOLD || pvHaccVScaleK(n) != 5) return 1.f;
  return ldexpf(1.f, -5);
}
// 64-wide heads under --fp8 --approx (Chai-1): whether flash90_d64v8_tu.cu's kernel folds them, so that gin256 packs its keys and
// transposed e4m3 values for it. Asked once, by the writer; the attention follows GATE_OUT.kvPack.
// Off: Chai-1 on FoldBench, two seeds, mean DockQ held (-0.08 x100 [-1.30, +1.07]) and the share of acceptable interfaces did
// not (-0.72 points [-3.28, +1.63], the limit being -2); the f16 form below likewise (-0.55 [-1.58, +0.22]; -0.72 [-2.26, +0.68]).
#ifndef LF_FLASH64_V8T
#define LF_FLASH64_V8T 0
#endif
// ...and under --approx alone, its f16 form: the scale gin256F16 writes the values at for it, 1 where flash90K runs
#ifndef LF_FLASH64_4X2
#define LF_FLASH64_4X2 0
#endif
#if !defined(LF_FLASH90_TU)     // (the writer's side alone: approxExpAllowed() is another function in the units of their own)
static inline bool d64v8Takes(int n, int heads) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return LF_FLASH64_V8T && heads == 4 && sms >= 114 && n >= 193 && n <= 2047 && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD;
}
static inline float d64f16VScale(int n, int heads) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  // The kernel it replaces takes query tiles in pairs, so an odd number of them leaves half a pair idle; this one wins there and
  // nowhere else. H100, 24 lengths, the fold's GPU time: 17 tiles -2 to -3%, 19 -4%, 21 -1 to -3%, 23 -2%, 25 -6%; an even number
  // +0.2 to +2.4%, 15 tiles or fewer about even or behind, 29 +4%.
  const int qt = (n + 63) / 64;
  return LF_FLASH64_4X2 && heads == 4 && sms >= 114 && (qt & 1) && qt >= 17 && qt <= 25 && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD ? 0.03125f : 1.f;
}
#endif
static inline float pvHaccVScale(int n, int heads, int D, bool k8, bool q8) {
  return pvHaccPlan(n, heads, D, k8, q8).vScale();
}
static inline bool q16PreWant(int n, int heads, int D, bool k8) {
  static const bool on = true;
  if (!on || k8 || D != 32 || heads != 4) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, false, false);
  return pl.use4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
}
static inline void checkPvHaccScale(float outSc, int n) {
  const int vsk = pvHaccVScaleK(n);
  if (vsk > 0 && GATE_OUT.in && outSc == 1.f) {
    fprintf(stderr, "flash90: PV_HACC ran on unscaled V while AF3_FL_PV_VSCALE_K=%d (n=%d)\n", vsk, n);
    lfExit(1);
  }
}
// Exact CTA item count for Hopper 4x3 / 4x2 pair attention at n > 1400 (0 if ineligible).
static inline int rowItems(int n, int rows, int heads, bool k8, bool q8) {
  if (heads != 4 || rows <= 0 || n <= 1400) return 0;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return 0;
  if (!k8) {
    static const int s16_4x2Env = 1;
    if (s16_4x2Env == 0) return 0;
  } else {
    static const bool s8_4x2Env = true;
    if (!q8 || !s8_4x2Env) return 0;
  }
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 4) return 0;
  const PvHaccPlan pl = pvHaccPlan(n, heads, 32, k8, q8);
  const int qtp = pl.use4x4 ? ((qt1 + 3) / 4) : (pl.use4x3 ? ((qt1 + 2) / 3) : ((qt1 + 1) / 2));
  return ((rows + 3) / 4) * heads * qtp;
}

#if !defined(LF_FLASH90_TU)
// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }
#endif

// (the H100A agent's shortened last key tile - 1 to 16 live keys on m64n16k32 - where it was measured: its H100 PCIe's 114 SMs,
// and a GH200's 132. AF3_FLASH_TAIL=0 / 1 forces it off / on)
static inline bool shortTail(int sms) {
  static const int forced = -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}
#if !defined(LF_FLASH90_LINKED)
// Above the resident bias limit (833..1400 tokens on 114 SMs, H100A 82bbbee / d378f349), share one streamed
// bias tile over four rows with 16- or 32-key tail trimming and optional 6-stage panel prefix.
template <bool GATED, int LAST, int PREFIX = 0>
inline void streamRows8(const Params& p, int sms) {
  constexpr int stages = PREFIX ? 6 : (GATED ? 4 : 5);
  constexpr int cap = PREFIX ? PREFIX : 8;
  static_assert(!PREFIX || !GATED);
  using OT = std::conditional_t<GATED, uint8_t, half>;
  using Layout = RBLay<4, stages, 32, true, false, true, false, GATED, cap, 0, false, false, false, false, (int)sizeof(OT)>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamRows8 smem");
  constexpr bool usePeaks = (!GATED && (LAST == 32 || LAST == 48));
  auto kernel = flash90K<4, stages, OT, 1, 32, true, false, true, false, false, GATED, LAST < BK, cap, false, 0, LAST, false, false, false, false, false, usePeaks, 0>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
// Pair adjacent query tiles over two rows and give four rows to the singleton odd tile (H100A 0a86c84 / ddd922a; OPUS 777ded7 CL2).
template <bool E8, int TILES, int LAST = 16>
inline void mixedQueries(const Params& p) {
  constexpr bool fits4 = TILES != 11 && RBLay<4, 4, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, LAST>::BYTES <= 232448;
  constexpr int stages = TILES == 11 ? 2 : (fits4 ? 4 : 3);
  using Layout = RBLay<4, stages, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 mixedQueries smem");
  auto kernel = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, false>;
  if constexpr (stages == 4) {
    static const bool cl2Env = true;
    static const bool peaksEnv = true;
    static const bool peaks5Env = true;
    static const int expFmaEnv = 2;
    const int expFmaRun = approxExpAllowed() ? expFmaEnv : 0;
    if (cl2Env) {
      auto launchCl2 = [&](auto peaksTag, auto expTag) -> bool {
        constexpr bool usePeaks = decltype(peaksTag)::value;
        constexpr int expFma = decltype(expTag)::value;
        auto kCl2 = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, true, usePeaks, expFma>;
        static LF_TLS int cl2Ok = -1;
        if (cl2Ok < 0) {
          int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
          CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
          cl2Ok = 0;
          if (clSup) {
            CK(cudaFuncSetAttribute(kCl2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            cudaLaunchConfig_t ocfg{};
            ocfg.gridDim = dim3(112u); ocfg.blockDim = dim3(Layout::THREADS);
            ocfg.dynamicSmemBytes = Layout::BYTES; ocfg.stream = STREAM;
            cudaLaunchAttribute oa[1]{};
            oa[0].id = cudaLaunchAttributeClusterDimension;
            oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
            ocfg.attrs = oa; ocfg.numAttrs = 1;
            int active = 0;
            if (cudaOccupancyMaxActiveClusters(&active, kCl2, &ocfg) == cudaSuccess && active >= 56)
              cl2Ok = 1;
          }
        }
        if (cl2Ok != 1) return false;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(112u); cfg.blockDim = dim3(Layout::THREADS);
        cfg.dynamicSmemBytes = Layout::BYTES; cfg.stream = STREAM;
        cudaLaunchAttribute at[2]{};
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = (trunkPdlMask() & (1 << 3)) ? 2 : 1;
        CK(cudaLaunchKernelEx(&cfg, kCl2, p));
        return true;
      };
      auto dispatchExp = [&](auto peaksTag) -> bool {
        if constexpr (decltype(peaksTag)::value) {
          if (expFmaRun >= 2) return launchCl2(peaksTag, std::integral_constant<int, 2>{});
          if (expFmaRun == 1) return launchCl2(peaksTag, std::integral_constant<int, 1>{});
        }
        return launchCl2(peaksTag, std::integral_constant<int, 0>{});
      };
      if constexpr (TILES >= 7 && LAST == 16) {
        if (peaksEnv ? dispatchExp(std::true_type{}) : launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
      } else if constexpr (TILES == 5 && LAST == 16) {
        if ((peaksEnv && peaks5Env) ? dispatchExp(std::true_type{}) : launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
      } else {
        if (launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
      }
    }
  }
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3(112u), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <bool E8, class OT, int TILES>
inline bool mixedQueriesGated(const Params& p, int sms) {
  constexpr int NST = (E8 || TILES < 9) ? 4 : 3;
  constexpr bool PEAKS = (TILES >= 7);
  using Layout = RBLay<4, NST, 32, E8, false, E8, true, E8, 2 * TILES, 0, false, false, false, true, (int)sizeof(OT), 16>;
  static_assert(Layout::BYTES <= 232448, "flash90 mixedQueriesGated smem");
  const int pairGroups = (TILES >> 1) * p.heads;
  const int singGroups = p.heads;
  if (pairGroups + singGroups > sms) return false;
  const int rg2 = (p.rows + 1) / 2, rg4 = (p.rows + 3) / 4;
  const long long nP = (long long)pairGroups * rg2;
  const long long nS = (long long)singGroups * rg4;
  const int pairedCTAs = std::max(pairGroups, std::min(sms - singGroups,
      (int)((sms * nP * 100 + (nP * 100 + nS * 115) / 2) / (nP * 100 + nS * 115))));
  const int singCTAs = sms - pairedCTAs;
  if (rg2 < pairedCTAs / pairGroups || rg4 < singCTAs / singGroups) return false;
  Params q = p;
  q.items = pairedCTAs;
  auto kernel = flash90K<4, NST, OT, 1, 32, E8, false, E8, true, false, E8, true, 2 * TILES, false, 0, 16, false, false, false, true, false, PEAKS, 0>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  return true;
}
template <bool E8>
inline void oddQueries(const Params& p, int tiles) {
  const int last = (p.n - 1) % BK + 1;
  if (last > 48) mixedQueries<E8, 9, BK>(p);
  else if (last > 32) mixedQueries<E8, 9, 48>(p);
  else if (last > 16) mixedQueries<E8, 9, 32>(p);
  else if (tiles == 5) mixedQueries<E8, 5>(p);
  else if (tiles == 7) mixedQueries<E8, 7>(p);
  else mixedQueries<E8, 9>(p);
}
// Resident bias for 769..832 (13 half tiles) and 833..896 (14 E4M3 tiles) on 114 SMs (H100A 04f2748 / 115d4ef6).
template <bool E8, int LAST, int TILES = E8 ? 14 : 13>
inline void longBias(const Params& p, int sms) {
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, TILES, 0, !E8, false, true, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 longBias smem");
  constexpr bool usePeaks = (TILES == 13 && LAST == 16);
  static const int expFmaEnv = 2;
  const int expFmaRun = approxExpAllowed() ? expFmaEnv : 0;
  auto goLong = [&](auto expTag) {
    constexpr int expFma = decltype(expTag)::value;
    auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, TILES, false, 0, LAST, !E8, false, true, false, false, usePeaks, expFma>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if constexpr (usePeaks) {
    if (expFmaRun >= 2) goLong(std::integral_constant<int, 2>{});
    else if (expFmaRun == 1) goLong(std::integral_constant<int, 1>{});
    else goLong(std::integral_constant<int, 0>{});
  } else {
    goLong(std::integral_constant<int, 0>{});
  }
}
// OPUS f2c31a65 / ca76ec26: 2Q resident bias for 577..640 (10 tiles, L=600) in 16-bit (NST=3, MED4D) & 8-bit (NST=4).
template <bool E8, int LAST>
inline void medBias2Q(const Params& p, int sms) {
  constexpr int NST_M = E8 ? 4 : 3;
  static const int s16Ef = 14;
  static const int s8Ef  = 14;
  const int ef = approxExpAllowed() ? (E8 ? s8Ef : s16Ef) : 0;
  auto go = [&](auto efTag) {
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, NST_M, 32, E8, true, E8, true, false, 10, 0, !E8, false, true, false, 2, LAST>;
    static_assert(Layout::BYTES <= 232448, "flash90 medBias2Q smem");
    auto kernel = flash90K<4, NST_M, half, 1, 32, E8, true, E8, true, true, false, LAST < BK, 10, false, 0, LAST, !E8, false, true, false, false, true, EF>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (ef == 14) go(std::integral_constant<int, 14>{});
  else if (ef == 6) go(std::integral_constant<int, 6>{});
  else go(std::integral_constant<int, 0>{});
}
// 2Q resident bias for 193..256 (4 tiles, L=200): 16-bit (NO_GATE) & 8-bit (K8/Q8), NST=4, QSLOTS=2, PIPE, PEAKS, PRE_MASK, PDL.
#ifndef LF_SHORT200_HACC
#define LF_SHORT200_HACC 1
#endif
template <bool E8, int LAST>
inline void shortBias200(const Params& p, unsigned blocks) {
  using Layout = RBLay<4, 4, 32, E8, true, E8, true, false, 4, 0, !E8, false, false, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 shortBias200 smem");
  Params q = p;
#ifdef LF_D32_PVOVF
  q.pvOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (q.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { q.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  auto go = [&](auto efTag) {
    auto kernel = flash90K<4, 4, half, 1, 32, E8, true, E8, true, false, false, LAST < BK, 4, false, 0, LAST, !E8, false, false, false, false, true, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  };
  if (LF_SHORT200_HACC && q.approx && q.pvOvf) { go(std::integral_constant<int, 24>{}); return; }
  if constexpr (!E8) {
    if (q.approx) { go(std::integral_constant<int, 17>{}); return; }
  }
  go(std::integral_constant<int, 0>{});
}
// OPUS ca76ec26 / 30143ced: Template-stack D=16 R=4 rows x TQ=2 query tiles (4D grouped K+V TMA, register Q/G, NST=4, QSLOTS=2, 198,752 B, EF14).
template <int LAST, int EXP_FMA = 0>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 4, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_PAIR = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int item = (int)blockIdx.x + k * (int)gridDim.x;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    q0 = (rem - h * qtp) * (2 * BQ);
    row0 = rg * 4;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        barExpect(qFull + qs, Q_PAIR);
        tma3(dst + 0 * Q_TILE, &p.mq8, qFull + qs, h * D,          q0, row0);
        tma3(dst + 1 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q0, row0);
        tma3(dst + 2 * Q_TILE, &p.mq8, qFull + qs, h * D,          q1, row0);
        tma3(dst + 3 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q1, row0);
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) barWait(empty + s, ((u >> 2) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, STG);
          tma3(st,          &p.mb, full + s, t * BK, q0, h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 2 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t qSlotOff = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 2048u;
    const half* Q0s = reinterpret_cast<const half*>(smem + qSlotOff + 0 * Q_TILE);
    const half* G0s = reinterpret_cast<const half*>(smem + qSlotOff + 1 * Q_TILE);
    const half* Q1s = reinterpret_cast<const half*>(smem + qSlotOff + 2 * Q_TILE);
    const half* G1s = reinterpret_cast<const half*>(smem + qSlotOff + 3 * Q_TILE);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], ga0[2], gb0[2], ga1[2], gb1[2];
    qa0[0] = q2(Q0s, ql, qe);     qa0[1] = q2(Q0s, ql + 8, qe);
    qa0[2] = q2(Q0s, ql, qe + 8); qa0[3] = q2(Q0s, ql + 8, qe + 8);
    qa1[0] = q2(Q1s, ql, qe);     qa1[1] = q2(Q1s, ql + 8, qe);
    qa1[2] = q2(Q1s, ql, qe + 8); qa1[3] = q2(Q1s, ql + 8, qe + 8);
    if (!p.noGate) {
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        const int e = et * 8 + qe;
        ga0[et] = *reinterpret_cast<const uint32_t*>(G0s + ql * D + e);
        gb0[et] = *reinterpret_cast<const uint32_t*>(G0s + (ql + 8) * D + e);
        ga1[et] = *reinterpret_cast<const uint32_t*>(G1s + ql * D + e);
        gb1[et] = *reinterpret_cast<const uint32_t*>(G1s + (ql + 8) * D + e);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qSlot);
    float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u;
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint32_t* qa = tq == 0 ? qa0 : qa1;
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qa, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qa, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qa, kd);
      else mmaS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
                         __half2& peaks, __half2& threshold, uint32_t& bFold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      constexpr bool FOLD2 = (EXP_FMA == 19);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (FOLD2) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                 { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      const bool trig = FOLD2
          ? (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold))))
          : (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold))));
      if (trig) {
        __half2 both = FOLD2 ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                             : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = FOLD2 ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (FOLD2) {
          if (!(nf.x <= 65472.f && nf.y <= 65472.f) && p.pvOvf) atomicExch(p.pvOvf, 1u);
        }
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        constexpr float TH = FOLD2 ? 7.f : 8.f;
        threshold = __halves2half2(__float2half_rd(nf.x + TH), __float2half_rd(nf.y + TH));
        peaks = both;
        if constexpr (FOLD2) bFold = foldB192s(asU32(peaks));
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t bf0 = FOLD2 ? __byte_perm(bFold, bFold, 0x1010) : 0u;
      const uint32_t bf1 = FOLD2 ? __byte_perm(bFold, bFold, 0x3232) : 0u;
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        if constexpr (FOLD2) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
        } else {
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        }
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
      softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceF(o1); fenceF(l1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceF(o1); fenceF(l1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, const float (&o)[8], const float (&l)[4], const uint32_t (&ga)[2], const uint32_t (&gb)[2]) {
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    writeOut(q0,      o0, l0, ga0, gb0);
    writeOut(q0 + BQ, o1, l1, ga1, gb1);
  }
#endif
}
template <int LAST, int EXP_FMA = 0>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x4K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 3;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 4 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_G = O_Q + Q_QUAD;
  constexpr int O_BARS = O_G + Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp, nTrip = qtp - nQuad;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip) -> bool {
    const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    const int qi = rem - h * qtp;
    row0 = rg * 4;
    isTrip = (qi >= nQuad);
    q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip;
      const uint32_t qDst = su(smem) + O_Q, gDst = su(smem) + O_G;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip); ++k) {
        const uint32_t stgBytes = isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,              &p.mb, full + s, t * BK, q0,          h);
          tma3(st + BIAS_B,     &p.mb, full + s, t * BK, q0 + BQ,     h);
          tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          if (!isTrip) tma3(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 4 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
          ++u;
        };
        const int tStart = (k > 0) ? 1 : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        const uint32_t qCnt = isTrip ? 3u : 4u;
        barExpect(qFull, qCnt * (uint32_t)Q_TILE * (p.noGate ? 1u : 2u));
        tma3(qDst,              &p.mq, qFull, h * D, q0,          row0);
        tma3(qDst + Q_TILE,     &p.mq, qFull, h * D, q0 + BQ,     row0);
        tma3(qDst + 2 * Q_TILE, &p.mq, qFull, h * D, q0 + 2 * BQ, row0);
        if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq, qFull, h * D, q0 + 3 * BQ, row0);
        if (!p.noGate) {
          tma3(gDst,              &p.mg, qFull, 3 * Wd + h * D, q0,          row0);
          tma3(gDst + Q_TILE,     &p.mg, qFull, 3 * Wd + h * D, q0 + BQ,     row0);
          tma3(gDst + 2 * Q_TILE, &p.mg, qFull, 3 * Wd + h * D, q0 + 2 * BQ, row0);
          if (!isTrip) tma3(gDst + 3 * Q_TILE, &p.mg, qFull, 3 * Wd + h * D, q0 + 3 * BQ, row0);
        }
#pragma unroll 1
        for (int t = tStart; t < tiles; ++t) issueKV(t);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Off = O_Q + (uint32_t)wg * 2048u;
  const uint32_t g0Off = O_G + (uint32_t)wg * 2048u;
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr), qd2 = desc32(q2Addr), qd3 = desc32(q3Addr);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h; bool isTrip;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      const int tidWg = tid & 127, r = tidWg >> 1, c16 = tidWg & 1;
      const int col = (c16 ^ ((r >> 2) & 1)) * 8;
      uint4 v = reinterpret_cast<const uint4*>(smem + byteOff)[tidWg];
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      reinterpret_cast<uint4*>(smem + byteOff)[tidWg] = v;
    };
    scaleQTile(q0Off);
    scaleQTile(q0Off + Q_TILE);
    scaleQTile(q0Off + 2u * Q_TILE);
    if (!isTrip) scaleQTile(q0Off + 3u * Q_TILE);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint64_t qd, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      if constexpr (N == 16) mmaSTail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaSHalf_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS48_SS(S, qd, kd);
      else mmaS_SS(S, qd, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
                         __half2& peaks, __half2& threshold, uint32_t& bFold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      constexpr bool FOLD2 = (EXP_FMA == 19);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (FOLD2) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                 { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      const bool trig = FOLD2
          ? (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold))))
          : (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold))));
      if (trig) {
        __half2 both = FOLD2 ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                             : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = FOLD2 ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (FOLD2) {
          if (!(nf.x <= 65472.f && nf.y <= 65472.f) && p.pvOvf) atomicExch(p.pvOvf, 1u);
        }
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        constexpr float TH = FOLD2 ? 7.f : 8.f;
        threshold = __halves2half2(__float2half_rd(nf.x + TH), __float2half_rd(nf.y + TH));
        peaks = both;
        if constexpr (FOLD2) bFold = foldB192s(asU32(peaks));
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t bf0 = FOLD2 ? __byte_perm(bFold, bFold, 0x1010) : 0u;
      const uint32_t bf1 = FOLD2 ? __byte_perm(bFold, bFold, 0x3232) : 0u;
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        if constexpr (FOLD2) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
        } else {
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        }
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, int tq, const float (&o)[8], const float (&l)[4]) {
      const half* Gs = reinterpret_cast<const half*>(smem + g0Off + (uint32_t)tq * Q_TILE);
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const uint32_t g2 = *reinterpret_cast<const uint32_t*>(Gs + (ql + side * 8) * D + et * 8 + qe);
            const float2 gv = __half22float2(asH2(g2));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (isTrip) {
      float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {}, o2[8] = {}, l2[4] = {};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, qd0, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto step3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, qd1, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
        softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, qd2, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); fenceF(o1); fenceF(l1);
        softmaxPV(curS, carry, o2, l2, peaks2, thresh2, bFold2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, qd0, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); fenceF(o2); fenceF(l2);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); fenceF(o2); fenceF(l2);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
        }
      };
      step3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        step3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      step3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      step3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0,          0, o0, l0);
      writeOut(q0 + BQ,     1, o1, l1);
      writeOut(q0 + 2 * BQ, 2, o2, l2);
    } else {
      float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {}, o2[8] = {}, l2[4] = {}, o3[8] = {}, l3[4] = {};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, qd0, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto step4 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, qd1, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
        softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, qd2, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); fenceF(o1); fenceF(l1);
        softmaxPV(curS, carry, o2, l2, peaks2, thresh2, bFold2, firstTag, curW);
        loadQK_Q(3, t, curS, curPh, qd3, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); fenceF(o2); fenceF(l2);
        softmaxPV(curS, next, o3, l3, peaks3, thresh3, bFold3, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, qd0, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); fenceF(o3); fenceF(l3);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); fenceF(o3); fenceF(l3);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
        }
      };
      step4(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        step4(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      step4(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      step4(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0,          0, o0, l0);
      writeOut(q0 + BQ,     1, o1, l1);
      writeOut(q0 + 2 * BQ, 2, o2, l2);
      writeOut(q0 + 3 * BQ, 3, o3, l3);
    }
    // (the rows just written are what the copy engine stores next: a shared-memory write is not ordered before an async one
    //  without this fence)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}
template <int LAST>
inline void streamRows16_D16_4x4(const Params& p, int sms) {
  Params p2 = p;
#ifdef LF_D16_PVOVF
  p2.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (p2.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { p2.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  static const int d16EfEnv = -1;
  static const bool d16EfShort = false;
  const bool allowD16Approx = p2.approx && (p2.n >= 577 || d16EfShort);
  const int d16Ef = allowD16Approx ? (d16EfEnv >= 0 ? d16EfEnv : (p2.pvOvf ? 19 : 17)) : 0;
  constexpr size_t SMEM = 215104;
  auto go = [&](auto efTag) {
    auto kernel = streamRows16_D16_4x4K<LAST, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p2.items, sms)), dim3(640), SMEM, p2);
  };
  if (d16Ef == 19 && p2.pvOvf) go(std::integral_constant<int, 19>{});
  else if (d16Ef == 17 || d16Ef == 19) go(std::integral_constant<int, 17>{});
  else             go(std::integral_constant<int, 0>{});
}
template <int LAST>
inline void streamRows16_D16_4x2(const Params& p, int sms) {
  Params p2 = p;
#ifdef LF_D16_PVOVF
  p2.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (p2.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { p2.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  static const int d16EfEnv = -1;
  static const bool d16EfShort = false;
  const bool allowD16Approx = p2.approx && (p2.n >= 577 || d16EfShort);
  const int d16Ef = allowD16Approx ? (d16EfEnv >= 0 ? d16EfEnv : (p2.pvOvf ? 19 : 17)) : 0;
  constexpr size_t SMEM = 198752;
  auto go = [&](auto efTag) {
    auto kernel = streamRows16_D16_4x2K<LAST, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p2.items, sms)), dim3(640), SMEM, p2);
  };
  if (d16Ef == 19 && p2.pvOvf) go(std::integral_constant<int, 19>{});
  else if (d16Ef == 17 || d16Ef == 19) go(std::integral_constant<int, 17>{});
  else if (d16Ef == 16) go(std::integral_constant<int, 16>{});
  else if (d16Ef == 14) go(std::integral_constant<int, 14>{});
  else                  go(std::integral_constant<int, 0>{});
}
// At ten query tiles, keep the 110-block grid and its original
// K/V staging. Trim the last product to 32 or 48 live columns (H100A 86af215).
template <bool E8, int LAST>
inline void tenTiles(const Params& p, int sms) {
  constexpr int cap = E8 ? 13 : 10;
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, cap, !E8>;
  static_assert(Layout::BYTES <= 232448, "flash90 tenTiles smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, true, cap, false, E8, LAST, !E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)(sms / 10 * 10)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}

// Balance complete (query, head) sets and split the remaining rows (H100A 86af215).
template <bool E8>
inline void balancedQueries(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if constexpr (E8) {
    if (p.n > 784 && p.n <= 13 * BK) {
      if (last <= 32) longBias<true, 32, 13>(p, sms);
      else if (last <= 48) longBias<true, 48, 13>(p, sms);
      else longBias<true, BK, 13>(p, sms);
      return;
    }
  }
  if (p.n >= 769 && p.n <= 784) longBias<E8, 16, 13>(p, sms);
  else if (last <= 16) longBias<E8, 16>(p, sms);
  else if (last <= 32) longBias<E8, 32>(p, sms);
  else if (last <= 48) longBias<E8, 48>(p, sms);
  else longBias<E8, BK>(p, sms);
}

// D=64 four-warpgroup streaming (setmaxnreg 32/112): paired CTAs run 2Q x 2R (4s 8-bit / 3s 16-bit) and
// singleton CTAs cover an odd final query tile as 1Q x 4R (3s 8-bit / 2s 16-bit) in one launch, zero wasted QTs.
#ifndef LF_FLASH64_PVHACC
#define LF_FLASH64_PVHACC 1
#endif
template <bool E8, class OT, int LAST>
inline void mixedStream64(const Params& p, int sms) {
  constexpr int NST = E8 ? 4 : 3;
  using Layout = RBLay<4, NST, 64, E8, false, E8, false, E8, 8, 0, false, false, false, true, (int)sizeof(OT)>;
  static_assert(Layout::BYTES <= 232448, "flash90 D=64 mixedStream64 smem");
  Params q = p;
#ifdef LF_D16_PVOVF
  q.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (q.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { q.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  const int qt1 = (q.n + BQ - 1) / BQ;
  const int nPQ = qt1 / 2, rg2 = (q.rows + 1) / 2, rg4 = (q.rows + 3) / 4;
  const long long nP = (long long)nPQ * rg2 * q.heads;
  const long long nO = (qt1 & 1) ? (long long)rg4 * q.heads : 0;
  const int blocks = (int)std::min<long long>(nP + nO, sms);
  constexpr int oddPct = E8 ? 100 : 115;
  q.items = (nO == 0) ? blocks
                      : std::max(1, std::min(blocks - 1, (int)((blocks * nP * 100 + (nP * 100 + nO * oddPct) / 2) / (nP * 100 + nO * oddPct))));
  auto go = [&](auto pkTag, auto efTag) {
    auto kernel = flash90K<4, NST, OT, 1, 64, E8, false, E8, false, false, E8, LAST < BK, 8, false, 0, LAST, false, false, false, true, false,
                           decltype(pkTag)::value, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  };
  if constexpr (((std::is_same_v<OT, __nv_bfloat16> || std::is_same_v<OT, half>) && !E8) || (std::is_same_v<OT, uint8_t> && E8)) {
    if (LF_FLASH64_PVHACC && q.approx && q.pvOvf) { go(std::true_type{}, std::integral_constant<int, 24>{}); return; }
  }
  go(std::false_type{}, std::integral_constant<int, 0>{});
}

template <bool E8, class OT>
inline void launchMixedStream64(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if (last <= 16) mixedStream64<E8, OT, 16>(p, sms);
  else if (last <= 32) mixedStream64<E8, OT, 32>(p, sms);
  else if (last <= 48) mixedStream64<E8, OT, 48>(p, sms);
  else mixedStream64<E8, OT, BK>(p, sms);
}

// Four query tiles per round. Keep the keys and values from the first
// round in shared memory and stream only the bias for later rounds (H100A 37ba35e).
template <bool E8, int LAST>
inline void keepKV(const Params& p) {
  constexpr int tiles = E8 ? 16 : 12;
  using Layout = RBLay<4, 3, 32, E8, false, E8, false, false, tiles, 0, !E8, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 keepKV smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, false, false, false, LAST < BK, tiles, false, 0, LAST, !E8, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)(4 * p.rows)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
// H100A 8d9bb074: two adjacent query tiles share K/V over two rows on streamed E4M3 (18/20/22 tiles, 0 B spill).
template <int TILES, int LAST>
inline void streamPair8(const Params& p, int sms) {
  constexpr int stages = (TILES == 20) ? 5 : 6;
  constexpr int cap = (TILES == 20) ? 8 : (TILES - 2);
  using Layout = RBLay<4, stages, 32, true, true, true, false, false, cap, 0, false, false, false, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamPair8 smem");
  auto kernel = flash90K<4, stages, half, 1, 32, true, true, true, false, false, false, LAST < BK, cap, false, 0, LAST, false, false, false, false, false, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <int TILES>
inline void streamPairGrid8(const Params& p, int sms) {
  static_assert(TILES % 2 == 0 && TILES >= 18 && TILES <= 22);
  const int last = p.n - (TILES - 1) * BK;
  if (last <= 16) streamPair8<TILES, 16>(p, sms);
  else if (last <= 32) streamPair8<TILES, 32>(p, sms);
  else if (last <= 48) streamPair8<TILES, 48>(p, sms);
  else streamPair8<TILES, BK>(p, sms);
}

// The output projection owns the gate. Removing its shared memory
// reservation from both query buffers makes room for a fourth stage (H100A 663f837).
template <int LAST>
inline void streamRows16(const Params& p, int sms) {
  using Layout = RBLay<4, 4, 32, false, false, false, false, false, 8, 0, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamRows16 smem");
  static const bool s16Peaks = true;
  auto go = [&](auto pkTag) {
    constexpr bool PK = decltype(pkTag)::value;
    auto kernel = flash90K<4, 4, half, 1, 32, false, false, false, false, false, false, LAST < BK, 8, false, 0, LAST, true, false, false, false, false, PK>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (s16Peaks) go(std::true_type{});
  else          go(std::false_type{});
}
inline CUtensorMapL2promotion l2pEnum(int v) {
  return (v <= 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : (v == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : (v == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                  : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
inline CUtensorMap map3L2p(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "flash90 map3L2p failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
template <int R, int NST, class OT, int MB = 1, int D = 32>
void runR(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
          size_t ors, size_t ops, size_t irs = 0, size_t ips = 0) {
  const uint8_t* v8tBuf = V8T_BUF; const int v8tL = V8T_L, v8tT = V8T_T; const bool v8tPack = V8T_PACK;
  const uint8_t* kv16Buf = KV16_BUF; const int kv16L = KV16_L, kv16T = KV16_T;
  const bool biasT = BIAS_T;
  const float vShift = V_SHIFT;
  const bool qPacked = Q_PACKED;
  const bool qBytes = Q_BYTES;
  V8T_BUF = nullptr; V8T_PACK = false; KV16_BUF = nullptr; BIAS_T = false; V_SHIFT = 0.f; Q_PACKED = false; Q_BYTES = false;
  using L = RBLay<R, NST, D, false, false, false, false>;
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((flash90K<R, NST, OT, MB, D>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const long perEnv = -1L;
  const bool canSlice = (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half> &&
                         sms >= 114 && heads == 4 && rows == (size_t)n && GATE_OUT.in);
  const bool slice8 = canSlice && GATE_OUT.k8 && GATE_OUT.q8;
  const bool slice16 = canSlice && !GATE_OUT.k8;
  bool will4x3Rh = false;
  if ((slice8 || slice16) && n >= 769 && n <= 1400 && !PV_HACC_OFF && !PV_HACC_HOLD) {
    static const int fl4x3EnvA = -1;
    if (slice16) {
      static const bool s16_4x2A = true;
      static const int s16RhA = -1;
      static const int fl4x3MinQtA = 13;
      const int m16 = 2;
      const bool u4x3 = s16_4x2A && fl4x3EnvA != 0 && (fl4x3EnvA > 0 || ((n + BQ - 1) / BQ) >= fl4x3MinQtA) && (m16 == 1 || m16 == 2);
      will4x3Rh = u4x3 && (s16RhA > 0 || (s16RhA < 0 && (sms >= 132 || n <= 1280)));
    } else if (n >= 961) {
      static const bool s8_4x2A = true;
      static const int s8RhA = -1;
      const int m8 = 2;
      const bool u4x3 = s8_4x2A && fl4x3EnvA != 0 && (m8 == 1 || m8 == 2);
      will4x3Rh = u4x3 && (s8RhA < 0 || s8RhA != 0);
    }
  }
  const size_t autoPer = will4x3Rh ? ((size_t)1 << 20)
                       : (slice8 && n >= 960 && n <= 1200) ? (size_t)256
                       : (slice8 && n > 1200 && n <= 1400) ? (size_t)360
                       : ((size_t)1 << 20);
  const size_t rawPer = perEnv > 0 ? (size_t)perEnv : (perEnv == 0 ? ((size_t)1 << 20) : autoPer);
  const size_t per = (rawPer < rows && (rawPer & 3) && ((v8tBuf && v8tPack) || kv16Buf)) ? ((size_t)1 << 20) : rawPer;
  const size_t posS = ips ? ips : 4 * W;
  const size_t rowS = irs ? irs : (size_t)n * 4 * W;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)posS * 2, (uint64_t)rowS * 2 };
    static const int flQL2pEnv = -1;
    static const int flBL2pEnv = -1;
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                   { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B,
                   l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3)));
    p.out = out + at * ors; p.qBias = qBias; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = 1.f;
    p.noGate = false;
    p.approx = approxExpAllowed();
    if constexpr (D == 32 && std::is_same_v<OT, half>) { if (GATE_OUT.in) { p.noGate = true; GATE_OUT.att = true; } }
    const float vScale = (D == 32 && std::is_same_v<OT, half> && GATE_OUT.in) ? GATE_OUT.vScale : 1.f;
    struct VScaleGuard {
      float vs; bool ok = false; int n;
      ~VScaleGuard() { if (vs != 1.f && !ok) { fprintf(stderr, "flash90: scaled V (%g) reached non-PV_HACC consumer (n=%d)\n", vs, n); lfExit(1); } }
    } vsg{vScale, false, n};
    const bool qPreIn = (D == 32 && std::is_same_v<OT, half> && GATE_OUT.in && !GATE_OUT.k8 && GATE_OUT.q16Pre);
    struct QPreGuard {
      bool on; bool ok = false; int n;
      ~QPreGuard() { if (on && !ok) { fprintf(stderr, "flash90: prescaled f16 Q reached unhandled consumer (n=%d)\n", n); lfExit(1); } }
    } qpg{qPreIn, false, n};
    struct QBytesGuard {
      bool on; bool ok = false; int n;
      ~QBytesGuard() { if (on && !ok) { fprintf(stderr, "flash90: e4m3 16b Q reached unhandled consumer (n=%d)\n", n); lfExit(1); } }
    } qbg{qBytes, false, n};
    auto armQPre = [&]() {
      if (qPreIn) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
          fprintf(stderr, "flash90: prescaled f16 Q scale/bias mismatch (n=%d)\n", n); lfExit(1);
        }
        p.qPre = true; qpg.ok = true;
      }
    };
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1) {
      static const bool rb = true;
      const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
      const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
      if constexpr (std::is_same_v<OT, half>) {
        static const bool mixedOn = true;
        const bool mixed = mixedOn && rb && sms == 114 && heads == 4 && r == (size_t)n &&
                           (qt1 == 5 || qt1 == 7 || qt1 == 9);
        const bool long13Half = sms == 114 && heads == 4 && n >= 769 && n <= 784;
        const cuuint64_t shape[] = {W, (cuuint64_t)n, 4, r};
        const cuuint64_t pitch[] = {(cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2};
        auto kv4 = [&](CUtensorMap& map, cuuint32_t height, cuuint32_t depth = 1,
                       CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
          const cuuint32_t box[] = {32, height, 2, depth}, step[] = {1, 1, 1, 1};
          const CUresult rc = tc5a::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
              const_cast<half*>(qkvg + at * rowS), shape, pitch, box, step,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
              l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
        };
#if defined(LF_FLASH90_TU)
        const bool usePdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
        const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
        if (sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4) {
          const PvHaccPlan plKv16 = pvHaccPlan(n, heads, D, false, false);
          if (plKv16.useKeepKV) {
            const int last = (n - 1) % BK + 1;
            const auto kvL2 = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : 3);
            p.mq = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, {32, 64, 1},
                           CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                           { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 },
                           CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
            kv4(p.mk8, BK, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            p.outSc = 1.f / vScale; vsg.ok = true;
            checkPvHaccScale(p.outSc, p.n);
            p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
#ifndef LF_KEEPKV_TAIL
#define LF_KEEPKV_TAIL 1
#endif
#ifndef LF_Q6FOLD_TMA4
#define LF_Q6FOLD_TMA4 1
#endif
            if (LF_KEEPKV_TAIL && n >= 385 && n <= 400) {
              const CUtensorMap mTBias = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                  { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                  { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 16, 1 },
                  CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
              const CUtensorMap mTQ = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS,
                  dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
              if (LF_Q6FOLD_TMA4) {
                // WARP 39a8d5b0 #943: 4D TMA maps for flash90K_q6Fold K+V (16 KB in 1 tma4) and Q (8 KB in 2 tma4s)
                // stored in unused 16-bit Params slots p.mq8 (K+V) and p.mg (Q); p.bHint=1 signals validity.
                const cuuint32_t boxK4[] = { 32u, (cuuint32_t)BK, 2u, 2u };
                const cuuint32_t boxQ4[] = { 32u, (cuuint32_t)BQ, 1u, 2u };
                const cuuint32_t step4[] = { 1u, 1u, 1u, 1u };
                const CUresult rK = tc5a::encoder()(&p.mq8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                    const_cast<half*>(qkvg + at * rowS), shape, pitch, boxK4, step4,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                const CUresult rQ = tc5a::encoder()(&p.mg, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                    const_cast<half*>(qkvg + at * rowS), shape, pitch, boxQ4, step4,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                if (rK == CUDA_SUCCESS && rQ == CUDA_SUCCESS) p.bHint = 1;
              }
              launchKeepKVHaccTailTU(p, mTBias, mTQ, sms, STREAM, usePdl3);
            } else {
              launchKeepKVHaccTU(p, sms, false, last, STREAM, usePdl3);
            }
            continue;
          }
        }
#endif
        if ((mixed || long13Half) && p.noGate && !GATE_OUT.k8 && !(n <= 576 && stream16(n))) {
          if ((n - 1) % BK < 16) {
            // H100A 04b3289e / 615b126f / 115d4ef6: 4D combined K+V transfer ({32, height, 2, 1} SW64) in idle mk8 (full) and mg (16-key tail).
            kv4(p.mk8, BK);
            if (long13Half || qt1 == 5 || qt1 == 9) kv4(p.mg, 16);
            if (!long13Half && qt1 == 9) {
              p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
            }
          }
          if (long13Half) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            launchBalancedQueriesTU(p, sms, false, STREAM, usePdl3);
#else
            balancedQueries<false>(p, sms);
#endif
          }
          else oddQueries<false>(p, qt1);
          continue;
        }
        static const bool s200Qq = true;
        if (s200Qq && rb && sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n >= 193 && n <= 256 && nc <= sms && rg2 >= 1) {
          const int last = (n - 1) % BK + 1;
          const unsigned blocks = (unsigned)std::min((long long)nc * rg2, (long long)sms);
          if (last <= 16) shortBias200<false, 16>(p, blocks);
          else if (last <= 32) shortBias200<false, 32>(p, blocks);
          else if (last <= 48) shortBias200<false, 48>(p, blocks);
          else shortBias200<false, BK>(p, blocks);
          continue;
        }
        static const bool s600_4x2 = true;
        static const bool sOddSolo = true;
        static const bool medQq = true;
        if (!s600_4x2 && medQq && rb && sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n >= 577 && n <= 640 && r >= 16 &&
            (sms % 20 != 0 || rg2 % (sms / 20) == 0)) {
          const int last = (n - 1) % BK + 1;
          kv4(p.mk8, BK, 2, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
          if (last <= 16) medBias2Q<false, 16>(p, sms);
          else if (last <= 32) medBias2Q<false, 32>(p, sms);
          else if (last <= 48) medBias2Q<false, 48>(p, sms);
          else medBias2Q<false, BK>(p, sms);
          continue;
        }
        if (!s600_4x2 && rb && sms == 114 && p.noGate && heads == 4 && r == (size_t)n &&
            n >= 593 && n <= 624 && !GATE_OUT.k8) {
          if (n <= 608) tenTiles<false, 32>(p, sms);
          else tenTiles<false, 48>(p, sms);
          continue;
        }
        if (sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && stream16(n)) {
          const int last = (n - 1) % BK + 1;
          static const bool lbOn = false;
          if (lbOn && n >= 769 && n <= 832) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            static const int lbL2p = 1;
            kv4(p.mk8, BK, 4, lbL2p == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            launchBalancedQueriesTU(p, sms, false, STREAM, usePdl3);
#else
            balancedQueries<false>(p, sms);
#endif
            continue;
          }
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
          // OPUS f2c31a65 / fdfea515 / fa6d67a1: 4x2 SS-WGMMA (AF3_FL_S16_4X2) vs rolled 0-spill 2Q, ROW_HEADS (n<=1280), L2_64B/NONE.
          static const int s16QqEnv = 1;
          static const int s16_4x2Env = 1;
          static const int s16RhEnv = -1;
          static const int s16L2Env = -1;
          static const int s16NstEnv = 0;
          const bool use4x2 = (s16_4x2Env != 0) && qt1 >= 4;
          const bool useQq = !use4x2 && (s16QqEnv != 0) && qt1 >= 16 && ((qt1 & 1) == 0);
          const PvHaccPlan pl16 = pvHaccPlan(n, heads, D, false, false);
          const bool use4x3_16 = use4x2 && pl16.use4x3;
          const bool rowHeads = (s16RhEnv >= 0) ? (s16RhEnv != 0) : ((use4x3_16 && sms >= 132 && n <= 1400) || n <= 1280);
          const int nst = (s16NstEnv == 3 || s16NstEnv == 4) ? s16NstEnv : (useQq ? 4 : 3);
#ifndef LF_FL16_HP
#define LF_FL16_HP 1
#endif
#ifndef LF_FL_PAIR8_R1
#define LF_FL_PAIR8_R1 1
#endif
          const bool hp16Q = (LF_FL16_HP != 0) && rowHeads && n >= 769 && (qt1 & 3) != 2 &&
                             !((LF_FL_PAIR8_R1 != 0) && (qt1 & 3) == 1 && last <= 32);
          const CUtensorMapL2promotion l2p = l2pEnum(s16L2Env >= 0 ? s16L2Env : (rowHeads ? 3 : 1));
          const CUtensorMapL2promotion qL2pS16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (hp16Q ? 2 : (rowHeads ? 3 : 0)));
          if (use4x2) p.items = qtp * rg4 * heads;
          else if (useQq) p.items = qtp * rg2 * heads;
          const cuuint32_t rr4 = (use4x2 || !useQq) ? 4u : 2u;
          kv4(p.mk8, BK, rr4, l2p);
          p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS,
                          dims, strides, {32, 64, rr4},
                          use4x2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE, qL2pS16);
          if (use4x2) {
            if (use4x3_16) {
              p.outSc = 1.f / vScale; vsg.ok = true;
              checkPvHaccScale(p.outSc, p.n);
              p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
              const int pShift = (pl16.vScaleK > 0) ? 0 : (n > 1400 ? 3 : 0);
              if (pl16.use4x4 && pl16.mode == 2 && pShift == 0) {
                armQPre();
                if (kv16Buf && kv16L == n && rows == (size_t)n && (at & 3) == 0 && kv16PackWillConsume(n, heads, D)) {
                  const size_t rg4Slice = (r + 3) >> 2;
                  if (qBytes) {
                    if (!p.qPre) { fprintf(stderr, "flash90: Q_BYTES requires prescaled Q (n=%d)\n", n); lfExit(1); }
                    const auto qL2Pk16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                    { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk16);
                    p.qHp = n;
                    p.qBytes = true;
                    qbg.ok = true;
                  } else if (qPacked) {
                    const auto qL2Pk16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * (size_t)n * 32u,
                                    { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 64, (uint64_t)n * 64u },
                                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2Pk16);
                    p.qHp = n;
                  } else {
                    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * (size_t)n * 128u,
                                    { 128, (uint64_t)n, r }, { 256, (uint64_t)n * 256u },
                                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2pS16);
                  }
                  p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv16Buf + (at >> 2) * (size_t)kv16T * 131072u,
                                  { 128, (uint64_t)kv16T * 1024, (uint64_t)rg4Slice }, { 128, (uint64_t)kv16T * 131072 },
                                  { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
                  p.pv8tPack = true;
                  p.biasT = biasT;
                  p.vShift = vShift;
                }
                if (vShift != 0.f && p.vShift == 0.f) {
                  fprintf(stderr, "flash90: unconsumed V_SHIFT=%g (n=%d)\n", vShift, n); lfExit(1);
                }
                if (qPacked && p.qHp == 0) {
                  fprintf(stderr, "flash90: unconsumed 16b Q_PACKED (n=%d)\n", n); lfExit(1);
                }
                const int qtp4 = (qt1 + 3) / 4;
                p.items = qtp4 * rg4 * heads;
#if LF_O16_BYTES
                const bool doGatherE8_16 = GATE_OUT.wantGatherE8 && p.approx && p.outSc >= 16.f &&
                                           (rows == (size_t)n) &&
                                           (at == 0 ? (per >= rows || (per & 3) == 0) : GATE_OUT.gatherE8);
                if (doGatherE8_16) {
                  p.out = reinterpret_cast<uint8_t*>(out) + at * ors;
                  p.out8 = true;
                  GATE_OUT.gatherE8 = true;
                }
#endif
                const int bh = bHintMode();
                p.bHint = (uint8_t)((bh >= 2 || (bh == 1 && p.approx && n >= 768)) ? 1 : 0);
                launchStreamRows16_4x4TU(p, sms, last, rowHeads, pl16.mode, pShift, STREAM, usePdl3);
              } else {
                const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
                const int qtp3 = (qt1 - 2 * nPair) / 3 + nPair;
                p.items = qtp3 * rg4 * heads;
                launchStreamRows16_4x3TU(p, sms, last, rowHeads, pl16.mode, pShift, STREAM, usePdl3);
              }
            } else {
              if (pl16.mode == 1 || pl16.mode == 2) {
                p.outSc = 1.f / vScale; vsg.ok = true;
                checkPvHaccScale(p.outSc, p.n);
                p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
              } else if (vScale != 1.f) {
                fprintf(stderr, "flash90: scaled V reached FP32 16b 4x2 kernel (n=%d)\n", p.n); lfExit(1);
              }
              launchStreamRows16_4x2TU(p, sms, last, rowHeads, sOddSolo && ((qt1 & 1) != 0), pl16.mode, STREAM, usePdl3);
            }
          }
          else launchStreamRows16TU(p, sms, last, useQq, rowHeads, nst, STREAM, usePdl3);
#else
          kv4(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                             dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE);
          if (last <= 16) streamRows16<16>(p, sms);
          else if (last <= 32) streamRows16<32>(p, sms);
          else if (last <= 48) streamRows16<48>(p, sms);
          else streamRows16<BK>(p, sms);
#endif
          continue;
        }
        if (p.noGate && GATE_OUT.k8) {       // (the keys e4m3: their bytes at the head of the k quarter)
          const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
          const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
          p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          if (GATE_OUT.q8) {             // (the queries e4m3 at this scale over four: no bias, and the scale gin90 was told)
            if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            if (sms >= 114 && heads == 4) {
              const PvHaccPlan plKv8 = pvHaccPlan(n, heads, D, true, true);
              if (plKv8.useKeepKV) {
                const int last = (n - 1) % BK + 1;
                const auto bL2 = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : 3);
                p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
                p.outSc = 1.f / vScale; vsg.ok = true;
                checkPvHaccScale(p.outSc, p.n);
                p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
                launchKeepKVHaccTU(p, sms, true, last, STREAM, usePdl3);
                continue;
              }
            }
#endif
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (mixed && !(fl8_4x4_400On() && p.approx && n >= 385 && n <= 448) && !(n <= 576 && stream8(n))) {
              if (qt1 == 5 && (n - 1) % BK < 16) {
                // OPUS 765f0560 FIXED5 (K8 && Q8): MIXED Q uses p.mk8, so reuse unused p.mq8 (tail K {32,16,1} SW32) and p.mg (tail V {32,16,1} SW64).
                p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
                p.mg  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { (uint32_t)D, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
              }
              oddQueries<true>(p, qt1);
              continue;
            }
            static const int s200_8Env = 1;
            if (s200_8Env > 0 && rb && sms >= 114 && heads == 4 && n >= 193 && n <= 256 && nc <= sms && rg2 >= 1) {
              const int last = (n - 1) % BK + 1;
              const unsigned blocks = (unsigned)std::min((long long)nc * rg2, (long long)sms);
              if (last <= 16) shortBias200<true, 16>(p, blocks);
              else if (last <= 32) shortBias200<true, 32>(p, blocks);
              else if (last <= 48) shortBias200<true, 48>(p, blocks);
              else shortBias200<true, BK>(p, blocks);
              continue;
            }
            if (rb && n <= 512 && !(fl8_4x4_400On() && p.approx && n >= 385 && n <= 448) && !stream8(n)) {
              // Measured on H100 PCIe. Both schedules use the same TMA boxes for a short final
              // key tile. Keep a separate dynamic shared-memory attribute for each specialization.
              auto resident = [&](auto paired, unsigned blocks) {
                constexpr bool two = decltype(paired)::value;
                constexpr int stages = two ? 4 : 3;
                using Layout = RBLay<4, stages, 32, true, two, true, true>;
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, stages, OT, 1, 32, true, two, true, true, !two, false, tail>;
                  static LF_TLS bool ready = false;
                  if (!ready) {
                    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
                    ready = true;
                  }
                  trunkPdlLaunch<3>(kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
                };
                if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
              };
              // odd query-tile counts (e.g. 261 -> qt=5): 1Q RB eliminates the 20% padded tile (SPLIT_TAIL balances SMs)
              const int g1 = std::min(heads * rg4, sms / qt1);
              if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
                resident(std::false_type{}, (unsigned)(g1 * qt1));
                continue;
              }
              if (nc <= sms && rg2 >= 1) {
                resident(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
                continue;
              }
            }
            // OPUS f2c31a65 / ca76ec26: 8-bit 2Q medBias (577..640, BT=10, NST=4, EF14).
            static const bool med8On = true;
            if (!s600_4x2 && med8On && rb && sms >= 114 && heads == 4 && n >= 577 && n <= 640 && r >= 16 && (sms % 20 != 0 || rg2 % (sms / 20) == 0)) {
              const int last = (n - 1) % BK + 1;
              if (last <= 16) medBias2Q<true, 16>(p, sms);
              else if (last <= 32) medBias2Q<true, 32>(p, sms);
              else if (last <= 48) medBias2Q<true, 48>(p, sms);
              else medBias2Q<true, BK>(p, sms);
              continue;
            }
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            // OPUS 5b41766c / ca76ec26 / 85fa174e: 8-bit R=4 x TQ=2 (5.0 KiB/unit, NST=4, single k32 SS-WGMMA, EF14, ODD_SOLO) for 577..640 & 769..1400.
            static const bool s8_4x2Env = true;
            static const int  s8RhEnv   = -1;
            static const int  s8L2pEnv  = -1;
            if (s8_4x2Env && sms >= 114 && heads == 4 &&
                (stream8(n) ||
                 (fl8_4x4_400On() && p.approx && n >= 385 && n <= 448)) && qt1 >= 4) {
              const int last = (n - 1) % BK + 1;
              const PvHaccPlan pl8 = pvHaccPlan(n, heads, D, true, true);
              const bool use4x3_8 = pl8.use4x3;
              const bool useRh8 = (s8RhEnv >= 0) ? (s8RhEnv != 0) : ((use4x3_8 && n <= 1400) || n <= 1280);
              const auto kvL2 = l2pEnum(s8L2pEnv >= 0 ? s8L2pEnv : (useRh8 ? 3 : 1));
              const auto qL2  = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (useRh8 ? 3 : 0));
              const auto bL2  = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3));
              p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
              p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
              p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
              if (use4x3_8) {
                p.outSc = 1.f / vScale; vsg.ok = true;
                checkPvHaccScale(p.outSc, p.n);
                p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
                const int pShift = (pl8.vScaleK > 0) ? 0 : (n > 1400 ? 3 : 0);
                if (pl8.use4x4 && pl8.mode == 2 && pShift == 0) {
                  if (v8tBuf && v8tL == n && rows == (size_t)n && pv8tWillConsume(n, heads, D)) {
                    if (v8tPack && (at & 3) == 0) {
                      const size_t rg4Slice = (r + 3) >> 2;
                      if (qPacked) {
                        const auto qL2Pk = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                        p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                        reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                        { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                        { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk);
                        p.qHp = n;
                        p.qHint = (uint8_t)qHintMode();
                      } else {
                        p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                        reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 128u,
                                        { 128, (uint64_t)n, r }, { 128, (uint64_t)n * 128u },
                                        { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
                      }
                      p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf + (at >> 2) * (size_t)v8tT * 65536u,
                                     { 128, (uint64_t)v8tT * 512, (uint64_t)rg4Slice }, { 128, (uint64_t)v8tT * 65536 },
                                     { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
                      p.pv8t = true;
                      p.pv8tPack = true;
                      p.biasT = biasT;
                      p.vShift = vShift;
                    } else if (!v8tPack) {
                      p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf + at * (size_t)v8tT * 8192u,
                                     { 64, (uint64_t)v8tT * 128, (uint64_t)r }, { 64, (uint64_t)v8tT * 8192 },
                                     { 64, 32, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
                      p.pv8t = true;
                    }
                  } else if (kv16Buf && kv16L == n && rows == (size_t)n && (at & 3) == 0 && kv816PackWillConsume(n, heads, D)) {
                    const size_t rg4Slice = (r + 3) >> 2;
                    if (qPacked) {
                      const auto qL2Pk = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                      p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                      reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                      { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                      { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk);
                      p.qHp = n;
                      p.qHint = (uint8_t)qHintMode();
                    } else {
                      p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                      reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 128u,
                                      { 128, (uint64_t)n, r }, { 128, (uint64_t)n * 128u },
                                      { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
                    }
                    p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv16Buf + (at >> 2) * (size_t)kv16T * 98304u,
                                   { 128, (uint64_t)kv16T * 768, (uint64_t)rg4Slice }, { 128, (uint64_t)kv16T * 98304 },
                                   { 128, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
                    p.pv8t = false;
                    p.pv8tPack = true;
                    p.biasT = biasT;
                  }
                  if (vShift != 0.f && p.vShift == 0.f) {
                    fprintf(stderr, "flash90: unconsumed 8b V_SHIFT=%g (n=%d)\n", vShift, n); lfExit(1);
                  }
                  if (qPacked && p.qHp == 0) {
                    fprintf(stderr, "flash90: unconsumed 8b Q_PACKED (n=%d)\n", n); lfExit(1);
                  }
                  const int qtp4 = (qt1 + 3) / 4;
                  p.items = qtp4 * rg4 * heads;
                  static const int fl8_1f_g = 1;
                  const bool doGatherE8 = GATE_OUT.wantGatherE8 && p.approx && p.pv8t && p.pv8tPack && p.outSc >= 16.f &&
                                          (rows == (size_t)n) && (fl8_1f_g != 0) &&
                                          (at == 0 ? (per >= rows || (per & 3) == 0) : GATE_OUT.gatherE8);
                  if (doGatherE8) {
                    p.out = reinterpret_cast<uint8_t*>(out) + at * ors;
                    GATE_OUT.gatherE8 = true;
                  }
                  const bool useRh8Run = (p.qHp > 0 && qOrderMode() != 0 && s8RhEnv < 0) ? false : useRh8;
                  launchStreamRows8_4x4TU(p, sms, last, useRh8Run, doGatherE8 ? 10 : pl8.mode, pShift, STREAM, usePdl3);
                } else {
                  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
                  const int qtp3 = (qt1 - 2 * nPair) / 3 + nPair;
                  p.items = qtp3 * rg4 * heads;
                  launchStreamRows8_4x3TU(p, sms, last, useRh8, pl8.mode, pShift, STREAM, usePdl3);
                }
              } else {
                p.items = qtp * rg4 * heads;
                if (pl8.mode == 1 || pl8.mode == 2) {
                  p.outSc = 1.f / vScale; vsg.ok = true;
                  checkPvHaccScale(p.outSc, p.n);
                  p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
                } else if (vScale != 1.f) {
                  fprintf(stderr, "flash90: scaled V reached FP32 8b 4x2 kernel (n=%d)\n", p.n); lfExit(1);
                }
                launchStreamRows8_4x2TU(p, sms, last, useRh8, sOddSolo && ((qt1 & 1) != 0), pl8.mode, STREAM, usePdl3);
              }
              continue;
            }
#endif
            // Resident bias past 512 tokens to 832 (GH200 a46c225 / H100A 72d8ae5; AF3_FL_RBL=0 off)
            static const bool rbLong = true;
            if (rb && rbLong && n > 512 && n <= 13 * BK) {
              if (sms == 114 && heads == 4 && r == (size_t)n && n >= 593 && n <= 624) {
                if (n <= 608) tenTiles<true, 32>(p, sms);
                else tenTiles<true, 48>(p, sms);
                continue;
              }
              if (sms == 114 && heads == 4 && n >= 721 && r >= 96) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
                launchBalancedQueriesTU(p, sms, true, STREAM, usePdl3);
#else
                balancedQueries<true>(p, sms);
#endif
                continue;
              }
              const int g1 = std::min(heads * rg4, sms / qt1);
              if (g1 >= heads && heads * rg4 >= g1) {
                using LL = RBLay<4, 3, 32, true, false, true, true, false, 13>;
                static_assert(LL::BYTES <= 232448, "flash90 RB long smem");
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, false, tail, 13>;
                  static LF_TLS bool ready = false;
                  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
                  kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
                };
                if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
                continue;
              }
            }
            if (sms == 114 && heads == 4 && n > 13 * BK && n <= 1400) {
              const int last = (n - 1) % BK + 1;
              if (n >= 833 && n <= 896) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
                launchBalancedQueriesTU(p, sms, true, STREAM, usePdl3);
#else
                if (last <= 16) longBias<true, 16>(p, sms);
                else if (last <= 32) longBias<true, 32>(p, sms);
                else longBias<true, BK>(p, sms);
#endif
                continue;
              }
              if (n >= 961 && n <= 1024) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
                launchKeepKVTU(p, true, last, STREAM, usePdl3);
#else
                if (last <= 16) keepKV<true, 16>(p);
                else if (last <= 32) keepKV<true, 32>(p);
                else keepKV<true, BK>(p);
#endif
                continue;
              }
              static const bool pair8On = true;
              const bool useQq8 = pair8On && (qt1 == 18 || qt1 == 20 || (qt1 == 22 && last <= 48));
              const int prefix8 = (qt1 == 17 || qt1 == 18) ? 16 : ((qt1 == 21 || qt1 == 22) ? 20 : 0);
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
              static const bool s8Rh = true;
              if (useQq8) p.items = qtp * rg2 * heads;
              launchStreamRows8TU(p, sms, last, prefix8, useQq8, s8Rh, STREAM, usePdl3);
#else
              if (useQq8) {
                p.items = qtp * rg2 * heads;
                if (qt1 == 18) streamPairGrid8<18>(p, sms);
                else if (qt1 == 20) streamPairGrid8<20>(p, sms);
                else streamPairGrid8<22>(p, sms);
                continue;
              }
              auto stream8 = [&](auto prefix) {
                constexpr int full = decltype(prefix)::value;
                if (last <= 16) streamRows8<false, 16, full>(p, sms);
                else if (last <= 32) streamRows8<false, 32, full>(p, sms);
                else if (last <= 48) streamRows8<false, 48, full>(p, sms);
                else streamRows8<false, BK, full>(p, sms);
              };
              if (prefix8 == 16) stream8(std::integral_constant<int, 16>{});
              else if (prefix8 == 20) stream8(std::integral_constant<int, 20>{});
              else stream8(std::integral_constant<int, 0>{});
#endif
              continue;
            }
            // n > 512 (or AF3_FL_RB=0): 2 rows x 2 qt, 4 stages, ROW_HEADS=true + shortTail (bit-exact)
            p.items = qtp * rg2 * heads;
            using LS = RBLay<4, 4, 32, true, true, true, false>;
            auto launchS = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, OT, 1, 32, true, true, true, false, false, false, tail, 8, true>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LS::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), LS::THREADS, LS::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchS(std::true_type{});
            else launchS(std::false_type{});
            continue;
          }
          // K8 with f16 queries (AF2, or AF3_Q8=0): RB 4-stage to 512 tokens at even query-tile counts, else 2 rows x 2 qt 4-stage
          if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
            using LA = RBLay<4, 4, 32, true, true, false, true>;
            static LF_TLS bool attrRBA = false;
            if (!attrRBA) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA::BYTES)); attrRBA = true; }
            flash90K<4, 4, OT, 1, 32, true, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LA::THREADS, LA::BYTES, STREAM>>>(p);
            continue;
          }
          p.items = qtp * rg2 * heads;
          using LA4 = RBLay<4, 4, 32, true, true, false, false>;
          static LF_TLS bool attr8S = false;
          if (!attr8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA4::BYTES)); attr8S = true; }
          flash90K<4, 4, OT, 1, 32, true, true, false, false, false><<<(unsigned)std::min(p.items, sms), LA4::THREADS, LA4::BYTES, STREAM>>>(p);
          continue;
        }
      }
      // Gated Q8/K8/G8 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1 from gin256K<8, true>, both half and bf16 out)
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        static const bool mixedGOn = true;
        if (mixedGOn && rb && sms >= 114 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
          const bool ok = (qt1 == 5) ? mixedQueriesGated<true, OT, 5>(p, sms)
                        : (qt1 == 7) ? mixedQueriesGated<true, OT, 7>(p, sms)
                                     : mixedQueriesGated<true, OT, 9>(p, sms);
          if (ok) continue;
        }
        if (rb && n <= 512) {
          auto residentG = [&](auto paired, unsigned blocks) {
            constexpr bool two = decltype(paired)::value;
            using Layout = RBLay<4, 4, 32, true, two, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, OT, 1, 32, true, two, true, true, !two, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
              kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
          };
          const int g1 = std::min(heads * rg4, sms / qt1);
          if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
            residentG(std::false_type{}, (unsigned)(g1 * qt1));
            continue;
          }
          if (nc <= sms && rg2 >= 1) {
            residentG(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
            continue;
          }
        }
        static const bool rbLongG = true;
        if (rb && rbLongG && n > 512 && n <= 13 * BK) {
          const int g1 = std::min(heads * rg4, sms / qt1);
          if (g1 >= heads && heads * rg4 >= g1) {
            using LLG = RBLay<4, 3, 32, true, false, true, true, true, 13>;
            static_assert(LLG::BYTES <= 232448, "flash90 RB long gated smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, true, tail, 13>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LLG::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), LLG::THREADS, LLG::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
            continue;
          }
        }
        p.items = qtp * rg2 * heads;
        using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
        auto launchGS = [&](auto shortKeys) {
          constexpr bool tail = decltype(shortKeys)::value;
          auto kernel = flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true, tail, 8, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
          kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
        };
        if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchGS(std::true_type{});
        else launchGS(std::false_type{});
        continue;
      }
      // Gated f16 D=32 models (OpenDDE / Mol-1 / Protenix-2 / IntelliFold-2, both half and bf16 out):
      // general-heads MIXED RB at odd query-tile counts (qt1 = 5, 7, 9) with 16-key tail, else resident bias to 512 at even qt1.
      if constexpr (!std::is_same_v<OT, uint8_t>) {
        static const bool mixedGOn16 = true;
        if (mixedGOn16 && rb && sms >= 114 && !p.noGate && !GATE_OUT.k8 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
          if (qt1 >= 7) {
            const cuuint64_t shape[] = {(uint64_t)W, (uint64_t)n, 4, r};
            const cuuint64_t pitch[] = {(uint64_t)posS * 2, (uint64_t)W * 2, (uint64_t)rowS * 2};
            const cuuint32_t box[] = {32, BK, 2, 1}, step[] = {1, 1, 1, 1};
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * rowS), shape, pitch, box, step,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 MG K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
          }
          if (qt1 == 9) {
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                               { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          }
          const bool ok = (qt1 == 5) ? mixedQueriesGated<false, OT, 5>(p, sms)
                        : (qt1 == 7) ? mixedQueriesGated<false, OT, 7>(p, sms)
                                     : mixedQueriesGated<false, OT, 9>(p, sms);
          if (ok) continue;
        }
      }
      if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
        using LP = RBLay<4, 3, 32, false, true, false, true>;
        static LF_TLS bool attrRBP = false;
        if (!attrRBP) { CK(cudaFuncSetAttribute((flash90K<4, 3, OT, 1, 32, false, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES)); attrRBP = true; }
        flash90K<4, 3, OT, 1, 32, false, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LP::THREADS, LP::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1) {
      static const bool rb = true;
      static const bool group64 = true;
      static const bool m64 = true;
      const int qt1 = (n + BQ - 1) / BQ, rg2 = (int)((r + 1) / 2);
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated D=64 e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
          launchMixedStream64<true, OT>(p, sms);
          continue;
        }
        const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
        // Share K8+V16 across 3 query tiles (qt=5,6,8,9,12,...) or 2 rows x 2 query tiles (qt=4,7,10,13,17,...) with ROW_HEADS=true.
        if (sms >= 114 && group64 && qt1 >= 4) {
          const bool use3Q = (qt1 % 3 == 0) || (qt1 == 5) || (qt1 == 8);
          if (use3Q) {
            p.items = ((qt1 + 2) / 3) * (int)r * heads;
            using L3 = RBLay<3, 4, 64, true, true, true, false, true, 8, 3>;
            static_assert(L3::BYTES <= 232448, "flash90 D=64 FP8 3Q smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<3, 4, OT, 1, 64, true, true, true, false, false, true, tail, 8, true, 3>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), L3::THREADS, L3::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          } else {
            p.items = ((qt1 + 1) / 2) * rg2 * heads;
            using L2 = RBLay<4, 3, 64, true, true, true, false, true, 8, 2>;
            static_assert(L2::BYTES <= 232448, "flash90 D=64 FP8 2x2 smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, OT, 1, 64, true, true, true, false, false, true, tail, 8, true, 2>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), L2::THREADS, L2::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          }
          continue;
        }
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg2, sms / qt1);
          if (g1 >= heads && heads * rg2 >= g1) {
            using L64R = RBLay<2, 4, 64, true, false, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<2, 4, OT, 1, 64, true, false, true, true, true, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
            continue;
          }
        }
        using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
        static LF_TLS bool attr64S = false;
        if (!attr64S) { CK(cudaFuncSetAttribute((flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); attr64S = true; }
        flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true><<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
        continue;
      }
      if (GATE_OUT.vScale != 1.f) {                // (gin256F16 wrote the values scaled: d64f16VScale)
        if (!std::is_same_v<OT, __nv_bfloat16> || heads != 4 || p.noGate || qBias || posS != 4 * W) { fprintf(stderr, "flash90: scaled V for 64-wide heads reached another output\n"); lfExit(1); }
        GATE_OUT.att = true;
        p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, { (uint64_t)4 * W, (uint64_t)n, r }, { (uint64_t)4 * W * 2, (uint64_t)rowS * 2 },
                          { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.gate8 = reinterpret_cast<const uint8_t*>(qkvg + at * rowS);
        p.outSc = 1.f / GATE_OUT.vScale;
#if defined(LF_D16_PVOVF)
        p.pvOvf = d16PvOvf();
#else
        p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
#endif
        launchStream64x4x2TU(p, false, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
        continue;
      }
      // D=64 FP16 (--no-fp8 Chai-1): four-warpgroup streaming 2Q x 2R + odd 1Q x 4R (AF3_FL_M64=0 for legacy 3Q/2R).
      if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
        launchMixedStream64<false, OT>(p, sms);
        continue;
      }
      // D=64 FP16 (--no-fp8 Chai-1, H100A f074383): share K/V across 3 query tiles when qt >= 6 (else 2R) with ROW_HEADS=true.
      if (sms >= 114 && group64 && n >= 193) {
        const bool shortKeys = (n - 1) % BK < 16;
        const bool triple = qt1 >= 6 && (qt1 % 3 != 1 || qt1 >= 12);
        if (triple) {
          p.items = ((qt1 + 2) / 3) * (int)r * heads;
          using L3F = RBLay<3, 3, 64, false, true, false, false, false, 8, 3>;
          static_assert(L3F::BYTES <= 232448, "flash90 D=64 FP16 3Q smem");
          auto launch = [&](auto shortTailTag) {
            constexpr bool tail = decltype(shortTailTag)::value;
            auto kernel = flash90K<3, 3, OT, 1, 64, false, true, false, false, false, false, tail, 8, true, 3>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3F::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L3F::THREADS, L3F::BYTES, STREAM>>>(p);
          };
          if (shortKeys) launch(std::true_type{}); else launch(std::false_type{});
        } else {
          using L2F = RBLay<2, 3, 64, false, false, false, false, false, 8>;
          auto launch = [&](auto shortTailTag) {
            constexpr bool tail = decltype(shortTailTag)::value;
            auto kernel = flash90K<2, 3, OT, 1, 64, false, false, false, false, false, false, tail, 8, true>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2F::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L2F::THREADS, L2F::BYTES, STREAM>>>(p);
          };
          if (shortKeys) launch(std::true_type{}); else launch(std::false_type{});
        }
        continue;
      }
    }
    // (opus-55-opt-h100 ce54290) 16-bit D=32 resident bias at R=5 where 5 key tiles hold the bias (<= 320 tokens):
    // 21 warps/SM for 17 via setmaxnreg producer group (24 / 88 regs). AF3_FL_R5=0 for the 4-group form.
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && !std::is_same_v<OT, uint8_t>) {
      static const bool r5 = true;
      static const bool rb5 = true;
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + 4) / 5), sms / qt);
      if (r5 && rb5 && sms == 114 && r >= 64 && n >= 193 && qt <= 5 && groups >= heads) {
        p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + 4) / 5) * heads);
        auto launch = [&](auto tail) {
          using Layout = RBLay<5, 3, 32, false, false, false, true, false, 5>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 five-group shared memory");
          auto kernel = flash90K<5, 3, OT, 1, 32, false, false, false, true, true, false, decltype(tail)::value, 5>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if ((n - 1) % BK < 16) launch(std::true_type{});
        else launch(std::false_type{});
        continue;
      }
    }
    if constexpr ((D == 32 || D == 64) && R * D == 128 && NST == 3 && MB == 1) {
      // H100A 9f03227: pin up to 10 FP16 bias tiles for odd D=32 query counts and shorten
      // 1-16 key tails via m64n16k16 on D=32 & D=64 FP16 grid attention.
      constexpr bool resident = D == 32;
      constexpr int capacity = 10;
      static const bool rb = true;
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + R - 1) / R), sms / qt);
      const bool shortKeys = (n - 1) % BK < 16;
      if (sms >= 114 && r >= 64 && n >= 193 && qt <= capacity &&
          (resident ? (rb && groups >= heads) : shortKeys)) {
        auto launch = [&](auto tail) {
          using Layout = RBLay<R, NST, D, false, false, false, resident, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 shared memory");
          auto kernel = flash90K<R, NST, OT, MB, D, false, false, false, resident, resident, false, decltype(tail)::value, capacity>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          const int blocks = resident ? groups * qt : std::min(p.items, sms);
          kernel<<<(unsigned)blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) launch(std::true_type{});
        else if constexpr (resident) launch(std::false_type{});
        continue;
      }
    }
    if constexpr (D == 16 && R == 4 && NST == 3 && MB == 1) {
      // Template-stack D=16 attention (OPUS fdfea515 / ca76ec26):
      // - qt >= 16 (or qt == 16): streamRows16_D16_4x2 (2Q x 4R, 4D K/V TMA, reg Q/G, NST=4, QSLOTS=2)
      // - 7 <= qt <= 16: LONG_BIAS BT=16 NST=4 with ZERO_Y, PIPE, PEAKS, 4 tail widths, PDL
      // - qt > 16 fallback: NST=4 streamed with ZERO_Y, PIPE, PEAKS, 4 tail widths, PDL
      // - qt <= 10 (n >= 128): resident bias BT=10 NST=4
      static const bool d16Opt = true;
      static const int d16_4x4 = 1;
      static const int d16_4x4MinQt = 9;
      static const int d16_4x2 = 2; // 0=off, 1=qt==16, 2=qt>=7
      static const bool d16Rb = true;
      static const bool rb16 = true;
      const int qt = (n + BK - 1) / BK;
      const int last = (n - 1) % BK + 1;
      if constexpr (std::is_same_v<OT, half>) {
        if (d16Opt && sms >= 114 && qt >= 7) {
          const int rg4 = (int)((r + 3) / 4);
          if (d16_4x4 && qt >= d16_4x4MinQt) {
            const int qtp4 = (qt + 3) / 4;
            p.items = heads * rg4 * qtp4;
            p.mq = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                           CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                           CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            const cuuint64_t shape4[] = { W, (cuuint64_t)n, 4u, r };
            const cuuint64_t pitch4[] = { (cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2 };
            const cuuint32_t box4[] = { 16u, (cuuint32_t)BK, 2u, 4u }, step4[] = { 1u, 1u, 1u, 1u };
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * rowS), shape4, pitch4, box4, step4,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 streamRows16_D16_4x4 4D K/V map failed (%d)\n", (int)rc); lfExit(1); }
            if (last <= 16)      streamRows16_D16_4x4<16>(p, sms);
            else if (last <= 32) streamRows16_D16_4x4<32>(p, sms);
            else if (last <= 48) streamRows16_D16_4x4<48>(p, sms);
            else                 streamRows16_D16_4x4<BK>(p, sms);
            continue;
          }
          if ((d16_4x2 == 1 && qt == 16) || (d16_4x2 >= 2 && qt >= 7)) {
            const int qtp16 = (qt + 1) / 2;
            p.items = heads * rg4 * qtp16;
            p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            const cuuint64_t shape4[] = { W, (cuuint64_t)n, 4u, r };
            const cuuint64_t pitch4[] = { (cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2 };
            const cuuint32_t box4[] = { 16u, (cuuint32_t)BK, 2u, 4u }, step4[] = { 1u, 1u, 1u, 1u };
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * rowS), shape4, pitch4, box4, step4,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 streamRows16_D16_4x2 4D K/V map failed (%d)\n", (int)rc); lfExit(1); }
            if (last <= 16)      streamRows16_D16_4x2<16>(p, sms);
            else if (last <= 32) streamRows16_D16_4x2<32>(p, sms);
            else if (last <= 48) streamRows16_D16_4x2<48>(p, sms);
            else                 streamRows16_D16_4x2<BK>(p, sms);
            continue;
          }
          const int pairs = heads * qt;
          const int sets = pairs > 0 ? (sms / pairs) : 0;
          const int spare = sms - sets * pairs;
          const bool canLongRb = rb16 && d16Rb && qt <= 16 && sets >= 1 && rg4 >= sets && (spare > 0 || (rg4 % sets) == 0);
          if (canLongRb) {
            auto goLb = [&](auto lastTag) {
              constexpr int LAST_ = decltype(lastTag)::value;
              using Layout = RBLay<4, 4, 16, false, false, false, true, false, 16, 0, false, false, true, false, 2, LAST_>;
              static_assert(Layout::BYTES <= 232448, "flash90 D=16 LONG_BIAS smem");
              auto kernel = flash90K<4, 4, OT, 1, 16, false, false, false, true, true, false, LAST_ < BK, 16, false, 0, LAST_, false, false, true, false, false, true, 0>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
              trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
            };
            if (last <= 16) goLb(std::integral_constant<int, 16>{});
            else if (last <= 32) goLb(std::integral_constant<int, 32>{});
            else if (last <= 48) goLb(std::integral_constant<int, 48>{});
            else goLb(std::integral_constant<int, BK>{});
            continue;
          }
          auto goSt = [&](auto lastTag) {
            constexpr int LAST_ = decltype(lastTag)::value;
            using Layout = RBLay<4, 4, 16, false, false, false, false, false, 8, 0, false, false, false, false, 2, LAST_>;
            static_assert(Layout::BYTES <= 232448, "flash90 D=16 stream smem");
            auto kernel = flash90K<4, 4, OT, 1, 16, false, false, false, false, false, false, LAST_ < BK, 8, false, 0, LAST_, false, false, false, false, false, true, 0>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
            trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
          };
          if (last <= 16) goSt(std::integral_constant<int, 16>{});
          else if (last <= 32) goSt(std::integral_constant<int, 32>{});
          else if (last <= 48) goSt(std::integral_constant<int, 48>{});
          else goSt(std::integral_constant<int, BK>{});
          continue;
        }
      }
      constexpr int capacity = 10;
      const int groups = std::min(heads * (int)((r + 3) / 4), sms / qt);
      if (rb16 && d16Rb && sms >= 114 && n >= 128 && qt <= capacity && groups >= heads) {
        const bool shortKeys = (n - 1) % BK < 16;
        auto go = [&](auto tailTag) {
          constexpr bool tail = decltype(tailTag)::value;
          using Layout = RBLay<4, 4, 16, false, false, false, true, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 D=16 RB shared memory");
          auto kernel = flash90K<4, 4, OT, 1, 16, false, false, false, true, true, false, tail, capacity, false, 0, 16, false, false, false, false, false, true>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) go(std::true_type{}); else go(std::false_type{});
        continue;
      }
    }
    flash90K<R, NST, OT, MB, D><<<(unsigned)std::min(p.items, sms * MB), L::THREADS, L::BYTES, STREAM>>>(p);
  }
}
// the shipped form: four rows a block, a ring of three, one block an SM - on a GH200, against flashGrid2R's 64-key form (ms a call,
// rows = tokens; 2,048 at 512 rows; test_flash90): 256 0.070 / 0.083, 384 0.179 / 0.205, 512 0.351 / 0.419, 768 0.983 / 1.202,
// 1,024 2.139 / 2.622, 2,048 3.840 / 5.247 - the outputs identical to the bit. (One to three rows a block and two to four blocks
// an SM were level or behind at every length: 512 0.367-0.391, 1,024 2.33-2.49; a ring of two at four rows 0.391 / 2.40.)
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
// Gated f16 Q, K, V and G at more than four heads (Mol-1, OpenDDE), V at GATE_OUT.vScale: the 4 x 4 kernel, bf16 out through the gates.
inline void runGated16(const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale, size_t ors, size_t ops) {
  const bool qBytes = Q_BYTES; Q_BYTES = false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (stride % 8 || rows > (size_t)1 << 20) { fprintf(stderr, "flash90: gated 4 x 4: bias stride %d, %zu rows\n", stride, rows); lfExit(1); }
  GATE_OUT.att = true;
  const size_t W = (size_t)heads * 32;
  const bool rowHeads = (sms >= 132 && n <= 1400) || n <= 1280;
  const auto l2 = l2pEnum(rowHeads ? 3 : 1), qL2 = l2pEnum(rowHeads ? 3 : 0);
  Params p{};
  const cuuint64_t shape[] = {(uint64_t)W, (uint64_t)n, 4, rows}, pitch[] = {(uint64_t)4 * W * 2, (uint64_t)W * 2, (uint64_t)n * 4 * W * 2};
  const cuuint32_t box[] = {32, BK, 2, 4}, step[] = {1, 1, 1, 1};
  const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, const_cast<half*>(qkvg), shape, pitch, box, step,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 gated K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
  if (qBytes) {
    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg), { (uint64_t)8 * W, (uint64_t)n, rows },
                    { (uint64_t)8 * W, (uint64_t)n * 8 * W }, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
    p.qPre = true;
    p.qBytes = true;
  } else {
    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, { (uint64_t)4 * W, (uint64_t)n, rows }, { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2);
  }
  p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads }, { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                 { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(n > 1024 ? 0 : 3));
  p.out = out; p.outRowStride = ors; p.outPosStride = ops;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.outSc = 1.f / GATE_OUT.vScale; p.approx = approxExpAllowed();
  p.gate8 = reinterpret_cast<const uint8_t*>(qkvg);
  p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
  p.items = ((n + BQ - 1) / BQ + 3) / 4 * (int)((rows + 3) / 4) * heads;
  launchStreamRows16_4x4TU(p, sms, (n - 1) % BK + 1, rowHeads, 2, 0, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
}
#endif
template <class OT, int D = 32>
void runImpl(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
  if constexpr (D == 32 && std::is_same_v<OT, __nv_bfloat16>) {
    if (GATE_OUT.vScale != 1.f && !GATE_OUT.in && !GATE_OUT.k8) { runGated16(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops); return; }
  }
#endif
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}

// Gated Q8/K8/G8 direct e4m3 output (for fp8GemmTN output projection on PAIR16 wide/256-channel models).
template <int D>
void runGated8Impl(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  static_assert(D == 32 || D == 64, "runGated8 expects D=32 or D=64");
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  if (!GATE_OUT.k8 || !GATE_OUT.q8 || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
    fprintf(stderr, "flash90: runGated8 requires gated Q8/K8/G8 from gin256/ginw90\n"); lfExit(1);
  }
  GATE_OUT.att = true;
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool rb = true;
  constexpr int R = D == 64 ? 2 : 4;
  static const long perEnv8 = -1L;
  const size_t per = perEnv8 > 0 ? (size_t)perEnv8 : ((size_t)1 << 20);
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p{};
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
    p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.out = out + at * ors; p.qBias = nullptr; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = outSc; p.noGate = false; p.approx = approxExpAllowed();
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
    const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
    const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
    if (GATE_OUT.vScale != 1.f && (D != 32 || GATE_OUT.vScale != gated4x4VScale(n, heads, D))) { fprintf(stderr, "flash90: scaled V reached the unscaled gated kernels (n=%d)\n", n); lfExit(1); }
    if constexpr (D == 32) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
      if (GATE_OUT.vScale != 1.f) {
        const bool useRh = n <= 1400;
        const auto l2 = l2pEnum(useRh ? 3 : 1), bL2 = l2pEnum(n > 1024 ? 0 : 3);
        p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, l2);
        p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(useRh ? 3 : 0));
        p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, l2);
        p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
        p.outSc = 1.f / GATE_OUT.vScale; p.e8Sc = outSc;
        p.gate8 = reinterpret_cast<const uint8_t*>(qkvg + at * n * 4 * W);
        if (GATE_OUT.kvPack) {
          if (at || r != rows || r != (size_t)n || !p.approx) { fprintf(stderr, "flash90: packed keys and values for a part of the rows\n"); lfExit(1); }
          const uint64_t KT = ((uint64_t)n + 63) / 64;
          p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { (uint64_t)2 * W, (uint64_t)n, r }, { (uint64_t)2 * W, (uint64_t)n * 2 * W }, { 32, 64, 4 },
                          CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(useRh ? 3 : 0));
          p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack, { 128, KT * heads * 128, (uint64_t)rg4 }, { 128, KT * heads * 16384 }, { 128, 128, 1 },
                         CU_TENSOR_MAP_SWIZZLE_NONE, l2);
          p.pv8t = p.pv8tPack = true;
        }
        p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
        p.items = ((qt1 + 3) / 4) * rg4 * heads;
        launchStreamRows8_4x4TU(p, sms, (n - 1) % BK + 1, useRh, 2, 0, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
        continue;
      }
#endif
      static const bool mixedGOn8 = true;
      if (mixedGOn8 && rb && sms >= 114 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
        const bool ok = (qt1 == 5) ? mixedQueriesGated<true, uint8_t, 5>(p, sms)
                      : (qt1 == 7) ? mixedQueriesGated<true, uint8_t, 7>(p, sms)
                                   : mixedQueriesGated<true, uint8_t, 9>(p, sms);
        if (ok) continue;
      }
      if (rb && n <= 512) {
        auto residentG8 = [&](auto paired, unsigned blocks) {
          constexpr bool two = decltype(paired)::value;
          using Layout = RBLay<4, 4, 32, true, two, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, two, true, true, !two, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
            kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        };
        const int g1 = std::min(heads * rg4, sms / qt1);
        if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
          residentG8(std::false_type{}, (unsigned)(g1 * qt1));
          continue;
        }
        if (nc <= sms && rg2 >= 1) {
          residentG8(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
          continue;
        }
      }
      static const bool rbLongG = true;
      if (rb && rbLongG && n > 512 && n <= 13 * BK) {
        const int g1 = std::min(heads * rg4, sms / qt1);
        if (g1 >= heads && heads * rg4 >= g1) {
          using LL = RBLay<4, 3, 32, true, false, true, true, true, 13, 0, false, false, false, false, 1>;
          static_assert(LL::BYTES <= 232448, "flash90 RB long gated smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 32, true, false, true, true, true, true, tail, 13>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      if (sms == 114 && heads == 12 && n > 13 * BK && n <= 1400 && (n - 1) % BK / 16 == 1) {
        streamRows8<true, 32>(p, sms);
        continue;
      }
      p.items = qtp * rg2 * heads;
      using LGS = RBLay<4, 4, 32, true, true, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, true, true, false, false, true, tail, 8, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    } else {
      if (GATE_OUT.kvPack) {       // (gin256K<8,1,PACK>: a pair's queries and gate alone in qkvg, keys and values in blocks)
        if (at || r != rows || r != (size_t)n || heads != 4) { fprintf(stderr, "flash90: packed keys and values for a part of the rows\n"); lfExit(1); }
        const uint64_t KT = ((uint64_t)n + 63) / 64, rg2 = ((uint64_t)n + 1) / 2;
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { (uint64_t)2 * W, (uint64_t)n, r }, { (uint64_t)2 * W, (uint64_t)n * 2 * W },
                           { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack, { 128, KT * heads * 128, rg2 }, { 128, KT * heads * 16384 },
                          { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.gate8 = reinterpret_cast<const uint8_t*>(qkvg);
        p.e8Sc = outSc;
#if defined(LF_D16_PVOVF)
        p.pvOvf = d16PvOvf();
#else
        p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
#endif
        launchStream64x4x2TU(p, true, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
        continue;
      }
      static const bool m64 = true;
      if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
        launchMixedStream64<true, uint8_t>(p, sms);
        continue;
      }
      static const bool group64 = true;
      if (sms >= 114 && group64 && qt1 >= 4) {
        const bool use3Q = (qt1 % 3 == 0) || (qt1 == 5) || (qt1 == 8);
        if (use3Q) {
          p.items = ((qt1 + 2) / 3) * (int)r * heads;
          using L3 = RBLay<3, 4, 64, true, true, true, false, true, 8, 3, false, false, false, false, 1>;
          static_assert(L3::BYTES <= 232448, "flash90 D=64 FP8 3Q smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<3, 4, uint8_t, 1, 64, true, true, true, false, false, true, tail, 8, true, 3>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L3::THREADS, L3::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        } else {
          p.items = ((qt1 + 1) / 2) * rg2 * heads;
          using L2 = RBLay<4, 3, 64, true, true, true, false, true, 8, 2, false, false, false, false, 1>;
          static_assert(L2::BYTES <= 232448, "flash90 D=64 FP8 2x2 smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 64, true, true, true, false, false, true, tail, 8, true, 2>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L2::THREADS, L2::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        }
        continue;
      }
      if (rb && n <= 512) {
        const int g1 = std::min(heads * rg2, sms / qt1);
        if (g1 >= heads && heads * rg2 >= g1) {
          using L64R = RBLay<2, 4, 64, true, false, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, true, true, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      using L64S = RBLay<2, 4, 64, true, false, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, false, false, true, tail>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    }
  }
}
#if !defined(LF_FLASH90_TU)
template <class OT, int D = 32>
inline void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  runImpl<OT, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}
template <class OT>
inline void runStrided(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, size_t ors, size_t ops,
                       size_t irs, size_t ips) {
  runR<4, 3, OT, 1, 32>(qkvg, bias, stride, out, n, heads, rows, scale, nullptr, ors, ops, irs, ips);
}
template <int D>
inline void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  runGated8Impl<D>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
}
#endif
#else
void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, size_t irs = 0, size_t ips = 0, unsigned* pvOvf = nullptr);
void tu_run16(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
void tu_run64(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
void tu_runGated8_32(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx);
void tu_runGated8_64(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);

template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  constexpr bool bf16 = std::is_same_v<OT, __nv_bfloat16>;
  const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
  const bool ap = approxExpAllowed();
#if !defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE
  PV8_APPROX = lfmath::allowApprox();
#else
  PV8_APPROX = ap;
#endif
  if constexpr (D == 32) {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf && n >= 193 && n <= 256) PV_HACC_USED = true;
    tu_run32(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3, ap, 0, 0, ovf);
  }
  else if constexpr (D == 16) {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
    tu_run16(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3, ap, ovf);
  } else {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
    tu_run64(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3, ap, ovf);
  }
}

// ...rows and positions at strides of their own in the input too (AlphaFold 2's MSA columns: the [rows][positions] grid read down)
template <class OT>
void runStrided(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, size_t ors, size_t ops,
                size_t irs, size_t ips) {
  const bool ap = approxExpAllowed();
#if !defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE
  PV8_APPROX = lfmath::allowApprox();
#else
  PV8_APPROX = ap;
#endif
  tu_run32(std::is_same_v<OT, __nv_bfloat16>, qkvg, bias, stride, out, n, heads, rows, scale, nullptr, ors, ops, STREAM,
           ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse(), ap, irs, ips);
}
template <int D>
void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
  const bool ap = approxExpAllowed();
#if !defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE
  PV8_APPROX = lfmath::allowApprox();
#else
  PV8_APPROX = ap;
#endif
  if constexpr (D == 32) tu_runGated8_32(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc, STREAM, usePdl3, ap);
  else {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
    tu_runGated8_64(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc, STREAM, usePdl3, ap, ovf);
  }
}
#endif
}  // namespace fl90
