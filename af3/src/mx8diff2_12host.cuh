// mx8diff2_12host.cuh - host dispatcher, weight cache, and scratch management
// for Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB MXFP8 Diffusion Suite (mx8diff2_12_tu.cu).
// Included inside diffusion.cuh when LF_MXFP8_DIFF2_SM12 != 0 && LF_AF3_MAIN_TU && LF_FL90 && !LF_EF2_BUILD.
#pragma once
#include "mx8diff2_12.h"
#if LF_MXFP8_DIFF2_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <tuple>

namespace mx8df2 {

struct WEntry {
  uint8_t* w8 = nullptr;
  uint32_t* sf = nullptr;
  int K = 0, N = 0, Np = 0;
};

inline bool FORKS = false;      // RosettaFold3: its transition runs beside its attention (af3.cu)
inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const WEntry* packedWeight(const half* wPtr, int inK, int outN, int ldw, int colOff, int tag, unsigned* ovf) {
  using Key = std::tuple<const half*, int, int, int, int, int>;
  static LF_TLS std::map<Key, WEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(lfFree(v.w8));
        if (v.sf) CK(lfFree(v.sf));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, inK, outN, ldw, colOff, tag};
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  // Never cold-pack during stream capture: Wh() may have just enqueued conversion/concat on STREAM.
  if (capturingNow()) return nullptr;

  const int Np = (outN + 255) & ~255;
  WEntry e{};
  e.K = inK; e.N = outN; e.Np = Np;
  if (keptMalloc(&e.w8, (size_t)outN * (size_t)inK) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (keptMalloc(&e.sf, (size_t)(inK >> 7) * (size_t)Np * sizeof(uint32_t)) != cudaSuccess) {
    (void)cudaGetLastError();
    CK(lfFree(e.w8));
    return nullptr;
  }
  if (tag == 1) quantUpSwiglu2W(wPtr, e.w8, e.sf, inK, outN >> 1, Np, ovf, STREAM);
  else          quantWeightKM(wPtr, e.w8, e.sf, inK, outN, Np, ldw, colOff, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = e);
}

inline bool active() {
  // Active ONLY on Blackwell sm_120 (RTX 5090 / PRO 6000 / PRO 4000) & sm_121 (Spark GB10) in `default` mode:
  //   - Strictly excludes Chai-1 (!DENOISER16), HelixFold-3 (!seqIndexRope && !confidence.hf3),
  //     --fp8 --approx, --no-fp8, --no-fp8 --approx, and --f32.
  //   - Uses lever("diff.mx8df2", 256 MiB) instead of !SCRATCH_DIRECT so wide models (OpenDDE/Mol-1/IF-2) run on
  //     32 GB RTX 5090 with one consistent per-fold decision (O(1) inside capture, zero mid-fold flip).
  if (!MODEL_ON || !fp8Tensor() || lfmath::allowApprox() || DENOISER16) return false;
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (M.flag("trunk.dialect.seqIndexRope") || M.flag("confidence.hf3")) return false;
  if (!fitsSmem(49712u)) return false;
  return lever("diff.mx8df2", 256ull << 20);
}

#if (LF_MXFP8_DIFF2_SM12 & 4)
// Hybrid QKVg projection (C -> 4*Wd): exact FP16-F32 Q+K via cublasGemmEx + 2-CTA MXFP8 V+G (strided ldy=4*Wd).
inline bool runQkvHybrid(const half* X, half* qkvg, size_t rows, int C, int Wd, const std::string& wqName) {
  if (!active() || gemm16Sms() < 114 || rows < 64 || C <= 0 || (C & 127) != 0 || Wd <= 0 || (Wd & 15) != 0 ||
      !X || !qkvg || X == qkvg || (((uintptr_t)X | (uintptr_t)qkvg) & 15u) != 0)
    return false;
  const int nHalf = 2 * Wd, ldy = 4 * Wd;
  if ((ldy & 7) != 0 || (((uintptr_t)(qkvg + nHalf)) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(C, ldy) ||
      lenW(wqName) != (size_t)C * (size_t)ldy)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wqName);
  const WEntry* weVG = packedWeight(wPtr, C, nHalf, ldy, nHalf, 0, ovf);
  if (!weVG) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.mx8x2.s" : "dt.mx8x2", (size_t)M * (size_t)C);
  uint32_t* sfX = scratch<uint32_t>(isSide ? "dt.mx8sfx2.s" : "dt.mx8sfx2", (size_t)(C >> 7) * (size_t)Mp);
  const float one = 1.f, zero = 0.f;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, nHalf, M, C, &one, wPtr, CUDA_R_16F, ldy,
                  X, CUDA_R_16F, C, &zero, qkvg, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  fl90::PV_HACC_USED = true;
  quantF16(X, x8, sfX, M, Mp, C, ovf, STREAM);
  return launchGemm(x8, sfX, weVG->w8, weVG->sf, qkvg + nHalf, M, nHalf, C, Mp, weVG->Np, ldy, 1.f, ovf, STREAM);
}
#endif

#if (LF_MXFP8_DIFF2_SM12 & 2)
// Attention output projection (Wd -> C).
inline bool runLinear(const half* X, half* Y, size_t rows, int inK, int outN, const std::string& wName, float alpha = 1.f) {
  if (!active() || rows < 64 || inK <= 0 || (inK & 127) != 0 || outN <= 0 || (outN & 15) != 0 ||
      (outN & 7) != 0 || !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(inK, outN) || lenW(wName) != (size_t)inK * (size_t)outN)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wName);
  const WEntry* we = packedWeight(wPtr, inK, outN, outN, 0, 0, ovf);
  if (!we) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.mx8x2.s" : "dt.mx8x2", (size_t)M * (size_t)inK);
  uint32_t* sfX = scratch<uint32_t>(isSide ? "dt.mx8sfx2.s" : "dt.mx8sfx2", (size_t)(inK >> 7) * (size_t)Mp);
  fl90::PV_HACC_USED = true;
  quantF16(X, x8, sfX, M, Mp, inK, ovf, STREAM);
  return launchGemm(x8, sfX, we->w8, we->sf, Y, M, outN, inK, Mp, we->Np, outN, alpha, ovf, STREAM);
}
#endif

#if (LF_MXFP8_DIFF2_SM12 & 1)
// Fused 2-way SwiGLU FFW (!up), supporting both standard and noResidual (RosettaFold-3, incl. DT_FORK side stream).
inline bool runFusedFfw(const half* tn, half* proj, size_t rows, int C, int I,
                        const std::string& w1Name, const std::string& w2Name) {
  const int upCols = 2 * I;
  if (!active() || gemm16Sms() < 114 || rows < 64 || C <= 0 || (C & 127) != 0 || I < 128 || (I & 127) != 0 ||
      !tn || !proj || tn == proj || (((uintptr_t)tn | (uintptr_t)proj) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)upCols ||
      lenW(w1Name) != (size_t)C * (size_t)upCols || lenW(w2Name) != (size_t)I * (size_t)C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* w1Ptr = Wh(w1Name);
  const half* w2Ptr = Wh(w2Name);
  const WEntry* we1 = packedWeight(w1Ptr, C, upCols, upCols, 0, 1, ovf);
  const WEntry* we2 = packedWeight(w2Ptr, I, C, C, 0, 0, ovf);
  if (!we1 || !we2) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.mx8x2.s" : "dt.mx8x2", (size_t)M * (size_t)C);
  uint32_t* sfX = scratch<uint32_t>(isSide ? "dt.mx8sfx2.s" : "dt.mx8sfx2", (size_t)(C >> 7) * (size_t)Mp);
  uint8_t* g8 = scratch<uint8_t>(isSide ? "dt.mx8g2.s" : "dt.mx8g2", (size_t)M * (size_t)I);
  uint32_t* sfG = scratch<uint32_t>(isSide ? "dt.mx8sfg2.s" : "dt.mx8sfg2", (size_t)(I >> 7) * (size_t)Mp);
  if (FORKS && !isSide && !capturingNow()) {   // (the graph's transition runs on the side stream: its scratch, before the capture)
    scratch<uint8_t>("dt.mx8x2.s", (size_t)M * (size_t)C);
    scratch<uint32_t>("dt.mx8sfx2.s", (size_t)(C >> 7) * (size_t)Mp);
    scratch<uint8_t>("dt.mx8g2.s", (size_t)M * (size_t)I);
    scratch<uint32_t>("dt.mx8sfg2.s", (size_t)(I >> 7) * (size_t)Mp);
  }
  fl90::PV_HACC_USED = true;
  quantF16(tn, x8, sfX, M, Mp, C, ovf, STREAM);
  if (!launchUpSwiglu2(x8, sfX, we1->w8, we1->sf, g8, sfG, M, I, C, Mp, we1->Np, ovf, STREAM)) return false;
  return launchGemm(g8, sfG, we2->w8, we2->sf, proj, M, C, I, Mp, we2->Np, C, 1.f, ovf, STREAM);
}
#endif

}  // namespace mx8df2
#endif
