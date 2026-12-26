// mx8gout12host.cuh - host dispatcher and capture-safe per-weight cache for mx8gout12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_GOUT_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
#include <map>
#include <string>

namespace mx8go12 {

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
  bool active = false;
  RelaxedCaptureGuard() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
      prev = mode;
      active = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      cudaStreamCaptureMode restore = prev;
      (void)cudaThreadExchangeStreamCaptureMode(&restore);
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
  const float* wSrc = nullptr;
  int K = 0;
  int N = 0;
};

inline bool supportedK(int K) {
  return K == 256 || K == 320 || K == 384 || K == 448 || K == 512;
}

inline bool isExcludedPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 ||
         pre.compare(0, 14, "ddeConfidence.") == 0 ||
         pre.compare(0, 9,  "affinity.") == 0;
}

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    RelaxedCaptureGuard guard;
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

inline const Packed* packedWeights(const std::string& key, const float* Wsrc, int K, int N, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8)  CK(lfFree(kv.second.w8));
        if (kv.second.sfW) CK(lfFree(kv.second.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == Wsrc && it->second.K == K && it->second.N == N)
    return &it->second;
  // Never allocate/free or launch cold weight packing during CUDA Graph capture.
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.w8)  CK(lfFree(it->second.w8));
    if (it->second.sfW) CK(lfFree(it->second.sfW));
    cache.erase(it);
  }
  const size_t w8Bytes = (size_t)N * (size_t)K;
  const size_t sfBytes = (size_t)(N >> 6) * (size_t)(K >> 6) * 64u * sizeof(uint16_t);
  Packed p{};
  p.wSrc = Wsrc; p.K = K; p.N = N;
  CK(keptMalloc(&p.w8, w8Bytes));
  CK(keptMalloc(&p.sfW, sfBytes));
  if (!encodeWeightMap(&p.tmW, p.w8, K, N)) {
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
  packWeightsF32(Wsrc, p.w8, p.sfW, K, N, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = p);
}

inline bool runContig(const std::string& pre, const P16* g16,
                      P16* pairDst, size_t prs, int Wd, int C) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_GOUT_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isExcludedPrefix(pre)) return false;
  if (C < LF_MXFP8_GOUT_MIN_C || C <= 0 || (C % 64) != 0 || !supportedK(Wd)) return false;
  if (!g16 || !pairDst || prs < 16384 || prs > (size_t)UINT32_MAX) return false;
  const std::string wkey = pre + ".outputProjection";
  if (lenW(wkey) != (size_t)Wd * (size_t)C) return false;
  if ((((uintptr_t)g16 | (uintptr_t)pairDst) & 15u) != 0) return false;
  if (!fitsSmem(smemBytes(Wd))) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const float* WoutF32 = W(wkey);
  if (!WoutF32) return false;
  const Packed* p = packedWeights(pre + ".mx8go12", WoutF32, Wd, C, ovf);
  if (!p) return false;

  const bool ok = launchContig(Wd, &p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                               g16, pairDst, prs, C, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

}  // namespace mx8go12
#endif
