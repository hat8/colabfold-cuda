// Optional 1D biases on the Hopper grid chain. Keep the original parameter types
// and kernel instantiations for models without these biases (and for af2/ef2).
#pragma once
#include <type_traits>

#ifndef LF_RF3_FUSE
#define LF_RF3_FUSE 1
#endif
#ifndef LF_GRIDBIAS90_FAST
#define LF_GRIDBIAS90_FAST 1
#endif

namespace gridbias90 {
static inline bool enabled() {
#if LF_RF3_FUSE && (defined(LF_AF3_MAIN_TU) || (defined(LF_PAIR90_TU_SPLIT) && (!defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE)))
  static const bool on = hopperKernels();
  return on;
#else
  return false;
#endif
}

template <class Base> struct Params : Base {
  const float* gateBias = nullptr;  // 128 elements, without the legacy qb - 384 offset
  const float* outBias = nullptr;
};
template <class T> inline constexpr bool biased = false;
template <class Base> inline constexpr bool biased<Params<Base>> = true;

// Explicit FP32 rounding: neither bias may be folded into a half weight or into
// the residual FMA. The unfused order is projection, bias, then sigmoid/residual.
__device__ __forceinline__ float add(float x, const float* b, int c) {
  return b ? __fadd_rn(x, __ldg(b + c)) : x;
}
__device__ __forceinline__ float gateHalf(float acc, float halfScale, const float* b, int c) {
  return 0.5f * add(__fmul_rn(acc, 2.f * halfScale), b, c);
}
__device__ __forceinline__ float residual(float x, float acc, float scale, const float* b, int c) {
  return __fadd_rn(x, add(__fmul_rn(acc, scale), b, c));
}

#if LF_GRIDBIAS90_FAST
// Stage before the kernel's existing CTA barrier. Each caller owns and checks
// its cache/metadata range; no new barrier, host cache or capture-time API.
// Keep the original pointer's presence: adding +0 is not an identity for -0.
__device__ __forceinline__ void stage(float* dst, const float* src, int tid) {
  if (tid < 128) dst[tid] = src ? __ldg(src + tid) : 0.f;
}

struct Pair {
  float lo, hi;
  bool present;
};

// One short-lived pair per channel pair, reused for both accumulator rows.
// Explicit shared PTX prevents generic/global loads and keeps the compiler from
// hoisting an entire 128-channel bias into registers across the persistent loop.
// The shared base and even c must be 8-byte aligned. Global biases need only the
// original float alignment (do not impose float2 alignment on model storage).
template <bool SHARED>
__device__ __forceinline__ Pair loadPair(const float* src, const float* cached, int c) {
  Pair b{0.f, 0.f, src != nullptr};
  if constexpr (SHARED) {
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(b.lo), "=f"(b.hi) : "r"((unsigned)__cvta_generic_to_shared(cached + c)) : "memory");
  } else if (src) {
    b.lo = __ldg(src + c); b.hi = __ldg(src + c + 1);
  }
  return b;
}

// Persistent kernels must not carry two global pointers (or their null tests)
// through unrelated WGMMA phases. Keep metadata in existing barrier padding;
// volatile shared loads materialize it only at the channel pair that needs it.
__device__ __forceinline__ void stagePointers(const float** dst, const float* gate,
                                             const float* out, int tid) {
  if (tid == 0) { dst[0] = gate; dst[1] = out; }
}
__device__ __forceinline__ void stageMask(unsigned* dst, const float* gate,
                                         const float* out, int tid) {
  if (tid == 0) *dst = unsigned(gate != nullptr) | (unsigned(out != nullptr) << 1);
}
__device__ __forceinline__ Pair loadIndirectPair(const float* const* slot, int c) {
  const float* src;
  asm volatile("ld.shared.u64 %0, [%1];\n" : "=l"(src)
               : "r"((unsigned)__cvta_generic_to_shared(slot)) : "memory");
  return loadPair<false>(src, nullptr, c);
}
template <unsigned BIT>
__device__ __forceinline__ Pair loadCachedPair(const float* cached, const unsigned* mask, int c) {
  Pair b;
  unsigned present;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%3];\nld.shared.u32 %2, [%4];\n"
               : "=f"(b.lo), "=f"(b.hi), "=r"(present)
               : "r"((unsigned)__cvta_generic_to_shared(cached + c)),
                 "r"((unsigned)__cvta_generic_to_shared(mask)) : "memory");
  b.present = (present & BIT) != 0;
  return b;
}
template <bool SHARED, unsigned BIT>
__device__ __forceinline__ Pair loadStoredPair(const float* cached, const void* meta, int c) {
  static_assert(BIT == 1 || BIT == 2, "gate/out bias bit");
  if constexpr (SHARED) return loadCachedPair<BIT>(cached, static_cast<const unsigned*>(meta), c);
  else return loadIndirectPair(static_cast<const float* const*>(meta) + (BIT == 2), c);
}
__device__ __forceinline__ float addValue(float x, float bias, bool present) {
  return present ? __fadd_rn(x, bias) : x;
}
__device__ __forceinline__ float gateHalfValue(float acc, float halfScale, float bias, bool present) {
  return 0.5f * addValue(__fmul_rn(acc, 2.f * halfScale), bias, present);
}
__device__ __forceinline__ float residualValue(float x, float acc, float scale, float bias, bool present) {
  return __fadd_rn(x, addValue(__fmul_rn(acc, scale), bias, present));
}
#endif
}  // namespace gridbias90
