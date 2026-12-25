// Separate translation unit for Hopper D=32 resident-bias grid attention kernels (flash90.cuh).
#define LF_FLASH90_TU 1
#define LF_D32_PVOVF 1
#include "tu_common.cuh"

static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl3 = true;
thread_local bool gApprox = false;
thread_local unsigned* gPvOvf = nullptr;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool pdlOn() { return gPdl3; }
static inline bool approxOn() { return gApprox; }
static inline unsigned* d32PvOvf() { return gPvOvf; }
static inline int trunkPdlMask() { return gPdl3 ? (1 << 3) : 0; }

namespace tc5a {
inline decltype(lf_tu::tmaEncoder()) encoder() { return lf_tu::tmaEncoder(); }
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

template <int BIT, class K, class... Args>
static inline void trunkPdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl3, std::forward<Args>(args)...);
}

#include "flash90.cuh"

namespace fl90 {

void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, size_t irs, size_t ips, unsigned* pvOvf) {
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  gPvOvf = pvOvf;
  if (irs) {                          // (runStrided)
    if (GATE_OUT.in) { fprintf(stderr, "flash90: a strided grid under GATE_OUT\n"); lfExit(1); }
    if (bf16Out && GATE_OUT.vScale != 1.f && !GATE_OUT.k8) { runGated16(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, irs, ips); return; }
    if (bf16Out) runR<4, 3, __nv_bfloat16, 1, 32>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops, irs, ips);
    else runR<4, 3, half, 1, 32>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops, irs, ips);
  } else if (bf16Out) runImpl<__nv_bfloat16, 32>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
  else runImpl<half, 32>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
}

void tu_runGated8_32(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx) {
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  runGated8Impl<32>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
}

}  // namespace fl90
