#pragma once
// TEST ONLY (LF_Q16_BYTES=2, never shipped): the queries' bytes widened to halves in a buffer of their own, by the packed-by-head layout,
// so the writers can be checked against the present 16-bit reader.
namespace fl90 {
static __device__ unsigned long long Q16B_TOP = 0;      // bytes at the format's largest magnitude (|x| >= 432 before the conversion, clipped or not)
static __global__ void q16bWidenK(const uint16_t* in, uint32_t* out, size_t pairs) {
  unsigned top = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t w; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(w) : "h"(in[i])); out[i] = w;
    top += (in[i] & 0x7f) >= 0x7e; top += ((in[i] >> 8) & 0x7f) >= 0x7e;
  }
  if (top) atomicAdd(&Q16B_TOP, (unsigned long long)top);
}
static const half* q16bWiden(const half* qkvg, int n, int heads) {
  if (!Q_BYTES) return qkvg;
  static half* buf = nullptr; static size_t cap = 0;
  const size_t c = (size_t)n * n * heads * 32;
  if (c > cap) { CK(cudaMalloc(&buf, c * 2)); cap = c; fprintf(stderr, "q16b: queries stored as bytes, n %d\n", n); }
  q16bWidenK<<<8192, 256, 0, STREAM>>>(reinterpret_cast<const uint16_t*>(qkvg), reinterpret_cast<uint32_t*>(buf), c / 2);
  CK(cudaGetLastError());
  static long calls = 0; static double seen = 0; seen += (double)c;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone; CK(cudaStreamIsCapturing(STREAM, &cap));      // (no read-back while a graph is recorded)
  if (++calls % 480 == 0 && cap == cudaStreamCaptureStatusNone) {      // (five passes of 48 blocks, both directions; an eager test path, so the wait does not matter)
    unsigned long long t = 0; if (cudaMemcpyFromSymbol(&t, Q16B_TOP, sizeof t) == cudaSuccess)
      fprintf(stderr, "q16b: %ld calls, %.4g queries, %llu at the top code\n", calls, seen, t);
  }
  Q_BYTES = false; Q_PACKED = true;
  return buf;
}
}  // namespace fl90
