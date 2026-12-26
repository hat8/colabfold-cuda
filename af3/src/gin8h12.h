// gin8h12.h - AF3's unit of gridIn8hSm12K (gin8h12_tu.cu, a translation unit of its own: a kernel's code depends on the size
// of the unit it is compiled in, dev/af2.md): what af3.cu's unit calls. The host half (gin8h12host.cuh, in af3.cu's unit)
// decides when the form applies and prepares its e4m3 weights. --define=LF_GRIDIN8H_SM12=0: none of it compiled.
#pragma once
#ifndef LF_GRIDIN8H_SM12
#define LF_GRIDIN8H_SM12 1
#endif
#ifndef LF_GRIDIN8H_SM89
#define LF_GRIDIN8H_SM89 0
#endif
#if LF_GRIDIN8H_SM12 || LF_GRIDIN8H_SM89
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
namespace gin8h12 {
constexpr size_t SMEM = 49152;          // two 16 KB weight stages and a warp's 2 KB of staging each: two blocks an SM
constexpr float XN_SCALE_H = 1.f;       // (= f8k::XN_SCALE_H, pairTransition8hK's: the LayerNorm'd rows e4m3 as they are)
// both forms' code is in the binary for this card (sm_120 / sm_121 SASS, not an older architecture's PTX the driver runs, its
// body compiled out) and their shared memory raised - asked once, eagerly
bool ready(int cc);
// Wq f16 [128 k][512 n] -> W8 e4m3 [384 n][128 k] (q, k and v, K-contiguous), quarter q at 2^kq[q]
void quantize(const half* Wq, uint8_t* W8, const int kq[3], cudaStream_t stream);
// gridInK's contract in AF3's form (128 channels, 512 columns, no gate bias, k and v e4m3 into kv8; vt8: v there instead, transposed - gridInK's VT16, whole grid rows), rows
// 32-bit; inv: the quarters' 2^-kq; noGate: q, k and v alone (Track A's gate made by the output projection)
void launch(bool pairBf16, const float* pair, const float* lnScale, const float* lnOffset, const uint8_t* W8, const half* Wq,
            const float inv[3], half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads,
            int stride, bool swap, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t wRows, bool noGate, unsigned* pvOvf,
            float q8s, cudaStream_t stream);      // q8s: q in e4m3 times q8s (fusedtriangle.cuh's GRID_Q8), 0: f16
}  // namespace gin8h12
#endif
