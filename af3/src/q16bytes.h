#pragma once
// 16-bit mode, --approx: the queries, already times the score scale and log2 e, STORED as e4m3 (saturating at 448) and read back as f16;
// every product stays 16-bit. The packed-by-head layout of the 8-bit mode's queries, in the first quarter of qkvg. The wide models'
// (ginw90F16K256, no KV16_BUF) stay by pair: of its 8 C bytes the queries are [0, C), the gates times 16 are [6 C, 7 C), e4m3 both; keys and
// values are f16 in [2 C, 6 C) as ever. Off until the reader takes it and FoldBench has scored it.
#ifndef LF_Q16_BYTES
#define LF_Q16_BYTES 0
#endif
// (the wide form at 256 channels, Protenix-2's: level to -0.5% of the trunk at 400 to 1,202 tokens on an H100, where Mol-1's gains 2.3%: not worth the rounding)
#ifndef LF_Q16_BYTES_256
#define LF_Q16_BYTES_256 0
#endif
// The same for the row attention's output O (128 channels, from the packed kernels' lengths on): written e4m3 in the 8-bit mode's order (each 16
// channels as 0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15; GATE_OUT.gatherE8), widened to f16 in goutgGin90K before its gate and product.
// 1: on (wants a writer in flash90); 2: a test, O written f16 and packed by a kernel of its own
#ifndef LF_O16_BYTES
#define LF_O16_BYTES 0
#endif
