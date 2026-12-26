#pragma once
// 16-bit mode, --approx: the queries, already times the score scale and log2 e, STORED as e4m3 (saturating at 448) and read back as f16;
// every product stays 16-bit. The packed-by-head layout of the 8-bit mode's queries, in the first quarter of qkvg. Off until the
// reader takes it and FoldBench has scored it.
#ifndef LF_Q16_BYTES
#define LF_Q16_BYTES 0
#endif
