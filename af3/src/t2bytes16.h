#pragma once
// 16-bit mode, --approx, the wide models' triangle (320, 384 and 448 channels): the output gate's logits STORED as e4m3 (saturating at 448), as the
// 8-bit mode stores them, and read back as f16; every product and sum stays 16-bit. Off until FoldBench has scored it.
#ifndef LF_T2_BYTES16
#define LF_T2_BYTES16 0
#endif
