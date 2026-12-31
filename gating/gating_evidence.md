# AIESAM gate-activation evidence (Q x K^T only)

Gated pair = both 8-bit multiplier inputs < 64 (high_imp = 0, eq. 3).
Counted on the actual operands fed to the multiplier: Q rows and K^T columns quantized to INT8 with per-row / per-column scales (no clipping).
- offset: inputs are x + 128 (the encoding used for the paper's accuracy results)
- sign-magnitude: inputs are abs(x) (shown for comparison)

Script: gating_rate.py. Raw output: gating_rate_results.json.

| Model / dataset | Encoding | Operand pairs evaluated | Gated pairs (high_imp=0) | Gate active |
|---|---|---|---|---|
| BoT: botnet26t (pretrained, timm), ImageNetV2, 2,000-image subset (every 5th image) | offset (x+128) | 104,857,600,000 | 511,636,399 | 0.49% |
| BoT: botnet26t (pretrained, timm), ImageNetV2, 2,000-image subset (every 5th image) | sign-magnitude abs(x) | 104,857,600,000 | 70,635,597,757 | 67.36% |
| ECG: ECG transformer, MIT-BIH, 20,139 test beats | offset (x+128) | 1,879,210,368 | 62,057,069 | 3.30% |
| ECG: ECG transformer, MIT-BIH, 20,139 test beats | sign-magnitude abs(x) | 1,879,210,368 | 857,381,185 | 45.62% |
| HAR: HAR transformer, UCI HAR test set (9 subjects) | offset (x+128) | 109,015,424 | 2,931,876 | 2.69% |
| HAR: HAR transformer, UCI HAR test set (9 subjects) | sign-magnitude abs(x) | 109,015,424 | 49,384,650 | 45.30% |

Note: the paper's 97% figure came from an earlier run using sign-magnitude with a single per-tensor scale; with per-row scales it is 45-67% (above).