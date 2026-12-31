# AIESAM: DSP-free systolic array with importance-gated approximate arithmetic

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25825242.svg)](https://doi.org/10.5281/zenodo.25825242)

Supporting material for the letter *"AIESAM: A DSP-Free Systolic Array with Importance-Gated Approximate Arithmetic for Self-Attention Acceleration"* (paper/AIESAM_IEEE_letter_v4.pdf).

Target: Xilinx Zynq UltraScale+ XCZU7EV, Vivado 2025.2, 320 MHz, out-of-context.

## Contents
| Folder | What |
|---|---|
| `rtl/` | AIESAM multiplier (`mult_aiesam.v`), exact (`mult_exact.v`) and ungated segmented (`mult_nogate.v`) variants, scalable output-stationary array, 4x4 tile testbench |
| `ablation/scripts/` | Synthesis/implementation flow, post-route netlist + SDF simulation, SAIF power, operand-trace dumper |
| `ablation/traces/` | Real BoT Q·Kᵀ operand streams (4,096 cycles), offset (x+128) and sign-magnitude (\|x\|) |
| `ablation/reports/` | Vivado utilization / timing / power reports and logs |
| `accuracy/` | Bit-exact INT8 emulation of AIESAM and accuracy scripts/results (BoT, ECG, HAR) |
| `gating/` | Significance-gate activation rate measurement |

## Key results
16x16 array, 320 MHz, 0 DSP (vectorless power):

| Multiplier | LUTs | FFs | WNS (ns) | Power (W) |
|---|---|---|---|---|
| Exact 8x8 | 24,065 | 6,144 | +2.250 | 1.203 |
| Segmented, no gate | 21,500 | 5,120 | +2.222 | 1.141 |
| AIESAM | 23,041 | 5,120 | +2.156 | 1.201 |

4x4 tile, post-route SDF simulation, SAIF-annotated dynamic power (mW):

| Multiplier | Offset | Sign-magnitude |
|---|---|---|
| Exact 8x8 | 164 | 96 |
| Segmented, no gate | 86 | 40 |
| AIESAM | 98 | 43 |

Accuracy loss with AIESAM computing Q·Kᵀ (offset encoding): BoT/ImageNetV2 −0.42, ECG/MIT-BIH −0.25, HAR/UCI HAR −0.11 points.

## Datasets (not included; download from the original sources)
- ImageNetV2 (matched-frequency): https://github.com/modestyachts/ImageNetV2
- MIT-BIH Arrhythmia Database: https://physionet.org/content/mitdb/
- UCI HAR: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- Pretrained BoTNet (botnet26t_256) from `timm`.

## Reproduce
1. `ablation/scripts/run_all.sh` — implement exact / nogate / aiesam at 16x16 and 4x4.
2. `ablation/scripts/sim_all.sh` — post-route timing simulation with the traces, SAIF capture.
3. `ablation/scripts/pw_all.sh` — SAIF-annotated power.

Paths inside scripts may need editing for your Vivado install.

## Citation
Software DOI: https://doi.org/10.5281/zenodo.25825242. Please also cite the letter (details to be added on publication).
