# Ablation and real-activity power (all runs: XCZU7EV, Vivado 2025.2, OOC, 320 MHz)

Only the 8x8 multiplier differs; array, accumulator and flow are identical. All use 0 DSPs.

## 16x16 array (256 PEs) - post-route, vectorless power
| Multiplier | LUTs | FFs | WNS (ns) | Total power (W) |
|---|---|---|---|---|
| Exact A*B | 24,065 | 6,144 | +2.250 | 1.203 |
| Segmented, no gating | 21,500 | 5,120 | +2.222 | 1.141 |
| AIESAM (professor's, unchanged) | 23,041 | 5,120 | +2.156 | 1.201 |

## 4x4 tile - SDF-annotated gate-level simulation, real BoT Q x K^T operands (4,096 cycles), SAIF, 100% nets matched
Dynamic power (mW):
| Multiplier | Offset encoding (gate active 1.2%) | Sign-magnitude (gate active 56%) |
|---|---|---|
| Exact A*B | 164 | 96 |
| Segmented, no gating | 86 | 40 |
| AIESAM | 98 | 43 |

AIESAM vs exact: -40% (offset), -55% (sign-magnitude) dynamic power.
AIESAM vs no-gating: +14% (offset), +7.5% (sign-magnitude) -> the significance gate adds power in this FPGA mapping; the savings come from segmentation (no AL*BL, 8-bit cross term).

Files: run_<variant>_<grid>/ (util.rpt, timing.rpt, power_vectorless.rpt, power_saif_<enc>_fix.rpt), traces trace_*.hex, scripts flow.tcl, sim_all.sh, saifpower.tcl.
Note: xsim writes escaped net names that Vivado read_saif does not match; sim_*_fix.saif strips the escaping (raw SAIF kept).
