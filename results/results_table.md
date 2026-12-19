| bits | seeds | test acc % (mean ± sd) | Δ vs 32-bit (pp) | acc pass (≥ -2pp) | MAC cells (gate) | cells vs 8-bit | hw pass (≥50% less) | LUT4 cells (check) | weight+other bytes | bytes vs 8-bit | both pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 3 | 94.18 ± 0.39 | +0.00 | yes | n/a (float ref) | n/a | n/a | n/a (float ref) | 92720 | n/a | n/a |
| 8 | 3 | 93.84 ± 0.29 | -0.33 | yes | 705 | reference | n/a (reference) | 347 | 26708 | 0.0% | n/a (reference) |
| 4 | 3 | 92.49 ± 0.07 | -1.68 | yes | 243 | -65.5% | yes | 118 | 15700 | -41.2% | YES |
| 2 | 3 | 40.35 ± 0.26 | -53.83 | no | 73 | -89.6% | yes | 44 | 10196 | -61.8% | no |

Source: produced by aggregate.py on Colab; every number independently recomputed from the per-run values in runs_summary.json (matches).
Per-run test accuracy %: 32-bit 93.84, 94.09, 94.60; 8-bit 93.56, 94.13, 93.84; 4-bit 92.47, 92.43, 92.57; 2-bit 40.06, 40.55, 40.45.
Test set: 4,888 clips. One training run takes about 45 s (32-bit) and 125 s (quantized) on a Colab T4.
