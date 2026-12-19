# Accuracy vs synthesized MAC cell count in quantization-aware keyword spotting

Code, logs and result tables for a small student research study (NSRI AI Research Foundations, Build 7). This is a research record, not a product or a library.

## Question

For one DS-CNN keyword-spotting model on Google Speech Commands v0.02, does uniform 4-bit or 2-bit quantization-aware training (QAT) keep test accuracy within 2 percentage points of the 32-bit model while cutting Yosys MAC cell count by at least 50% against 8-bit?

The protocol fixed two pass criteria before training: accuracy within 2 points of the 32-bit mean, and at least 50% fewer MAC cells than 8-bit. Calculated weight storage was reported as a second measure and had no threshold.

## Results (3 seeds per width, test set used once)

| Bits | Test accuracy % (mean ± sd) | Change vs 32-bit (pp) | MAC cells (Yosys) | Cells vs 8-bit | Weight storage (bytes) | Storage vs 8-bit | Both criteria |
|---|---|---|---|---|---|---|---|
| 32 | 94.18 ± 0.39 | 0.00 | n/a | n/a | 92,720 | n/a | n/a |
| 8 | 93.84 ± 0.29 | -0.33 | 705 | reference | 26,708 | reference | reference |
| 4 | 92.49 ± 0.07 | -1.68 | 243 | -65.5% | 15,700 | -41.2% | yes |
| 2 | 40.35 ± 0.26 | -53.83 | 73 | -89.6% | 10,196 | -61.8% | no |

Only 4-bit met both criteria, by a thin margin: 0.32 points to the accuracy limit, which is smaller than the 32-bit seed spread of 0.39. The full table is in `results/results_table.md`.

## What these numbers do not show

- MAC cell count is a proxy from one Yosys script on one signed MAC design. It is not chip area, power, timing or energy.
- The synthesized MAC is signed, while post-ReLU activations are unsigned. The effect on cell counts was not tested.
- One model, one dataset, one training recipe and uniform bit width in every layer, including the first and last. Three seeds give little information on spread.
- The 2-bit failure does not show that 2 bits cannot work. Mixed precision was not tested.

## Layout

| Path | What it is |
|---|---|
| `kws_qat.py` | Data preparation, QAT model, training and evaluation |
| `nsri_colab.ipynb` | Colab notebook used to run the sweep |
| `aggregate.py` | Builds the results table from per-run files and `hw_cells.json` |
| `hw/mac.v` | Parameterized signed multiply-accumulate unit (accumulator 2W + 6 bits) |
| `hw/run_yosys.sh`, `hw/parse_yosys.py` | Fixed Yosys scripts (generic flow and a LUT4 check) and the log parser |
| `hw/yosys_logs/` | Yosys logs for W = 8, 4, 2 (generic and LUT4) |
| `hw_cells.json` | Parsed cell counts |
| `results/results_table.md`, `results/runs_summary.json` | Result table and per-run summary |
| `PROTOCOL.md` | Protocol written before training, with amendments |
| `DEVIATIONS.md` | Every change, failure and reinterpretation |

## Reproducing

Training was run in Google Colab (T4 GPU, PyTorch). Synthesis used Yosys 0.72 (YoWASP).

```
python kws_qat.py prepare   # downloads Speech Commands v0.02 and builds cached features
python kws_qat.py run       # 32/8/4/2 bits x seeds 0, 1, 2
cd hw && ./run_yosys.sh     # MAC synthesis at W = 8, 4, 2
```

The dataset is not included. The 12 per-run result files are not in this repository, only `results/runs_summary.json`, so `aggregate.py` cannot be re-run from the repository alone.

## Notes on the record

- `PROTOCOL.md` still carries its original DRAFT header and an unfilled placeholder for the research question text. It is left as written, and the mismatch is described in the paper's deviation log.
- The research question in the paper also mentions a 50% storage cut, but the protocol's pass criteria cover only accuracy and MAC cells. 4-bit storage fell 41.2%.

## AI use

Claude (Anthropic) wrote the code, ran the first training sweep through the author's Colab account (see `DEVIATIONS.md`), and drafted parts of the paper text. The author set the thresholds, re-ran the sweep in Colab, checked the numbers and decided what to keep.

## Data and license

Google Speech Commands v0.02 is a public dataset and is not redistributed here. No license has been chosen for this repository.
