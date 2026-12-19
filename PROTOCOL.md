# Protocol: How much accuracy does each gate buy?

Status: DRAFT written before any result was produced. Cal must read, reword and approve it.
If anything below changes after results exist, it goes in DEVIATIONS.md and is reported in the paper.

## Question (from Build 5, Cal's own wording to be pasted here)
[Cal: paste your final research question exactly as it is in the course.]

## Fixed before any run
1. Model: one DS-CNN keyword-spotting model (same architecture at every precision).
2. Data: Google Speech Commands v2 (v0.02), 12-class setup (10 keywords, silence, unknown), official validation and testing lists.
3. Precisions: 32-bit float baseline, then uniform 8-bit, 4-bit, 2-bit (weights and activations).
4. Training: quantization-aware training (QAT) from the same recipe for every precision, 3 seeds each (0, 1, 2).
5. Test set: used once per trained model, after all training decisions are finished. Validation set picks the checkpoint.
6. Accuracy threshold: a precision "passes" if its mean test accuracy is within 2 percentage points of the 32-bit mean.
7. Hardware threshold: a precision "passes" if its MAC cell count is at least 50% lower than the 8-bit MAC cell count.
8. A precision answers the question "yes" only if it passes both. All widths are reported either way, with the full table.
9. Storage: weight bytes = (number of weights x bits) / 8, plus biases/BN folded and counted at 32-bit. Computed, not synthesized.
10. MAC hardware: one parameterized Verilog MAC (signed W x W multiply, accumulator register).
    - Accumulator width = 2*W + 6 bits (6 guard bits because the largest layer sums 64 products). Same rule at every W.
    - Synthesis: Yosys `synth -flatten` generic gate-level flow, one fixed script (hw/run_yosys.sh).
    - COUNTING RULE: MAC cell count = total number of cells reported by Yosys `stat` for the synthesized MAC module, including the accumulator register flip-flops. The breakdown by cell type is reported next to the total.
    - Secondary check only (not the headline): the same MAC mapped to 4-input LUTs with `synth -lut 4`, to see whether the ranking of widths changes.
11. 32-bit float is the accuracy reference only. It is not synthesized.

## Claims I will not make
- That a lower Yosys cell count means the same percentage drop in chip area, power or delay.
- That results on this one model and dataset hold for other models or tasks.
- Anything about 2-bit that is not measured.

## If things go wrong (from Build 6)
- 2-bit training fails: report 2-bit as not achieved, document what was tried.
- Compute limits: cut seeds from 3 to 2 and report the smaller sample.
- Yosys counts unstable: fix the script, add the mapped run as a check.
- Time short: drop extras first, keep the main sweep.

## Amendments made before any training result existed
Written after the hardware (Yosys) numbers had been produced but before any model was trained.
12. Weights: signed symmetric per-output-channel fake quantization at W bits (2-bit = levels -1, 0, +1). All conv layers and the final linear layer, including the first and last, use the same W (uniform).
13. Activations: unsigned W-bit fake quantization after each ReLU with a learned clip (PACT-style). Network input (MFCC) is quantized to signed W bits with a clip chosen from the training data.
    Known mismatch: the synthesized MAC is signed W x W. An unsigned-activation by signed-weight datapath is not the same circuit. The signed W x W MAC is used as the stand-in and this is stated as a limitation.
14. BatchNorm stays in floating point during training and is not folded or quantized. Its parameters are counted at 32 bits in storage (item 9).
15. Model: DS-CNN-S style, 64 channels (conv 10x4 stride 2, then 4 depthwise-separable blocks), about 23k parameters.
16. Data recipe: official validation_list.txt and testing_list.txt splits; 10 keywords, unknown (other words) and silence each added at 10% of the keyword count; silence is cropped from background noise. This is the TensorFlow recipe, not the separately released official test archive, so numbers are not directly comparable with papers that use that archive.
17. Training: Adam, one-cycle LR (max 3e-3), 30 epochs, batch 256, label smoothing 0.05, feature-level time shift and noise augmentation. Same recipe at every precision. Checkpoint with the best validation accuracy is evaluated once on the test set.
18. Pass/fail rules use means over seeds. Spread (sample standard deviation, n = 3) is reported next to every mean.
