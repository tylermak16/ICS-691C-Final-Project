# Frozen primary protocol

This is a human-readable configuration table. Final checkpoint configurations and `analysis/experimental_configurations.csv` are the machine-readable authority. The selected model family is `outputs/study_table`. The original and scale-one flat-token families are retained separately as failed learnability calibrations.

| Setting | Primary value |
| --- | --- |
| Task | Resolve a queried acyclic variable chain to a terminal value; final terminal binding counts as a lookup |
| A training | 32,768 contexts, exactly three lookups |
| B training | 32,769 contexts, 10,923 each at one/two/three lookups |
| Validation | 1,536 contexts per distribution/seed; A depth three, B 512 at each training depth |
| Shared test | 8,192 contexts per seed, 1,024 at each depth one–eight; same for A/B and all feedback conditions |
| Context | 16 shuffled bindings, 64 variable identities, 16 terminal identities, original acyclic distractor reference probability 0.5 |
| Input | 17 rows × two literal IDs; shared 32-dimensional identifier embeddings concatenated into dimension 64 |
| Query/CLS row | Literal query ID in first half, PAD in second half, learned 64-dimensional marker initialized at zero |
| Encoder | Three pre-norm bidirectional layers, four 16-dimensional attention heads, FFN 64→128→64 with GELU |
| Positions/scaling/dropout | Sinusoidal row positions, embedding scale 1, dropout 0.1 |
| Prediction heads | Independent LayerNorm + linear 64→80 after each layer, CLS readout; all instantiated in every condition |
| Output order | `v0`–`v63`, then `val0`–`val15`; final prediction evaluated over all 80 classes |
| Parameters | 119,184 including all three heads |
| Seeds | 11, 22, 33; both data resampling and model initialization vary across seeds |
| Matching | Exact initial tensors, data, order, dropout RNG, optimizer settings, and budget within each distribution/seed; initial tensors also match A/B within a seed |
| Optimizer | AdamW, constant learning rate 0.001, weight decay 0.01, default β=(0.9,0.999), ε=1e−8 |
| Batch/update budget | 32, full batches wrapping epochs; 5,000 initial, then 10,000, final frozen 20,000 updates for all conditions |
| Presentations | 640,000 per primary run; A all depth three, B approximately 213,333 per depth, with exact counts in `matched_controls.json` |
| Numerics | Deterministic float32 math, TF32 disabled, no mixed precision, four CPU threads |
| Validation/checkpoints | Every 250 updates, plus retained 5,000/10,000 checkpoints and final atomic `last.pt` |
| Loss weighting | Equal active primary head weights averaged: final-only 1, repeated/intermediate each 1/3 |
| B post-termination | Absorbing terminal value in remaining slots; final head always predicts terminal |
| Reporting checkpoint | Last common-budget model; no OOD test selection or best-test checkpoint selection |
| Uncertainty | Mean and sample SD across three seeds; individual seeds and paired differences retained |

| Depth/example | Final-only targets at L1/L2/L3 | Repeated-final | Intermediate, absorbing |
| --- | --- | --- | --- |
| One: `a → value` | — / — / value | value / value / value | value / value / value |
| Two: `a → b → value` | — / — / value | value / value / value | b / value / value |
| Three: `a → b → c → value` | — / — / value | value / value / value | b / c / value |

Shared output/head dimensions and arithmetic loss normalization do not equalize target entropy, gradient direction, computational alignment, or information content. One-seed sensitivity runs vary matched early-head masks, matched post-termination masks, and normalized auxiliary weights. They are reported separately. All ordinary and controlled model evaluations occur after the primary architecture/budget freeze. The fixed training order and local machine workload limit causal interpretation of timing differences.
