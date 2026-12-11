# Scaling compute-optimal language models at small scale

> **Draft state:** The empirical sections below use the complete 24/24 run grid. Findings are specific to this small-scale TinyStories reproduction and remain subject to the limitations described in Discussion.

## Abstract

**Background and objective.** We examine how model size and training-token count should be allocated under a fixed compute budget, reproducing the Chinchilla scaling-law analyses at small scale with TinyStories.

**Methods.** We trained eight decoder-only GPT sizes across five compute budgets (24 runs). We analyzed smoothed training-loss IsoFLOP profiles, fit a parametric loss surface, and compared fixed-horizon cosine schedules with matched-horizon baselines.

**Results.** All 24 run logs pass schema and compute validation. The five-budget IsoFLOP fit gives `a=0.568` and `b=0.432`; the parametric fit gives `a=0.612` on validation loss. All four A7 fixed-horizon comparisons have lower validation loss at the matched token count.

**Conclusion.** The estimates are more model-heavy than the published Chinchilla exponents, but the result is not a controlled large-scale replication. The small model grid, dataset characteristics, and A7 warm-up confound limit interpretation.

## 1. Introduction

Chinchilla scaling laws address the allocation of model parameters `N` and training tokens `D` under a fixed compute budget, commonly approximated by `C = 6ND`. Hoffmann et al. (2022) report near-balanced scaling of parameters and tokens, in contrast to the more model-heavy allocation proposed by Kaplan et al. (2020). This project reproduces three complementary analyses—IsoFLOP profiles, parametric loss fitting, and schedule-aware loss comparisons—on a compact Transformer trained with TinyStories. The goal is to test the analysis pipeline and characterize this small-scale regime, not to claim that it reproduces the original large-scale experiment.

## 2. Methods

### 2.1. Dataset and tokenizer

We used the TinyStories train and validation splits. A byte-level BPE tokenizer was trained with a vocabulary of 4,096 tokens, including EOS token ID 0. The tokenized training split contains 485,861,106 tokens and the validation split contains 4,884,112 tokens. Each validation evaluation uses the first 1,024 fixed sequences of length 256; it is not a random 1% sample of validation data. The fixed subset makes evaluations comparable across runs but does not measure variance across validation examples.

### 2.2. Model grid and training procedure

The decoder-only GPT uses RMSNorm, rotary positional embeddings, causal attention, a GELU MLP of width `4d`, and tied input/output embeddings. Context length is 256 tokens. The eight model configurations span 0.459M–51.773M parameters. We trained the 24 model-budget pairs in Appendix A across five target compute budgets (`1e14`, `3e14`, `1e15`, `3e15`, and `1e16` FLOPs).

Each optimizer step processes 128 sequences (32,768 tokens). For a model with `N_total` parameters and target compute `C`, the step count is `round(C / (6 * N_total) / 32,768)` and the actual token count is `D = steps * 32,768`. We used AdamW, maximum learning rate `3e-3`, cosine decay to 10% of the maximum, warm-up over 3% of the run (at least one step), gradient clipping at 1.0, and seed 0. The finalized 24-run grid uses `bf16` on GPU (following initial mixed `bf16`/`fp16` runs across hardware), while supplementary CPU `seed=17` checks use `fp32`. The same training split, batch size, and deterministic run seed were used across primary configurations.

### 2.3. IsoFLOP analysis (Approach 2)

For each fixed compute budget `C`, each completed training run supplies model size `N`, token count `D`, final smoothed training loss, and final validation loss. The observed compute is checked against `6ND`; runs with incomplete status, invalid compute metadata, or no usable loss are excluded from fitting. Synthetic runs are used only to validate the analysis code and are not included in the empirical results.

To match Approach 2, at each budget we fit final smoothed training loss as a quadratic in log model size:

`L(log N) = q2 (log N)^2 + q1 log N + q0`.

For a convex fit (`q2 > 0`), the fitted minimum is `N_opt = exp(-q1 / (2 q2))`; the corresponding token count is `D_opt = C / (6 N_opt)`. A profile requires at least three distinct model sizes. A minimum outside the sampled range is flagged as extrapolation. Final evaluation loss is fit separately as a validation sensitivity analysis.

We fit `log N_opt = log kN + a log C` and `log D_opt = log kD + b log C` by least squares over budgets with successful profiles. We estimate 10th–90th percentile uncertainty by drawing 80% of the five budget minima without replacement, with 100 repetitions and seed 17. Each resample contains four budgets, but only five distinct subsets exist; the interval is descriptive and does not estimate variability across independent training runs. The paper also reports 80%-subset percentiles, but its Approach 2 uses nine much larger FLOP budgets, so the intervals are not directly comparable in precision.

### 2.4. Parametric loss-law analysis (Approach 3)

We fit `L_hat(N,D) = E + A/N^alpha + B/D^beta` to the 24 experimental losses in log space, using a Huber objective and bounded L-BFGS-B optimization with multiple initializations. The fitted exponents imply `a = beta/(alpha+beta)` and `b = alpha/(alpha+beta)`. We report evaluation-loss results as primary and smoothed training-loss results as a sensitivity analysis. Extrapolation to `C=1e16` is evaluated by fitting only runs below that budget and comparing the resulting allocation with the full-data fit; held-out run losses are reported separately.

### 2.5. FLOPs accounting

We report two compute quantities rather than treating them as interchangeable. The training-grid budget is the conventional approximation `C_6ND = 6 * N_total * D_tokens`. Separately, `team_a/src/flops.py` counts forward operations by the terms in Appendix F (embedding, attention, dense layers, and logits) and estimates training FLOPs as three times forward FLOPs. Across S1–S8 at a common 150M-token horizon, this detailed estimate is 1.115–1.864 times `6ND`; the ratio declines with model size. Appendix-F accounting includes sequence-length-dependent attention work, while `6ND` is the project-wide budget convention. It is an accounting comparison, not a redefinition of the fitted run budgets.

## 3. Results

### 3.1. Training and run validation

All 24 planned runs are present and completed. The loader reports 24 valid logs, no schema/`6ND` errors, and no missing grid cells. Although initial grid runs were distributed across an NVIDIA RTX 3050 Laptop GPU (`bf16`) and Tesla T4 (`fp16`), all 24 finalized `results/C*.json` logs were unified onto the RTX 3050 Laptop GPU (`bf16`) with consistent Appendix-F FLOPs accounting; four supplementary `seed=17` CPU (`fp32`) checks are reported separately.

The A4 throughput benchmark measured 30 training steps at micro-batch 8 and `bf16` on an RTX 3050 Laptop GPU. Throughput ranged from 15,544 tokens/s (S8) to 99,465 tokens/s (S2). Extrapolated time for 150M tokens ranged from 25.13 minutes (S2) to 160.83 minutes (S8); these are benchmark-based estimates, not measured durations for every complete run.

| Model | Tokens/s | Estimated minutes for 150M tokens |
|---|---:|---:|
| S1 | 94,859 | 26.35 |
| S2 | 99,465 | 25.13 |
| S3 | 69,353 | 36.05 |
| S4 | 69,188 | 36.13 |
| S5 | 48,605 | 51.44 |
| S6 | 38,233 | 65.39 |
| S7 | 27,004 | 92.58 |
| S8 | 15,544 | 160.83 |

The Appendix-F FLOPs comparison at 150M tokens gives ratios to `6ND` of 1.864 for S1 and 1.115 for S8, with intermediate models decreasing monotonically between these values.

### 3.2. IsoFLOP profiles

All 24 runs pass validation. Table 1 summarizes the five per-budget fits; every fitted minimum lies inside its sampled model-size range.

**Table 1. Paper-matched smoothed-training-loss IsoFLOP minima**

| Compute C (FLOPs) | Models observed | Fitted status | N_opt | D_opt (tokens) | Fitted loss |
|---:|---:|---|---:|---:|---:|
| `1e14` | 4 | Fit | `6.61e5` | `2.52e7` | 2.623 |
| `3e14` | 5 | Fit | `1.01e6` | `4.96e7` | 2.165 |
| `1e15` | 5 | Fit | `2.09e6` | `7.98e7` | 1.808 |
| `3e15` | 5 | Fit | `4.23e6` | `1.18e8` | 1.610 |
| `1e16` | 5 | Fit | `8.47e6` | `1.97e8` | 1.406 |

The paper-matched profiles and minima are shown in `analysis/outputs/isoflop_total_train_real.png`. Across all five budgets, the smoothed-training-loss regression gives `a=0.5682`, `b=0.4318`, `R²_N=0.994`, and `R²_D=0.990`; the 10th–90th subset-bootstrap intervals are `[0.5527, 0.6102]` and `[0.3898, 0.4473]`. Validation-loss sensitivity gives `a=0.5687`, `b=0.4313`, with intervals `[0.5565, 0.6056]` and `[0.3944, 0.4435]`. Training-loss minima using non-embedding parameter count range from `3.40e5` to `7.05e6`; their token counts still use total model parameters in `C=6ND`. Four seed-17 runs are supplementary and excluded from these primary 24-run fits.

### 3.3. Parametric loss-law analysis

On the 24 planned experimental runs, the evaluation-loss fit gives `E=1.3096`, `A=1,390.20`, `B=2,467,391.81`, `alpha=0.5631`, and `beta=0.8873`, with `R²=0.9064`, `RMSE=0.2238`, and `MAE=0.1022`. The closed-form scaling exponents are `a=0.6118`, `b=0.3882`. The smoothed-training-loss sensitivity fit gives `a=0.6001`, `b=0.3999`.

For the extrapolation check, the model fit on 19 runs with `C < 1e16` predicts `N_opt=8.45M` and `D_opt=197.15M` at `C=1e16`; the full 24-run fit gives `8.62M` and `193.30M`. Relative differences are `-1.95%` and `+1.99%`, respectively. On the five held-out runs, predicted-loss error is `RMSE=0.3021`, `MAE=0.1581`, and `MAPE=6.60%`. The extreme undertrained `C1e16_S8` point contributes substantially to the holdout error. The fitted contour is `figures/fig_approach3_contour.png`; machine-readable results are in `results/approach3_fit_params.json` and `results/comparison_3_sources.json`.

### 3.4. Scaling exponents and comparison with published estimates

The paper-matched regression on smoothed training loss over all five budgets gives `a=0.568`, `b=0.432` (`R²_N=0.994`, `R²_D=0.990`); the mean fitted token-to-parameter ratio is 35.3. The 10th–90th percentile subset-bootstrap intervals are `[0.553, 0.610]` for `a` and `[0.390, 0.447]` for `b`. The validation-loss sensitivity fit gives `a=0.569`, `b=0.431`.

**Table 2. Reference exponents and group estimates (24/24 runs)**

| Method | a | b | Interpretation |
|---|---:|---:|---|
| Group IsoFLOP (smoothed train) | 0.568 | 0.432 | Five fitted budgets |
| Group IsoFLOP (validation sensitivity) | 0.569 | 0.431 | Five fitted budgets |
| Group parametric fit (eval) | 0.612 | 0.388 | 24 planned runs |
| Group parametric fit (smoothed train) | 0.600 | 0.400 | 24 planned runs |
| Chinchilla Approach 1 | 0.50 | 0.50 | Published reference |
| Chinchilla Approach 2 | 0.49 (0.462–0.534) | 0.51 (0.483–0.529) | Table 2, 10th–90th percentiles |
| Chinchilla Approach 3 | 0.46 | 0.54 | Published reference |
| Kaplan | 0.73 | 0.27 | Published reference |

Hoffmann et al. report Approach 2 exponents `a=0.49`, `b=0.51` in Table 2 (10th–90th percentiles `[0.462, 0.534]` and `[0.483, 0.529]`) from nine budgets between `6e18` and `3e21` FLOPs. The group IsoFLOP estimate is more model-heavy and its subset-bootstrap intervals do not overlap those published intervals. However, the group uses five much smaller budgets and a small TinyStories model grid; the subset samples are budget minima, not independent training replications. The difference should therefore be treated as a result of this setup, not evidence that the paper's conclusion is incorrect. The paper-matched power-law plot is `analysis/outputs/scaling_power_law_real_train.png`; the machine-readable comparison is `analysis/outputs/scaling_exponents_real_train.csv`.

To probe possible frontier curvature, separate fits below `1e15` FLOPs (two minima) and at/above `1e15` (three minima) give training-loss exponents `(a,b)=(0.3854,0.6146)` and `(0.6076,0.3924)`; validation-loss fits give `(0.4022,0.5978)` and `(0.5977,0.4023)`. This shift is consistent with curvature, but the low-budget slope is determined by only two points and is not a formal curvature test. Results are saved in `analysis/outputs/budget_half_sensitivity_{train,eval}_real.json`.

### 3.5. Training-schedule ablation

The A7 ablation compares S2–S5 trained with a fixed 150M-token cosine horizon against matched-horizon runs, measuring validation loss at the same token count. S2–S4 use existing `C1e14` baselines; S5 uses a newly trained 20M-token matched baseline.

| Model | Matched tokens | Matched-schedule loss | Fixed-150M loss | Fixed − matched |
|---|---:|---:|---:|---:|
| S2 | 19,955,712 | 2.7717 | 2.5977 | -0.1740 |
| S3 | 9,797,632 | 3.1567 | 2.8675 | -0.2892 |
| S4 | 4,849,664 | 4.4829 | 3.3045 | -1.1784 |
| S5 | 19,988,480 | 2.6186 | 2.1937 | -0.4249 |

All four differences are negative, so these runs do not support the prediction that a fixed long schedule overestimates loss at small token budgets. The figure is `team_a/figures/a7_kaplan_fixed_150m.png`; comparison values are in `team_a/results/ablation/comparison.csv`.

## 4. Discussion

### 4.1. Interpreting the scaling estimate (24/24 runs)

The full-grid IsoFLOP estimate suggests that optimal model size increases faster with compute than optimal token count (`a > b`), unlike the approximately balanced Chinchilla estimate. The full five-budget fit is more complete than the earlier partial analysis, but the bootstrap resamples budgets rather than repeated training runs and has only five distinct subsets. The low/high budget split also shifts the fitted `a` from about 0.39 to 0.61, which motivates further curvature analysis but is not conclusive with only two low-budget minima.

The fitted token-to-parameter ratio of about 35.3 also differs from the often-quoted ratio near 20. Plausible contributors include the small and discrete model grid, TinyStories and its tokenizer, the fixed training hyperparameters, and the different scaling regime at these parameter and compute scales. The current data do not isolate these explanations.

The training data also have measurable prefix overlap: 7,629 of 21,989 checked validation stories (34.69%) share their first 32 token IDs with a training story. This statistic identifies prefix overlap, not full-story duplication or proof that a particular validation example was memorized. An exploratory lower envelope includes A7 intermediate checkpoints; because A7 uses a fixed horizon rather than the matched schedules used for IsoFLOP, it is supplementary and not a substitute for the profile regression.

### 4.2. Schedule, data, and paper cross-checks

A7 changes both cosine horizon and warm-up duration: fixed-horizon runs use 137 warm-up steps while matched baselines use 4–18. S4's matched baseline lasts only 148 steps, making the comparison especially sensitive to warm-up. The four lower fixed-horizon losses therefore compare complete schedule settings and do not isolate horizon length.

The A8 literature review finds three additional text/table differences in Hoffmann et al. (2022): the abstract states 67.5% MMLU accuracy while Table 6 gives 67.6%; Section 3.4 states `4.41e24` FLOPs for the 175B model while Table 3 gives `3.85e24`; and Jurassic-1 is listed as 178B in Table 1 but 170B in Table A5. The paper does not reconcile these values. The separate Table A6 review recomputes 67.64% for Chinchilla and a +7.03-point mean gap from its 57 displayed task rows; this should not be conflated with the abstract/Table 6 summaries. Details are in `team_a/reports/a8_table_a6_review.md`.

### 4.3. Parametric-model interpretation

The parametric fit's `a=0.6118` (evaluation loss) and `a=0.6001` (smoothed training loss) are more model-heavy than the paper's Approach 3 value `a=0.46`. At `C=1e16`, however, the fitted allocation has `D/N` between about 22 and 25 tokens per parameter, near the common Chinchilla heuristic. The extrapolation allocation differs from the full-data fit by about 2%, but the loss fit is affected by strongly undertrained edge points, especially `C1e16_S8`; the held-out loss error remains larger than the allocation error. These are small-scale predictive results, not evidence of general large-model extrapolation accuracy.

## 5. Conclusion

The complete 24-run grid supports reproducible IsoFLOP and parametric fits and allows a full-budget sensitivity analysis. The group estimates favor a model-heavy allocation relative to published Chinchilla exponents, while the schedule ablation produces lower losses under a fixed long horizon at matched token counts. These results remain specific to the TinyStories setup; the A7 warm-up confound, validation-prefix overlap, small discrete model grid, and difference from the paper's compute scale limit broader conclusions.

## Reproducibility

Analysis scripts, commands, and tests are documented in [analysis/README.md](../analysis/README.md). Machine-readable coverage is `analysis/outputs/run_coverage.json`. Reproduce the full results with:

```powershell
py -3 analysis/load_results.py --input results
py -3 analysis/isoflop_fit.py --input results --loss train --tag real
py -3 analysis/bootstrap.py --profiles analysis/outputs/isoflop_total_train_real.json --tag real_train
py -3 analysis/fit_budget_halves.py --loss train
py -3 analysis/predict.py
```

### Appendix A. Training hyperparameters and run manifest

| Setting | Value |
|---|---|
| Optimizer | AdamW; betas `(0.9, 0.95)`; epsilon `1e-8` |
| Learning rate | `3e-3` maximum; cosine decay to 10% |
| Warm-up | 3% of run steps, rounded; at least one step |
| Weight decay / clipping | 0.1 for matrix weights (0 for vectors); gradient norm clip 1.0 |
| Seed | 0 |
| Global batch | 128 sequences × 256 tokens = 32,768 tokens/step |
| Precision | `bf16` across the finalized 24-run logs (`fp32` for supplementary CPU `seed=17` checks), as recorded per run |
| Evaluation | First 1,024 validation sequences, fixed across runs |

The architecture uses vocabulary 4,096 and context 256. In the manifest below, `D` is the actual token count after rounding the target compute to whole optimizer steps.

| Run | N_total | Steps | D (tokens) |
|---|---:|---:|---:|
| `C1e14_S1` | 458,752 | 1,109 | 36,339,712 |
| `C1e14_S2` | 835,584 | 609 | 19,955,712 |
| `C1e14_S3` | 1,703,936 | 299 | 9,797,632 |
| `C1e14_S4` | 3,440,640 | 148 | 4,849,664 |
| `C3e14_S1` | 458,752 | 3,326 | 108,986,368 |
| `C3e14_S2` | 835,584 | 1,826 | 59,834,368 |
| `C3e14_S3` | 1,703,936 | 896 | 29,360,128 |
| `C3e14_S4` | 3,440,640 | 443 | 14,516,224 |
| `C3e14_S5` | 7,340,032 | 208 | 6,815,744 |
| `C1e15_S2` | 835,584 | 6,087 | 199,458,816 |
| `C1e15_S3` | 1,703,936 | 2,985 | 97,812,480 |
| `C1e15_S4` | 3,440,640 | 1,478 | 48,431,104 |
| `C1e15_S5` | 7,340,032 | 693 | 22,708,224 |
| `C1e15_S6` | 15,728,640 | 323 | 10,584,064 |
| `C3e15_S3` | 1,703,936 | 8,955 | 293,437,440 |
| `C3e15_S4` | 3,440,640 | 4,435 | 145,326,080 |
| `C3e15_S5` | 7,340,032 | 2,079 | 68,124,672 |
| `C3e15_S6` | 15,728,640 | 970 | 31,784,960 |
| `C3e15_S7` | 27,262,976 | 560 | 18,350,080 |
| `C1e16_S4` | 3,440,640 | 14,783 | 484,409,344 |
| `C1e16_S5` | 7,340,032 | 6,929 | 227,049,472 |
| `C1e16_S6` | 15,728,640 | 3,234 | 105,971,712 |
| `C1e16_S7` | 27,262,976 | 1,866 | 61,145,088 |
| `C1e16_S8` | 51,773,440 | 982 | 32,178,176 |
