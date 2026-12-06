# Scaling compute-optimal language models at small scale

> **Draft state:** This shared IMRaD draft integrates Member B's current analysis. Sections marked pending belong to other workstreams. The empirical conclusions are provisional: 13 of 24 planned runs are available.

## Abstract

**Background and objective.** [Pending integration by the report editors.]

**Methods.** We estimate compute-optimal model sizes from IsoFLOP profiles. To match the paper's Approach 2, at each compute budget we fit final Gaussian-smoothed training loss by a quadratic in log parameter count; the fitted minimum gives `N_opt`, and `D_opt` follows from `C = 6ND`. Final validation loss is analyzed separately as a sensitivity check.

**Results.** Thirteen runs pass validation. Three budgets have enough model sizes for a quadratic profile; the paper-matched training-loss exponents are `a=0.576` and `b=0.424`, with coarse subset-bootstrap 10–90% intervals of `[0.303, 0.636]` and `[0.364, 0.697]`.

**Conclusion.** The point estimate is more model-heavy than the Chinchilla Approach 2 estimate, but its broad interval includes the paper's values. Incomplete budget coverage and only three fitted budgets prevent a firm conclusion. Update this abstract after the remaining runs and analyses are incorporated.

## 1. Introduction

[Pending integration by Member C and the report editors.]

## 2. Methods

### 2.1–2.2. Data, model, and training grid

[Pending integration by Member A.]

### 2.3. IsoFLOP analysis (Approach 2)

For each fixed compute budget `C`, each completed training run supplies model size `N`, token count `D`, final smoothed training loss, and final validation loss. The observed compute is checked against `6ND`; runs with incomplete status, invalid compute metadata, or no usable loss are excluded from fitting. Synthetic runs are used only to validate the analysis code and are not included in the empirical results.

To match Approach 2, at each budget we fit final smoothed training loss as a quadratic in log model size:

`L(log N) = q2 (log N)^2 + q1 log N + q0`.

For a convex fit (`q2 > 0`), the fitted minimum is `N_opt = exp(-q1 / (2 q2))`; the corresponding token count is `D_opt = C / (6 N_opt)`. A profile requires at least three distinct model sizes. A minimum outside the sampled range is flagged as extrapolation. Final evaluation loss is fit separately as a validation sensitivity analysis.

We fit `log N_opt = log kN + a log C` and `log D_opt = log kD + b log C` by least squares over budgets with successful profiles. We estimate 10th–90th percentile uncertainty by repeatedly drawing 80% of these budget minima without replacement, with 100 repetitions and seed 17. Since only three budgets currently qualify, each subsample contains two budgets and there are only three distinct subsets; the resulting interval is descriptive and coarse, not a robust estimate of run-to-run uncertainty. The paper also reports 80%-subset, 100-resample percentiles, but its Approach 2 uses nine FLOP budgets, so our small-sample intervals are not comparable in precision.

## 3. Results

### 3.1. Training and run validation

[Pending integration by Member A.]

### 3.2. IsoFLOP profiles

Thirteen of the 24 planned runs are currently available; all 13 pass the result and `6ND` validation checks. Table 1 summarizes the per-budget fits. The minima for the three successful profiles lie inside their sampled model-size ranges.

**Table 1. Paper-matched smoothed-training-loss IsoFLOP minima**

| Compute C (FLOPs) | Models observed | Fitted status | N_opt | D_opt (tokens) | Fitted loss |
|---:|---:|---|---:|---:|---:|
| `1e14` | 4 | Fit | `6.61e5` | `2.52e7` | 2.623 |
| `3e14` | 3 | Fit | `9.21e5` | `5.43e7` | 2.240 |
| `1e15` | 0 | No runs | — | — | — |
| `3e15` | 2 | Insufficient points | — | — | — |
| `1e16` | 4 | Fit | `8.57e6` | `1.94e8` | 1.541 |

The paper-matched profiles and minima are shown in `analysis/outputs/isoflop_total_train_real.png`. Validation-loss sensitivity gives similar exponents (`a=0.572`, `b=0.428`) and minima: `6.56e5`, `9.33e5`, and `8.42e6` parameters for the three supported budgets. A separate training-loss sensitivity fit using non-embedding parameter count gives `N_nonembed,opt` of approximately `3.40e5`, `5.09e5`, and `7.19e6` at `1e14`, `3e14`, and `1e16` FLOPs. The compute-to-token conversion in this sensitivity analysis still uses the actual total parameter count.

### 3.3. Parametric loss-law analysis

[Pending integration by Member C.]

### 3.4. Scaling exponents and comparison with published estimates

The paper-matched regression on smoothed training loss over the three successful budgets gives `a=0.576`, `b=0.424` (`R²_N=0.988`, `R²_D=0.978`). The mean fitted token-to-parameter ratio is approximately 39.9. The 10th–90th percentile subset-bootstrap intervals are `[0.303, 0.636]` for `a` and `[0.364, 0.697]` for `b`. The validation-loss sensitivity fit gives `a=0.572`, `b=0.428`.

**Table 2. Reference exponents and current group estimate**

| Method | a | b | Interpretation |
|---|---:|---:|---|
| Group IsoFLOP (smoothed train; current) | 0.576 | 0.424 | Three fitted budgets; provisional |
| Group IsoFLOP (validation sensitivity) | 0.572 | 0.428 | Same three budgets |
| Chinchilla Approach 1 | 0.50 | 0.50 | Published reference |
| Chinchilla Approach 2 | 0.49 (0.462–0.534) | 0.51 (0.483–0.529) | Table 2, 10th–90th percentiles |
| Chinchilla Approach 3 | 0.46 | 0.54 | Published reference |
| Kaplan | 0.73 | 0.27 | Published reference |

The group point estimate is between the Chinchilla and Kaplan values, while its broad interval includes Chinchilla-like exponents. Hoffmann et al. report Approach 2 exponents `a=0.49`, `b=0.51` in Table 2, with intervals shown above; their Section 3.2 uses nine budgets from `6e18` to `3e21` FLOPs and final smoothed training loss. Our current valid budgets are `1e14`, `3e14`, and `1e16` FLOPs, with no `1e15` run and only two models at `3e15`. Our model sizes are also far smaller, and we use TinyStories rather than the paper's large-scale data. Thus, although our point estimate is more model-heavy (`a` higher by about 0.086), both paper exponents lie inside our very broad interval; this is not evidence of a statistically clear disagreement. The paper-matched power-law plot is `analysis/outputs/scaling_power_law_real_train.png`; the machine-readable comparison is `analysis/outputs/scaling_exponents_real_train.csv`. References: Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*, arXiv:2203.15556v1, Section 3.2 (PDF p. 6) and Table 2 (PDF p. 8).

### 3.5. Training-schedule ablation

[Pending integration by Member A.]

## 4. Discussion

### 4.1. Interpreting the current scaling estimate

The current point estimate from smoothed training loss suggests that optimal model size increases faster with compute than optimal token count (`a > b`), unlike the approximately balanced Chinchilla estimate. This is not yet evidence that the small-scale experiment contradicts the paper: the 10th–90th percentile intervals are wide, only three of five budgets support a profile, and the 80% subset procedure has only three distinct two-budget subsets. In particular, there are no `1e15` runs and only two model sizes at `3e15`.

The fitted token-to-parameter ratio of about 39.9 also differs from the often-quoted ratio near 20. Plausible contributors include the small and discrete model grid, TinyStories and its tokenizer, the fixed training hyperparameters, evaluation-loss noise, and the different scaling regime at these parameter and compute scales. The current data do not isolate these explanations. The Kaplan comparison is also descriptive: differences in schedule and measurement protocol can shift apparent optima, so it should not be read as a controlled head-to-head test.

An exploratory lower envelope combines final-run measurements with A7 intermediate checkpoints. Because those checkpoints use a fixed-horizon schedule rather than the matched-horizon schedule used for the IsoFLOP fits, the envelope is supplementary and not a substitute for the profile regression.

### 4.2–4.3. Training and parametric-model interpretation

[Pending integration by Members A and C.]

## 5. Conclusion

[Pending completion after the remaining planned runs and integration of the other workstreams.]

## Reproducibility

Analysis scripts, commands, and tests are documented in [analysis/README.md](../analysis/README.md). Current machine-readable coverage is `analysis/outputs/run_coverage.json`. Re-run the loader, profile fits, and bootstrap after adding the remaining 11 planned run logs.
