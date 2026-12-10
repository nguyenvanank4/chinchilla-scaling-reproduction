# Scaling compute-optimal language models at small scale

> **Draft state:** This shared IMRaD draft integrates Member B's updated 24/24-run IsoFLOP analysis alongside Member C's 24/24-run Approach 3 summary notes (`report/member_c_parametric.md`). Sections marked pending belong to Member A / final editorial merge. All 24 of 24 planned runs are completed and validated.

## Abstract

**Background and objective.** [Pending integration by the report editors.]

**Methods.** We estimate compute-optimal model sizes from IsoFLOP profiles (Approach 2) and parametric loss fitting (Approach 3). To match the paper's Approach 2, at each compute budget we fit final Gaussian-smoothed training loss by a quadratic in log parameter count; the fitted minimum gives `N_opt`, and `D_opt` follows from `C = 6ND`. Final validation loss is analyzed separately as a sensitivity check.

**Results.** All 24 runs pass validation (`0` missing). All five compute budgets (`1e14`–`1e16` FLOPs) yield convex quadratic profiles; the paper-matched training-loss exponents are `a=0.570` and `b=0.430` (`R²_N=0.993`, `R²_D=0.988`), with subset-bootstrap 10–90% intervals of `[0.554, 0.615]` and `[0.385, 0.446]`. Approach 3 parametric fitting yields `a=0.624`, `b=0.376` (`eval`) and `a=0.600`, `b=0.400` (`train`).

**Conclusion.** At small scale on TinyStories (0.46M–51.77M parameters), both Approach 2 and Approach 3 consistently yield `a` between Chinchilla (`0.46–0.49`) and Kaplan (`0.73`), while converging near `D/N ≈ 21.1–23.3` tokens/parameter at `C = 1e16` FLOPs.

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

We fit `log N_opt = log kN + a log C` and `log D_opt = log kD + b log C` by least squares over budgets with successful profiles. We estimate 10th–90th percentile uncertainty by repeatedly drawing 80% of these budget minima without replacement, with 100 repetitions and seed 17. Across all five fitted budgets, each subsample contains four budgets (five distinct subsets). The paper also reports 80%-subset, 100-resample percentiles, using nine FLOP budgets (`6e18`–`3e21` FLOPs).

## 3. Results

### 3.1. Training and run validation

[Pending integration by Member A.]

### 3.2. IsoFLOP profiles

All 24 planned runs are available and pass the result and `6ND` validation checks (`0` invalid, `0` missing). Table 1 summarizes the per-budget fits. All five budgets yield convex quadratic profiles, and every fitted minimum lies inside its sampled model-size range.

**Table 1. Paper-matched smoothed-training-loss IsoFLOP minima**

| Compute C (FLOPs) | Models observed | Fitted status | N_opt | D_opt (tokens) | Fitted loss |
|---:|---:|---|---:|---:|---:|
| `1e14` | 4 | Fit | `6.61e5` | `2.52e7` | 2.623 |
| `3e14` | 5 | Fit | `9.92e5` | `5.04e7` | 2.164 |
| `1e15` | 5 | Fit | `2.09e6` | `7.96e7` | 1.804 |
| `3e15` | 5 | Fit | `4.22e6` | `1.18e8` | 1.613 |
| `1e16` | 5 | Fit | `8.50e6` | `1.96e8` | 1.431 |

The paper-matched profiles and minima are shown in `analysis/outputs/isoflop_total_train_real.png`. Validation-loss sensitivity gives nearly identical exponents (`a=0.571`, `b=0.429`) and minima: `6.56e5`, `1.00e6`, `2.13e6`, `4.30e6`, and `8.45e6` parameters across the five budgets. A separate training-loss sensitivity fit using non-embedding parameter count gives `N_nonembed,opt` of approximately `3.40e5`, `5.46e5`, `1.34e6`, `3.26e6`, and `7.07e6` at `1e14` through `1e16` FLOPs (`a=0.683`, `b=0.444`). The compute-to-token conversion in this sensitivity analysis still uses the actual total parameter count.

### 3.3. Parametric loss-law analysis

[See detailed 24/24-run Approach 3 results in `report/member_c_parametric.md`, including L0 replication, `total` vs. `nonembed` fits, `C < 1e16 -> 1e16` extrapolation, and 3-source comparison.]

### 3.4. Scaling exponents and comparison with published estimates

The paper-matched regression on smoothed training loss over all five successful budgets gives `a=0.570`, `b=0.430` (`R²_N=0.993`, `R²_D=0.988`). The mean fitted token-to-parameter ratio is approximately `35.6` (`23.1` at `C=1e16`). The 10th–90th percentile subset-bootstrap intervals are `[0.554, 0.615]` for `a` and `[0.385, 0.446]` for `b`. The validation-loss sensitivity fit gives `a=0.571`, `b=0.429` (`10–90%`: `[0.557, 0.610]` for `a` and `[0.390, 0.443]` for `b`).

**Table 2. Reference exponents and group estimates (24/24 runs)**

| Method | a | b | Interpretation |
|---|---:|---:|---|
| Group IsoFLOP (smoothed train; 24 runs) | 0.570 | 0.430 | Five fitted budgets (`10–90%`: `0.554–0.615`) |
| Group IsoFLOP (validation sensitivity) | 0.571 | 0.429 | Same five budgets (`10–90%`: `0.557–0.610`) |
| Group Parametric Approach 3 (`eval`, `total`) | 0.624 | 0.376 | 24 runs, Huber $\delta=10^{-3}$ |
| Group Parametric Approach 3 (`train`, `total`) | 0.600 | 0.400 | 24 runs, Huber $\delta=10^{-3}$ |
| Chinchilla Approach 1 | 0.50 | 0.50 | Published reference |
| Chinchilla Approach 2 | 0.49 (0.462–0.534) | 0.51 (0.483–0.529) | Table 2, 10th–90th percentiles |
| Chinchilla Approach 3 | 0.46 | 0.54 | Published reference |
| Kaplan | 0.73 | 0.27 | Published reference |

The group point estimates (`a=0.570` for IsoFLOP, `0.600–0.624` for Approach 3) sit consistently between the Chinchilla (`0.46–0.49`) and Kaplan (`0.73`) values. Hoffmann et al. report Approach 2 exponents `a=0.49`, `b=0.51` in Table 2 over nine budgets from `6e18` to `3e21` FLOPs. Our five budgets span `1e14` to `1e16` FLOPs on small models (`0.46M–51.77M` parameters) trained on TinyStories (`vocab=4096`). With all five budgets fitted, our 10–90% interval `[0.554, 0.615]` lies above the published Chinchilla interval, reflecting both the small-scale embedding share and TinyStories' higher data exponent ($\beta \approx 0.86$–$0.88$). The paper-matched power-law plot is `analysis/outputs/scaling_power_law_real_train.png`; the machine-readable comparison is `analysis/outputs/scaling_exponents_real_train.csv`. References: Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*, arXiv:2203.15556v1, Section 3.2 (PDF p. 6) and Table 2 (PDF p. 8).

### 3.5. Training-schedule ablation

[Pending integration by Member A — see `team_a/reports/a7_kaplan_fixed_horizon.md` and `team_a/reports/a8_table_a6_review.md`.]

## 4. Discussion

### 4.1. Interpreting the scaling estimate (24/24 runs)

Both Approach 2 (`a=0.570`) and Approach 3 (`a=0.600–0.624`) indicate that at `1e14`–`1e16` FLOPs on TinyStories, `N_opt` grows slightly faster with compute than `D_opt` (`a > b`), placing the empirical exponent between Chinchilla and Kaplan. At `C=1e16`, however, both methods recommend `N_opt ≈ 8.5M–8.9M` and `D/N ≈ 21.1–23.3` tokens/parameter, closely matching the Chinchilla rule of thumb (~20 tokens/parameter).

The higher mean `D/N ≈ 35.6` across all five budgets reflects the lower-compute budgets (`1e14`–`3e14`), where tied embeddings (`V*d`) constitute 47–57% of `N_total` and favor smaller `N_total` with more tokens (`D/N ≈ 38–51`). The non-embedding sensitivity analysis (`a=0.683–0.706`, see `report/member_c_parametric.md` Sec. 3.3.5 & 4.3) isolates this effect.

An exploratory lower envelope combines all 24 final-run measurements with 5 A7 checkpoints (`397` total observations across `14` bins). Because A7 checkpoints use a fixed-horizon schedule rather than the matched-horizon schedule used for the IsoFLOP fits, the envelope is supplementary and not a substitute for the profile regression.

### 4.2–4.3. Training and parametric-model interpretation

[See `report/member_c_parametric.md` Section 4.3 for full Approach 3 and `nonembed` discussion.]

## 5. Conclusion

[Pending final editorial merge of Member A, B (`report/member_b_isoflop.md`), and C (`report/member_c_parametric.md`) sections.]

## Reproducibility

Analysis scripts, commands, and tests are documented in [analysis/README.md](../analysis/README.md) and [README.md](../README.md). Current machine-readable coverage is `analysis/outputs/run_coverage.json` (`24/24` valid runs).
