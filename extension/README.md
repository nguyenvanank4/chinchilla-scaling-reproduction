# Chinchilla classroom dashboard

The dashboard demonstrates autoregressive text completion and compares the
checkpoints that are actually present in this repository. It does not train a
model and does not substitute a checkpoint from another compute budget.

## Repository discovery

- There is no `extension/REPO_MAP.md`, `extension/generate.py`, or prior
  `extension/predictions.md`; the dashboard reuses
  `team_a/src/model.py::GPT`, `team_a/src/config.py`, and the BPE tokenizer at
  `data/tinystories/tokenizer.json`.
- Run metrics come from completed JSON/checkpoint pairs with matching names in
  `results/` and `models/`.
- The empirical IsoFLOP `N_opt` is read from
  `analysis/outputs/isoflop_total_eval_real.json`.
- Parametric coefficients `E, A, B, alpha, beta` are read from
  `results/approach3_fit_params.json`.
- The validation token file was not prefiltered. Cache creation checks exact
  token-sequence duplicates and shared first-32-token prefixes against train,
  then makes a deterministic 200-story reservoir sample.

## Install and run

From the repository root:

```powershell
python -m pip install -r extension/requirements-ext.txt
python extension/dashboard_logic.py --build-cache
python -m streamlit run extension/dashboard.py
```

The dashboard uses Streamlit fragments for the step-by-step play control and
requires Streamlit 1.50 or newer.

## Tabs

- **Tổng quan** explains the compute-allocation question and plots the measured
  IsoFLOP optima.
- **Đối chiếu bài báo** compares the paper's published exponents and Table 3
  allocation with the team's measured IsoFLOP and parametric fits.
- **Các mô hình đã train** filters completed result logs and exposes each
  run's budget, model size, token count, steps, seed, loss, optimizer, and
  checkpoint availability.
- **Thí nghiệm phụ** shows the completed A7 fixed-horizon comparisons and
  low/high budget sensitivity. Learning-rate/warm-up/weight-decay rows are
  identified as plans unless completed result logs exist.
- **Dữ liệu & giới hạn** describes TinyStories, token counts, compute
  accounting, and the limits of the reproduction.

All tabs read saved JSON/CSV/checkpoint metadata. Opening them never launches
training.

The cache command creates `extension/cache/eval_200.json`. The dashboard
computes D2 loss vectors on first request and stores them in
`extension/cache/d2_metrics.json`. Rebuild the 200-example set after changing
the token files or tokenizer by rerunning the cache command; cache source
signatures include file sizes and modification times.

Run tests from the repository root:

```powershell
python -m pytest tests/test_dashboard_logic.py -q
```

## What the roles mean

The app loads only checkpoints from the exact selected `C_target`. It first
uses the measured IsoFLOP profile to find `N_opt`, then selects distinct
architectures inside factor-of-two bands around `N_opt`, `4*N_opt`, and
`N_opt/4`. A role outside its band or without a checkpoint is shown as missing.
This explicit tolerance avoids calling a merely smaller model “one quarter
size” when the available grid does not support that description.

The default budget prefers the largest eligible budget with all three roles;
when none has all three, it uses the largest budget with at least two roles.
Roles still require a real checkpoint and a matching completed result at that
exact budget. At present, `1e16` is the largest eligible budget and has the
near-optimal and undersized roles; the oversized role has run logs in its
target range but no corresponding checkpoint file.

The seed selector only offers seeds with at least two available roles at that
budget. Card validation losses are reported across all available checkpoint
seeds for that architecture; text generation uses the selected seed. D2
compares the selected seed on the same fixed stories and reports a Wilson
interval over stories, not over independent training seeds.

The role called “near Chinchilla optimum” means nearest available checkpoint
to the observed IsoFLOP `N_opt`; it is not guaranteed to be exactly optimal or
identical to the paper's recommendation. The generated-story comparison is an
illustration. Use validation and held-out continuation losses for quantitative
claims.

See [`predictions.md`](./predictions.md) for the measured repository snapshot
and the prompts selected by the largest/smallest per-story loss gaps.

Runs with fewer than **500 optimizer steps** are labeled as having learned
very few steps. This is a presentation threshold, not a statistical test or a
claim that every run below it is unusable.
