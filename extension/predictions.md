# Dashboard measured snapshot

This snapshot reflects the current repository result JSON and fit files. The
dashboard reads those files at runtime; these notes are a reference, not values
to hardcode into the UI. No model was retrained.

## Main tab: C = 1e15

`pick_roles(1e15, seed=0)` selects the following available checkpoints:

| Role | Run | N parameters | D tokens | Validation loss |
|---|---|---:|---:|---:|
| Undersized | `C1e15_S2` | 835,584 | 199,458,816 | 2.0786 |
| Near optimum | `C1e15_S3` | 1,703,936 | 97,812,480 | 1.9687 |
| Oversized | `C1e15_S5` | 7,340,032 | 22,708,224 | 2.2141 |

These are role selections based on the fitted `N_opt`, not a claim that S3 has
the lowest loss among every completed run. `C1e15_S4` seed 0 has loss 1.9616,
and seed 17 has loss 1.9577; the latter is the lowest observed run at this
budget. S4 remains visible in the all-run plot and conclusion.

## D2 held-out comparison

D2 scores the continuation after a 16-token prompt on the same 200
deduplicated TinyStories holdout examples. A win is a strictly lower
per-example continuation loss; ties are not wins.

| Comparison | Wins | Wilson 95% | Mean loss, paper vs comparison | Paired mean delta (comparison − paper) |
|---|---:|---:|---:|---:|
| S3 vs S2 | 166/200 (83%) | [0.771841, 0.875721] | 1.9649949822 vs 2.0730681291 | 0.1080731469 |
| S3 vs S5 | 191/200 (95.5%) | [0.916703, 0.976147] | 1.9649949822 vs 2.2038059431 | 0.2388109609 |

The paired-difference panels use the same examples and report bootstrap
intervals and sign tests as complementary evidence, not replacements for the
Wilson intervals. These results concern this fixed dataset and these
checkpoints; they are not evidence about large language models in general.

## Additional measured evidence

The valid total-model IsoFLOP profiles include five compute budgets:

| Compute C | N_opt | D_opt |
|---:|---:|---:|
| 1e14 | 656,038 | 25,405,044 |
| 3e14 | 1,020,584 | 48,991,558 |
| 1e15 | 2,126,549 | 78,374,253 |
| 3e15 | 4,297,724 | 116,340,662 |
| 1e16 | 8,432,290 | 197,652,901 |

The 1e15 ledger contains six completed runs. Their `C_flops_6ND` values are
within 0.116% of the target. **SAI LỆCH:** the recorded Appendix F values range
from 1,199,775,626,035,200 to 1,711,375,789,326,336 FLOPs, about 19.978% to
71.138% above the target. Read the compute ledger by definition; do not treat
these two compute measures as interchangeable.

At 1e15, the measured total-model `N_opt` estimates span 1,905,985
(IsoFLOP/train, non-embedding converted to total) to 3,559,584 (paper Eq. 10).
The dashboard identifies this spread as sensitive to measurement method.
Approach 3 non-embedding sources provide exponents but no `N_opt`, so they are
shown as coefficients and not plotted as optima. Train-loss curves are
available for S2, S3, and S5.

All six Step 6 panels are implemented. The only omitted plotted values are
Approach 3 non-embedding `N_opt` values absent from their source files; their
available exponents remain in the table. The quiz anonymizes three choices
deterministically from the prompt, saves successful generation results, and
offers a timestamped fallback.

## Running and data-only use

From the repository root in PowerShell:

```powershell
python -m pip install -r extension/requirements-ext.txt
$env:CUDA_VISIBLE_DEVICES = ""
python -m streamlit run extension/dashboard.py --server.headless true
```

The current three-model generation limit is 120 new tokens; the measured
generation took 2.12 seconds after the models were loaded. The dashboard uses
existing checkpoints and does not train. If checkpoints are unavailable, keep
the result-backed tables and plots in data-only mode; generation requires the
local checkpoints and must not borrow a model from another compute budget.
CUDA is optional because generation and D2 evaluation use CPU.

See [README.md](./README.md) for installation, cache details, and the complete
test commands.
