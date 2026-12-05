# A7 — Fixed-horizon cosine ablation

## Setup

S2–S5 were trained with a cosine schedule planned for 150,000,000 tokens. The
global batch is 32,768 tokens, so the horizon rounds to 4,578 optimizer steps
(150,011,904 tokens). Each fixed-horizon run uses seed 0, TinyStories, BPE-4096,
bf16, AdamW, and the same model-specific settings as its matched run where
applicable. S2–S4 use the completed `C1e14` baselines; S5 had no such baseline,
so `A7_matched20M_S5` was trained to provide one.

The comparison uses validation loss recorded at the matched run's final step
in both curves. A negative delta means the fixed-150M schedule has lower loss
at the same training-token count. Loss is in nats/token.

## Results

| Model | Matched run | Matched tokens | Matched-schedule loss | Fixed-150M loss at same tokens | Fixed − matched |
|---|---|---:|---:|---:|---:|
| S2 | `C1e14_S2` | 19,955,712 | 2.7717 | 2.5977 | -0.1740 |
| S3 | `C1e14_S3` | 9,797,632 | 3.1567 | 2.8675 | -0.2892 |
| S4 | `C1e14_S4` | 4,849,664 | 4.4829 | 3.3045 | -1.1784 |
| S5 | `A7_matched20M_S5` | 19,988,480 | 2.6186 | 2.1937 | -0.4249 |

All four fixed-horizon deltas are negative. Therefore these runs do **not**
support the claim that the fixed-horizon schedule overestimates loss at small
token budgets; the observed validation loss is lower than the matched-schedule
baseline in every comparison. The plotted learning curves are in
`team_a/figures/a7_kaplan_fixed_150m.png`; machine-readable values are in
`team_a/results/ablation/comparison.csv`.

## Interpretation and caveat

This comparison changes both the cosine decay horizon and the warm-up duration:
the fixed-horizon runs use 137 warm-up steps, while matched baselines use
4–18. In particular, S4's matched run lasts only 148 steps, so its comparison
is especially sensitive to the different warm-up. The experiment consequently
compares the complete schedule settings, not the cosine horizon in isolation.
The results are specific to these TinyStories runs, seed, validation split,
and training setup; they are not evidence of a general scaling-law effect.
