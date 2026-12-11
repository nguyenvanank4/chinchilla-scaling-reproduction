# Dashboard data snapshot

Generated from the checked-in repository data and checkpoint files using
`extension/dashboard_logic.py`. No new training run was required for these
measurements.

## Available same-budget roles

The requested default `C=1e15` cannot be used: there is no completed checkpoint
and matching result JSON for at least two roles at that exact budget. The
dashboard consequently omits it rather than borrowing a model from another
budget.

Role matching uses the fitted validation-loss IsoFLOP optimum. A checkpoint is
called near-optimal, oversized, or undersized only if it lies within a factor
of two of `N_opt`, `4*N_opt`, or `N_opt/4`, respectively.

| Budget | IsoFLOP `N_opt` | Available role | Run | N parameters | D tokens | D/N | Measured run validation loss |
|---:|---:|---|---|---:|---:|---:|---:|
| `1e14` | 656,038 | Near optimum | `C1e14_S2` | 835,584 | 19,955,712 | 23.88 | 2.77165 ± 0.00007 (`n=2` seeds: 0,17) |
| `1e14` | 656,038 | Oversized | `C1e14_S4` | 3,440,640 | 4,849,664 | 1.41 | 4.4829 (`n=1`, seed 0) |
| `1e14` | 656,038 | Undersized | — | — | — | — | No checkpoint in the factor-of-two target band |
| `1e16` | 8,453,853 | Near optimum | `C1e16_S5` | 7,340,032 | 227,049,472 | 30.93 | 1.5867 (`n=1`, seed 0) |
| `1e16` | 8,453,853 | Oversized | — | — | — | — | No checkpoint in the factor-of-two target band |
| `1e16` | 8,453,853 | Undersized | `C1e16_S4` | 3,440,640 | 484,409,344 | 140.79 | 1.6471 (`n=1`, seed 0) |

`N_opt` values come from the fitted IsoFLOP output. Model size, token count,
seed, and run losses come from matching completed JSON/checkpoint pairs. The
`n=2` mean and standard deviation are computed from the two actual S2 run
losses, not from repeated copies of one result.

## D2: fixed holdout results

The cache scanned 2,119,489 nonempty training stories and 21,990 validation
stories. It found 6,601 exact full-story duplicates and 7,629 shared
first-32-token prefixes; 7,629 stories were excluded in total. Of the 14,360
eligible validation stories, 200 were sampled deterministically. Each example
uses the first 16 tokens as context and scores the following up-to-48 tokens.
The win rate counts a strict lower per-story continuation NLL as a win; ties
count as non-wins. Wilson intervals are across the 200 stories, not across
training seeds.

| Budget | Comparison | Mean held-out continuation NLL | Near-optimum wins | Wilson 95% |
|---:|---|---:|---:|---:|
| `1e14` | `C1e14_S2` vs `C1e14_S4` | 2.7759 vs 4.5144 | 200/200 (100%) | 98.1%–100.0% |
| `1e16` | `C1e16_S5` vs `C1e16_S4` | 1.5698 vs 1.6301 | 146/200 (73%) | 66.5%–78.7% |

At `1e14`, the result strongly favors the near-optimal checkpoint over the
very undertrained oversized checkpoint on this TinyStories holdout. At `1e16`,
the near-optimal model wins more often, but the mean loss difference is only
0.0603 nats/token and each model has one training seed. These results support
the comparison for these checkpoints and this dataset; they do not prove a
general rule for large language models.

## D3: parametric fit used by the dashboard

The dashboard reads the real-data fit from
`results/approach3_fit_params.json`:

| Parameter | Measured fit |
|---|---:|
| E | 1.309550 |
| A | 1,390.202615 |
| B | 2,467,391.806434 |
| alpha | 0.563095 |
| beta | 0.887260 |
| Scaling exponent a | 0.611754 |
| Scaling exponent b | 0.388246 |

At `1e14`, the fitted IsoFLOP minimum loss is 2.6402. For the S4 checkpoint,
the refreshed parametric formula estimates about 15,309,571 total tokens to
reach that fitted loss at its current parameter count, or 3.16 times its
current 4,849,664 tokens. This is a model-based estimate, not a result of
actually training S4 longer.

## Example prompts selected from all 200 D2 cases

These are not selected by visual story quality. “Largest gap” and “smallest
gap” are the three greatest and three smallest absolute per-story NLL
differences between S4 and S2 at `1e14`. For every row, `gap = S4 loss − S2
loss`; positive values favor S2. The generations below use seed 0, temperature
0.8, top-k 40, and at most 32 newly generated tokens. Both models sometimes
produce repetitive or ungrammatical text.

### Largest loss gaps

1. **Prompt:** “Once upon a time there was a creative little girl named Jenny. She loved to”<br>
   NLL: S2 `2.6079`, S4 `5.0061`; gap `+2.3981`.<br>
   S2 continuation: “play outside and play with her friends. One day, Lily met a little boy named Lily...”<br>
   S4 continuation: “happy. ‘The girl smiled to the lot.’ ...”
2. **Prompt:** “Once upon a time, there was a baby named Timmy. Timmy was a good”<br>
   NLL: S2 `1.5463`, S4 `3.8862`; gap `+2.3399`.<br>
   S2 continuation: “friend named Jerry. Mittens was a big friend. One day, Timmy's mommy said...”<br>
   S4 continuation: “things to be friend. ... Tom to play on the big dog...”
3. **Prompt:** “John was sad. He wanted a stamp but he did not know where to find”<br>
   NLL: S2 `2.8400`, S4 `5.1735`; gap `+2.3336`.<br>
   S2 continuation: “his own and make it move over the room. ...”<br>
   S4 continuation: “his water and was play to him the lot. ...”

### Smallest loss gaps

1. **Prompt:** “Once upon a time, there was a harmless little mouse called Max. He wanted”<br>
   NLL: S2 `3.7594`, S4 `4.3551`; gap `+0.5957`.
2. **Prompt:** “Summer and her mom were walking around the park on a cold Sunday”<br>
   NLL: S2 `4.5365`, S4 `5.3890`; gap `+0.8525`.
3. **Prompt:** “Once upon a time there were two puppies who lived in a house together”<br>
   NLL: S2 `3.8000`, S4 `4.6786`; gap `+0.8787`.

Even the smallest gaps are positive: S2 has lower measured continuation loss
on all 200 cases in this pair. However, the samples are from one fixed
validation corpus and the two models have only one seed in common. Use the
whole D2 table and show generated text without claiming that every sample is
better.
