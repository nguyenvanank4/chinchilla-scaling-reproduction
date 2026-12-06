# Slide content — Member B

These are content notes for slides 5, 6, and 8. Use the saved figures in `analysis/outputs/` and keep synthetic and real results visibly distinguished.

## Slide 5 — IsoFLOP: where is the minimum?

- **Visual:** `analysis/outputs/isoflop_total_eval_synthetic.png` for the pipeline demo; replace with `isoflop_total_eval_real.png` when the remaining training runs are available.
- Fix compute at C. Small N is capacity-limited; large N leaves fewer tokens D = C/(6N). The trade-off produces a U-shaped loss profile.
- Each star marks the fitted minimum. Explain that an out-of-range minimum is extrapolation, not an observed optimum.
- **Current real-data caveat:** only C=1e14 has at least three observed model sizes, so only that budget currently has a valid profile.

## Slide 6 — N_opt and D_opt as compute grows

- **Visual:** `analysis/outputs/scaling_power_law_real.png` for the current preliminary estimate; use the synthetic figure only to explain the pipeline.
- Log-log regression estimates N_opt proportional to C^a and D_opt proportional to C^b.
- Current real estimate: a=0.572, b=0.428 from three valid budgets; subset-bootstrap 10–90% ranges are 0.321–0.627 and 0.373–0.679.
- The interval is wide and coarse because only three budgets fit (80% subsamples contain two); label the result preliminary.
- Reference slopes to mention: Chinchilla summary 0.49/0.51, Approach 1 0.50/0.50, Approach 3 0.46/0.54, Kaplan 0.73/0.27.

## Slide 8 — Comparison and limitations

- **Visual:** table `analysis/outputs/scaling_exponents_real.csv`; show coverage report `analysis/outputs/run_coverage.json` alongside it.
- The six B runs are complete; 13/24 real logs are present, with 11 C runs still missing.
- Three budgets support parabola fits; `1e15` has no runs, while `3e15` has only two model sizes.
- The measured exponents are preliminary and the intervals are wide; do not present them as a final comparison with Kaplan.

## One-minute demo

Open `notebooks/demo_isoflop.ipynb` to demonstrate the synthetic pipeline. For the actual group result, show `analysis/outputs/isoflop_total_eval_real.png`, point out the minimum for each supported budget, then show `scaling_power_law_real.png` and explain the missing-budget/uncertainty limitations.
