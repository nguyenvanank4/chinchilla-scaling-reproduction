# Slide content — Member B

These are content notes for slides 5, 6, and 8. The PowerPoint section is generated as `slides/member_b_isoflop.pptx` by `python slides/build_member_b_deck.py`. Keep synthetic and real results visibly distinguished.

To rebuild after refreshing the analysis outputs, install `python-pptx` if it is unavailable and run:

```powershell
python slides/build_member_b_deck.py
```

## Slide 5 — IsoFLOP: where is the minimum?

- **Visual:** `analysis/outputs/isoflop_total_train_real.png` (paper-matched smoothed training loss).
- Fix compute at C. Small N is capacity-limited; large N leaves fewer tokens D = C/(6N). The trade-off produces a U-shaped loss profile.
- Each star marks the fitted minimum. Explain that an out-of-range minimum is extrapolation, not an observed optimum.
- **Current real-data caveat:** all five compute budgets have valid profiles, with four to five model sizes per budget. Each fitted minimum is an estimate within the sampled grid, not a separately trained run.

## Slide 6 — N_opt and D_opt as compute grows

- **Visual:** `analysis/outputs/scaling_power_law_real_train.png` for the paper-matched 24-run estimate; use the synthetic figure only to explain the pipeline.
- Log-log regression estimates N_opt proportional to C^a and D_opt proportional to C^b.
- Current smoothed-training-loss estimate: a=0.5682, b=0.4318 from five valid budgets; subset-bootstrap 10–90% ranges are a=0.5527–0.6102 and b=0.3898–0.4473.
- Validation-loss sensitivity is similar: a=0.5687, b=0.4313; its 10–90% ranges are a=0.5565–0.6056 and b=0.3944–0.4435.
- The bootstrap resamples four of five budget minima, yielding only five distinct subsets. It measures sensitivity to the sampled budgets, not variability across independent training runs; label the result preliminary.
- Paper comparison: Chinchilla Approach 2 is a=0.49 (10–90%: 0.462–0.534), b=0.51 (0.483–0.529); Approach 1 is 0.50/0.50, Approach 3 is 0.46/0.54, Kaplan is 0.73/0.27.
- Explicitly note the paper uses nine much larger budgets (6e18–3e21 FLOPs), versus five budgets from 1e14–1e16 FLOPs here; the scales and methods differ, so avoid claiming a contradiction.

## Slide 8 — Comparison and limitations

- **Visual:** table `analysis/outputs/scaling_exponents_real_train.csv`; show coverage report `analysis/outputs/run_coverage.json` alongside it.
- All 24 planned real logs are valid; four additional seed-17 runs are reported separately and are not included in the primary fit. The six B-owned training runs are included in the shared grid.
- All five budgets support parabola fits, each with at least four model sizes.
- The measured exponents are preliminary; budget-level bootstrap is coarse and is not a final statistical comparison with Chinchilla or Kaplan.

## One-minute demo

Open `notebooks/demo_isoflop.ipynb` to demonstrate the synthetic pipeline. For the actual group result, show `analysis/outputs/isoflop_total_train_real.png`, point out the fitted minimum for each of the five budgets, then show `scaling_power_law_real_train.png` and explain the budget-level uncertainty limitation. Contrast with validation-loss sensitivity only if time permits.
