# Slide content — Member B

These are content notes for slides 5, 6, and 8. The PowerPoint section is generated as `slides/member_b_isoflop.pptx` by `py -3 slides/build_member_b_deck.py`. Keep synthetic and real results visibly distinguished.

To rebuild after refreshing the analysis outputs, install `python-pptx` if it is unavailable and run:

```powershell
py -3 slides/build_member_b_deck.py
```

## Slide 5 — IsoFLOP: where is the minimum?

- **Visual:** `analysis/outputs/isoflop_total_train_real.png` (paper-matched smoothed training loss).
- Fix compute at C. Small N is capacity-limited; large N leaves fewer tokens D = C/(6N). The trade-off produces a U-shaped loss profile.
- Each star marks the fitted minimum. Explain that an out-of-range minimum is extrapolation, not an observed optimum.
- **Current real-data caveat:** three budgets have valid profiles; 1e15 has no runs and 3e15 has only two models.

## Slide 6 — N_opt and D_opt as compute grows

- **Visual:** `analysis/outputs/scaling_power_law_real_train.png` for the paper-matched preliminary estimate; use the synthetic figure only to explain the pipeline.
- Log-log regression estimates N_opt proportional to C^a and D_opt proportional to C^b.
- Current smoothed-training-loss estimate: a=0.576, b=0.424 from three valid budgets; subset-bootstrap 10–90% ranges are 0.303–0.636 and 0.364–0.697.
- Validation-loss sensitivity is similar: a=0.572, b=0.428.
- The interval is wide and coarse because only three budgets fit (80% subsamples contain two); label the result preliminary.
- Paper comparison: Chinchilla Approach 2 is a=0.49 (10–90%: 0.462–0.534), b=0.51 (0.483–0.529); Approach 1 is 0.50/0.50, Approach 3 is 0.46/0.54, Kaplan is 0.73/0.27.
- Explicitly note the paper uses nine budgets (6e18–3e21 FLOPs), versus three fit-capable budgets here; our bootstrap interval is very coarse and includes the paper's values.

## Slide 8 — Comparison and limitations

- **Visual:** table `analysis/outputs/scaling_exponents_real_train.csv`; show coverage report `analysis/outputs/run_coverage.json` alongside it.
- The six B runs are complete; 13/24 real logs are present, with 11 C runs still missing.
- Three budgets support parabola fits; `1e15` has no runs, while `3e15` has only two model sizes.
- The measured exponents are preliminary and the intervals are wide; do not present them as a final comparison with Chinchilla or Kaplan.

## One-minute demo

Open `notebooks/demo_isoflop.ipynb` to demonstrate the synthetic pipeline. For the actual group result, show `analysis/outputs/isoflop_total_train_real.png`, point out the minimum for each supported budget, then show `scaling_power_law_real_train.png` and explain the missing-budget/uncertainty limitations. Contrast with validation-loss sensitivity only if time permits.
