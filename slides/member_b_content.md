# Slide content — Member B

These are content notes for slides 5, 6, and 8. The PowerPoint section is generated as `slides/member_b_isoflop.pptx` by `python slides/build_member_b_deck.py`. Keep synthetic and real results visibly distinguished.

To rebuild after refreshing the analysis outputs, install `python-pptx` if it is unavailable and run:

```powershell
python slides/build_member_b_deck.py
```

## Slide 5 — IsoFLOP: where is the minimum?

- **Visual:** `analysis/outputs/isoflop_total_train_real.png` (paper-matched smoothed training loss).
- Fix compute at C. Small N is capacity-limited; large N leaves fewer tokens D = C/(6N). The trade-off produces a U-shaped loss profile.
- Each star marks the fitted minimum. All **5/5 budgets** (`1e14`–`1e16` FLOPs) across **24/24 valid runs** yield convex parabolas with minima inside the observed model grid (`6.61e5`, `9.92e5`, `2.09e6`, `4.22e6`, `8.50e6`).

## Slide 6 — N_opt and D_opt as compute grows

- **Visual:** `analysis/outputs/scaling_power_law_real_train.png` for the paper-matched 24-run estimate; use the synthetic figure only to explain the pipeline.
- Log-log regression estimates N_opt proportional to C^a and D_opt proportional to C^b.
- Smoothed-training-loss estimate (5 budgets, 24/24 runs): `a=0.570`, `b=0.430` (`R²_N=0.9934`, `R²_D=0.9884`), subset-bootstrap 10–90% ranges (`sample_size=4`): `a [0.554, 0.615]`, `b [0.385, 0.446]`, mean `D/N = 35.6` (~`23.1` at `1e16`).
- Validation-loss sensitivity is nearly identical: `a=0.571`, `b=0.429` (`10–90%`: `a [0.557, 0.610]`).
- Paper comparison: Chinchilla Approach 2 is `a=0.49` (10–90%: `0.462–0.534`), `b=0.51` (`0.483–0.529`); Approach 1 is `0.50/0.50`, Approach 3 is `0.46/0.54`, Kaplan is `0.73/0.27`.

## Slide 8 — Comparison and limitations

- **Visual:** table `analysis/outputs/scaling_exponents_real_train.csv`; coverage report `analysis/outputs/run_coverage.json` (`24/24` valid, `0` missing).
- All 5 budgets (`1e14`–`1e16` FLOPs) support convex parabola fits; the group's exponent `a=0.570` lies between Chinchilla (`0.49`) and Kaplan (`0.73`), consistent with Approach 3 (`a=0.600–0.624`) at small scale on TinyStories.
- Note scale and corpus differences: Chinchilla uses 9 budgets (`6e18–3e21` FLOPs) on MassiveText, whereas this study uses 5 budgets (`1e14–1e16` FLOPs) and 0.46M–51.77M parameters on TinyStories.

## One-minute demo

Open `notebooks/demo.ipynb` (integrated 3-member demo) or `notebooks/demo_isoflop.ipynb` to show `analysis/outputs/isoflop_total_train_real.png`, point out the 5 budget minima, then show `scaling_power_law_real_train.png` and explain the alignment with Approach 3.
