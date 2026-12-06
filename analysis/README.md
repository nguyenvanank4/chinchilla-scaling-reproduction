# IsoFLOP analysis (Member B)

Run commands from the repository root. Synthetic data is a pipeline check, not an experimental result:

```powershell
py -3 analysis/synthetic.py
py -3 analysis/isoflop_fit.py --input analysis/outputs/synthetic_results.json --include-synthetic --tag synthetic
py -3 analysis/bootstrap.py --profiles analysis/outputs/isoflop_total_eval_synthetic.json --tag synthetic
```

Analyze actual training logs and the A7 ablation results:

```powershell
py -3 analysis/load_results.py --input results
py -3 analysis/isoflop_fit.py --input results --tag real
py -3 analysis/isoflop_fit.py --input results --loss train --tag real
py -3 analysis/bootstrap.py --profiles analysis/outputs/isoflop_total_train_real.json --tag real_train
py -3 analysis/isoflop_fit.py --input results --parameter-count nonembed --tag real
py -3 analysis/envelope.py --input results --ablation-dir team_a/results/ablation
py -3 analysis/demo.py --budget 1e15 --profiles analysis/outputs/isoflop_total_eval_synthetic.json
py -3 -m unittest analysis.test_analysis -v
```

Outputs are written to `analysis/outputs/`. Synthetic and real fits use separate suffixes so they cannot overwrite each other. By default, synthetic logs are excluded from empirical analysis. `isoflop_fit.py` requires at least three distinct model sizes per budget and reports insufficient or non-convex fits explicitly; power-law regression requires at least two successful budget minima. Bootstrap requires at least three successful budget minima.

For comparison with the paper's Approach 2, use `--loss train`: the paper fits final smoothed training loss. The default `--loss eval` is a validation-loss sensitivity analysis; do not conflate its estimates with the paper-matched result.

The six runs assigned to B by the current plan are `C3e14_S1`, `C3e14_S2`, `C3e14_S3`, `C3e15_S4`, `C1e16_S6`, and `C1e16_S7`. They are now present in the workspace `results/` directory. For reproduction on a GPU, run each with:

```powershell
py -3 team_a/src/train.py --model S1 --budget 3e14 --micro_bs 8 --precision auto --runner B
py -3 team_a/src/train.py --model S2 --budget 3e14 --micro_bs 8 --precision auto --runner B
py -3 team_a/src/train.py --model S3 --budget 3e14 --micro_bs 8 --precision auto --runner B
py -3 team_a/src/train.py --model S4 --budget 3e15 --micro_bs 8 --precision auto --runner B
py -3 team_a/src/train.py --model S6 --budget 1e16 --micro_bs 8 --precision auto --runner B
py -3 team_a/src/train.py --model S7 --budget 1e16 --micro_bs 8 --precision auto --runner B
```

Training requires a CUDA-capable environment and prepared TinyStories data. Do not treat synthetic runs as substitutes for these six training logs.
