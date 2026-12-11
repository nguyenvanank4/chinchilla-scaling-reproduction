# Demo 1 — training log walkthrough (about 1 minute)

Run from the repository root:

```powershell
python slides/demo1_member_a.py
```

The script opens the completed `results/C1e14_S1.json` log and prints the run status, model parameter count, training steps/tokens, compute check, and initial-to-final training and validation losses. This is the reliable fallback if live GPU training is unavailable.

Talk track:

1. Point out `N_total` for S1 and the target compute budget `C`.
2. Show `D = C / (6N)` as the continuous token estimate. The run uses whole batches of 32,768 tokens, so the actual `D` is rounded to a whole number of steps.
3. Compare `6 * N_total * D_tokens` with the target budget and show the loss decreasing over the recorded training curve.
4. Clarify that this is a completed experimental log, not a live run; live training is not needed for the demo.

Expected log: `C1e14_S1`, 458,752 parameters, 1,109 steps, and 36,339,712 actual training tokens. Exact loss values are read from the checked-in JSON at demo time.
