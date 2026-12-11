# Three-minute dashboard demo

Use the **Câu chuyện chính** tab throughout. Do not recite memorized metric
values; point to the live cards, plots, and tables.

## Walkthrough

| Time | Screen action and talking point |
|---|---|
| 0:00–0:20 | Open with the question at the top: should compute go to a larger model or more data? Frame the dashboard as a measurement on this repository's runs. |
| 0:20–0:45 | Point to the three role cards. Explain that roles come from the fitted optimum and available checkpoints, while the chart includes every completed run at the selected budget. |
| 0:45–1:00 | Use the all-run loss-versus-size plot to show the measured valley and the fitted optimum. Note that the plot, not a remembered headline, is the source for this comparison. |
| 1:00–1:20 | Expand **6F · Đoán trước** and ask the audience to choose A, B, or C before generating. The choices are anonymized and stable for the entered prompt. |
| 1:20–1:45 | Enter or keep the story prompt and choose **Viết tiếp ba truyện**. Compare the anonymous continuations as illustrations, not as the scoring method. If generation is slow, use the saved-generation fallback. |
| 1:45–2:05 | Point to the held-out win-rate table and explain that a win means lower continuation loss on the same example. |
| 2:05–2:35 | Read the data-derived conclusion, then point to the run list so the audience can see if another completed run has lower validation loss than the selected paper role. |
| 2:35–3:00 | Close with the limitations: seed counts, validation/D2 relationship, TinyStories scale, and the warning that generated stories are illustrative. |

If time remains, open **6A–6C** for multi-budget IsoFLOP, paired D2 evidence,
and the compute ledger; then **6D–6E** for fit sensitivity and train curves.
Do not describe Appendix F and 6ND as equivalent when the ledger shows a
discrepancy.

## Five hard questions

1. **“Was this really the same compute?”**
   Show **6C · sổ cái FLOPs**. Explain which compute definition is close to
   target and point out the Appendix F discrepancy; do not make a blanket
   fairness claim.

2. **“Why call S3 the near-optimal model if another run has lower loss?”**
   Show the role cards, the all-run plot, and the conclusion. The role is
   selected by distance to fitted `N_opt`; it is not the lowest-loss run by
   definition.

3. **“Does the win rate prove the result?”**
   Show the holdout definition and Wilson interval, then expand **6B** for the
   paired bootstrap and sign test. These are story-level comparisons on one
   fixed holdout, not independent training seeds.

4. **“Can this result be generalized to large language models?”**
   Point to **Giới hạn và cách đọc**: the models and corpus are small, and the
   dashboard explicitly does not claim generalization to large models.

5. **“What if the machine has no GPU or a checkpoint is missing?”**
   Explain that the measured tables and plots use saved result files; CUDA is
   not needed. Without the matching local checkpoints, stay in data-only mode
   and do not retrain or borrow a checkpoint from another budget.
