# A8 — Critical reading of Chinchilla Table A6 (MMLU)

**Source:** Hoffmann et al., *Training Compute-Optimal Large Language Models*, Table A6 and Section 4.2.2, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556). The paper describes the reported overall MMLU result as 5-shot accuracy over 57 tasks.

## Recomputed summary

The means below are unweighted arithmetic means of the 57 per-task percentages displayed to one decimal place in Table A6.

| Measure | Recomputed from displayed Table A6 | Paper's narrative | Assessment |
|---|---:|---:|---|
| Chinchilla mean | 67.64% (67.6% rounded) | 67.6% | Consistent after rounding |
| Gopher mean | 60.61% (60.6% rounded) | Implied 60.0% by the stated 7.6-point gap | Does not reproduce from displayed rows |
| Mean difference | +7.03 percentage points (+7.0 pp rounded) | +7.6% / +7.6% on average | 0.57 pp discrepancy; not explained by rounding the one-decimal entries |
| Chinchilla higher / lower / equal | 51 / 4 / 2 of 57 | 51 / 4 / 2 | Counts match |

The four tasks where the displayed Chinchilla score is lower are `college_mathematics`, `econometrics`, `formal_logic`, and `moral_scenarios`. The two ties are `machine_learning` and `medical_genetics`. The relative increase over the recomputed Gopher mean is about 11.6%; therefore, the paper's “7.6%” is best read as a percentage-point claim, not a relative-percent gain.

## Points of inconsistency and limitations

1. **Average-gap mismatch:** Section 4.2.2 and the abstract describe a 7.6-point MMLU improvement. The mean of the 57 displayed Table A6 rows is 7.03 points. The Chinchilla mean itself reproduces the reported 67.6%; the Gopher mean and difference do not. The paper does not explain an alternative weighting or aggregation that would produce the stated gap.
2. **Counts are internally consistent:** The text and Figure 6 caption say 51 tasks improve, 4 regress, and 2 are unchanged; these counts agree with the 57 Table A6 pairs.
3. **Protocol is contextual rather than repeated:** Section 4.2.2 identifies the overall metric as 5-shot accuracy, while the Table A6 caption itself only says that subset performance is shown. Readers need the surrounding section to recover the evaluation setting.
4. **No uncertainty estimate:** The task table reports point accuracies only. The paper's model card notes that Chinchilla was not trained multiple times, so the task-level comparison has no run-to-run variance estimate.

**Reproduction note:** For a machine-readable check, `team_a/src/a8_review.py` accepts CSV columns `task,chinchilla,gopher` and reports the means and up/down/tie counts. The source table is intentionally not copied into this repository; the summary above is derived from its displayed values.
