# Task 4 summary: metrics and risk bands

Notebook: `notebooks/03_metrics_and_risk_bands.ipynb` (runs top to bottom, re-creates the Task 3 out-of-fold scores and checks they match). Helpers: `evaluation.py` (`binary_report`, `risk_bands`, `band_table`, `lift_table`), 5 tests in `tests/test_evaluation.py`.

## Metrics (logistic regression, out-of-fold scores, all 2,383 rows pooled)
| Number | Value | Plain words |
|---|---|---|
| ROC-AUC | 0.708 | a random leaver outranks a random stayer 71% of the time |
| PR-AUC | 0.302 | the top of the list is about twice as rich in leavers as chance (chance = 0.146) |
| Precision / recall at 0.5 | 0.254 / 0.619 | flags 850 people, 1 in 4 really leaves, finds 62% of leavers |
| Accuracy | 0.678 | misleading: "always stays" gets 0.854 |
| Top-10% hit rate | 36% vs 14.6% random | lift about 2.5x |

PR-AUC here is pooled over all rows (0.302). Task 3 reported the mean of five per-fold values (0.316). Both are right; they average in different ways.

## Calibration: does 30% really mean 3 in 10? No, not for the raw scores
- The balanced class weights push every score up: average predicted 0.42, real share who left 0.146.
- A group scored about 0.83 really loses 36%. A group scored about 0.30 loses about 7%.
- Raw Brier 0.208 is worse than giving everyone the base rate (0.125).
- Fix: sigmoid calibration fitted inside each training fold. Average becomes 0.150, Brier 0.115, curve hugs the diagonal, ROC-AUC unchanged (0.711).
- Chart: `reports/figures/task4_calibration.png`.

## Risk bands (calibrated score; High = top 10%, Medium = next 20%, Low = rest)
| Band | People | Real leavers | Leaver rate | Share of all leavers | Lift |
|---|---|---|---|---|---|
| High | 238 | 87 | 36.6% | 24.9% | 2.50 |
| Medium | 477 | 108 | 22.6% | 30.9% | 1.54 |
| Low | 1,668 | 154 | 9.2% | 44.1% | 0.63 |

Honest reading: the High band is 2.5 times as rich in leavers as a random pick, but it holds only 1 in 4 leavers, and 44% of leavers sit in Low. Bands from the raw score are almost identical (High 35.7%), so the ranking is the same; calibration matters for the percentages.

## Lift (think for yourself)
Top 10% of scores: 87 real leavers out of 239 people, a random 10% would hold about 35. Top 30% captures 56% of leavers (random 30%). Chart: `reports/figures/task4_lift_chart.png`.

## Real versus simulated rows
ROC-AUC 0.70 on the 383 real rows, 0.71 on the 2,000 simulated rows. About the same, but the real set is small.

## Manager note
`docs/manager_note.md` (340 words, one page). It says plainly that a score supports a human decision, that High is a short list for a conversation, and that "Low" does not mean safe. Gender and age were checked: neither is a model input. Fairness across groups is not tested yet.

## Completion checklist
- [x] Can explain PR-AUC to a non-technical person (notebook section 1)
- [x] Bands counted and checked against real leavers (table above)
- [x] Note says a score supports a human decision
- [x] Everything reproducible from one notebook

## Evidence for your report
- Metrics table: above, `reports/task3_baseline_scores.csv`, and notebook section 1
- Calibration chart: `reports/figures/task4_calibration.png`
- The one-page note: `docs/manager_note.md`
- Also: `task4_risk_bands.png`, `task4_lift_chart.png`, `reports/task4_scored_with_bands.csv`
