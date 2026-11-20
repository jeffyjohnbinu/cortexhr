# Model Card: attrition-v2   (CX-20)
**Purpose** Rank current employees by the chance of leaving within 12 months, with three plain reasons each, so that HR can start supportive conversations. **Not for** deciding pay, promotion, dismissal or hiring; automatic action of any kind; judging a person from a score alone. Every output says it needs human review.

**Data** `attrition_dataset`: 2,389 rows, 2,383 after removing 6 exact duplicates, 349 leavers (14.6%), observed 2021 to 2025, two sources (383 snapshot rows at 2025-09-30 and 2,000 historical rows). Removed (`features.py`): the six columns known only after leaving (exit date, resignation date, exit reason, exit interview, final settlement, `voluntary_left_within_12m`), ids, dates, the `source` label. No gender or age column exists in the data. The 12 monthly attendance and payroll columns are not used (no gain). 59 model-ready columns. Scored today: `attrition_scoring_2026`, 430 employees.

**Method** Task 2 pipeline (fitted on training rows only) then LightGBM: 100 trees, learning rate 0.05, 4 leaves, min leaf 40, subsample 0.9, column sample 0.8, L2 20 (simplest of 24 candidates within one standard error of the best); sigmoid calibration learned on out-of-fold scores. Validation: StratifiedKFold(5, shuffle, `random_state=42`; seed **not yet verified** against the Task 3 notebook), nested CV for the tuned score. Risk bands: High = top 10%, Medium = next 20% (company rule).

**Metrics** (5-fold CV; re-run 2026-11-20 with the saved settings; benchmark sheet `baseline_benchmarks`)

| | ROC-AUC | PR-AUC | Precision / recall, top 10% | Lift |
|---|---|---|---|---|
| Benchmark sheet, logistic regression | 0.713 | 0.332 | n/a | n/a |
| Logistic regression, balanced (reproduced) | 0.709 ± 0.008 | 0.318 | 0.374 / 0.255 | 2.55 |
| **attrition-v2, nested CV (honest headline)** | **0.716 ± 0.027** | 0.342 | n/a | 2.61 |
| attrition-v2, saved settings (settings chosen on the same data: a little optimistic) | 0.720 ± 0.025 | 0.341 | 0.391 / 0.266 | 2.67 |

Gain over logistic regression: +0.004 ROC-AUC, 95% interval -0.020 to +0.028 over 25 paired folds: **not demonstrated**. Calibration out of fold: ECE 0.016, slope 1.00. Today: 43 High, 86 Medium, 301 Low; mean score 0.106, highest 0.415. A score of 0.90 or more would send us back to look for leakage; none is near.

**Explanations** Exact SHAP values on the reported scale, joined into 20 driver groups (17 can be shown, 3 never are: experience, absence and leave, place and education, because they can stand in for age, health or background). Top features by gain: months since last raise 22%, engagement 20%, manager changes 9%, tenure 8%, commute 7%. Worked example, EMP-0403 (score 0.415, High): "Raises risk a lot: 1 manager change in the last 12 months"; "Raises risk a lot: engagement survey score is 3.1 out of 5, below the typical 3.6"; "Raises risk a lot: last performance rating is 2.0 out of 5, well below the typical 3.0". Reasons show what moved the score compared with a typical current employee, not cause; they change with the reference chosen (same first reason for 72% of people, all three for 14%).

**Fairness** First test, 2026-11-20 (gender and age band come from `04_Validation_Vault`, used only here). Mean score for the 430: Female 0.099 (n=183), Male 0.112 (n=235), Other 0.090 (n=12): gap 2.3 points; High-band share 9.3% vs 10.6%. In the training data women left slightly **more** often (15.5% vs 13.9%), so the lower scores for women do not follow what happened and are not explained by the data; they may come from who is in the current group. Age band: mean score 0.093 (35-44) to 0.130 (under 25), High-band share 5.6% (35-44) to 15.6% (under 25); only 4 people are 45+, so nothing is concluded for them. Age and gender are not inputs, but tenure, pay and similar columns can stand in. **Remaining:** the gender gap was not removed or explained; HR must not use the score to treat groups differently, and the test should be repeated each quarter.

**Limits & risks** 349 leavers: wide uncertainty. The data mixes two populations; the people to score look like the smaller one. 333 of the 430 also appear in training as "stayed" rows. `last_performance_rating` is missing for 22.6% of the people to score (7.6% in training). **Monitor today: ALERT**, `months_since_last_raise` PSI 3.83 because training mixes historical and snapshot rows (PSI against the snapshot rows alone 0.01); three more features WATCH. Bands are cohort-relative: one person cannot be banded alone. Watch the share in High, raise-drought and engagement distributions, observed against predicted leaving.

**Version & owner** `attrition-v2` (Task 13), card dated 2026-11-20 (supersedes `models/attrition-v2/MODEL_CARD.md`). Owner: <your name>
