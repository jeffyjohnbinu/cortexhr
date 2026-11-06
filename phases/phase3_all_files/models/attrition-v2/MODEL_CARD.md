# Model Card: attrition-v2   (CX-20 draft)
**Purpose.** Rank current employees by the chance of leaving within 12 months, so that HR can start supportive conversations. **Not for:** deciding pay, promotion, dismissal or hiring; automatic action of any kind; judging an individual from a score alone.

**Data.** `03_Data/csv/attrition_dataset.csv`: 2,389 rows, 2,383 after removing 6 exact duplicates (each employee once), 349 leavers (14.6%), observation dates 2021 to 2025, two sources: 383 `master_employee_snapshot` rows (2025-09-30) and 2,000 `historical_extension` rows. Removed (see `features.py`): the six columns known only after leaving (`exit_date`, `resignation_date`, `exit_reason`, `exit_interview_done`, `fnf_settlement_amount`, `voluntary_left_within_12m`), identifiers and dates, the `source` label, and any gender or age column (none are in the data). The 12 monthly attendance and payroll columns are **not used** (no gain; see report). 59 model-ready columns.

**Method.** Task 2 pipeline (`features.py`, fitted on training rows only) then LightGBM: 100 trees, learning rate 0.05, 4 leaves, minimum leaf size 40, subsample 0.9, column sample 0.8, L2 20 (simplest of 24 candidates within one standard error of the best); sigmoid calibrator learned on out-of-fold scores. Validation: StratifiedKFold(5, shuffle, random_state=42; seed not yet verified against Task 3), nested CV for the tuned score.

**Metrics** (nested CV, same folds as the reproduced baselines):

| | ROC-AUC | PR-AUC | High-band lift |
|---|---|---|---|
| Original benchmark sheet, logistic regression | 0.713 ± 0.010 | 0.332 | n/a |
| Reproduced logistic regression (balanced) | 0.709 ± 0.008 | 0.318 | 2.55 |
| **attrition-v2** | **0.716 ± 0.027** | 0.342 | 2.61 |

Gain over logistic regression: +0.004 ROC-AUC, 95% interval -0.020 to +0.028 over 25 paired folds: **not demonstrated**. On the 383 snapshot-type rows v2 is nominally worse (0.676 against 0.709). Calibration: ECE 0.013 after the sigmoid (0.020 raw).

**Explanations.** Top features by share of gain: months since last raise 22%, engagement score 20%, manager changes 9%, tenure 8%, commute distance 7%. A per-person explanation (SHAP) and a worked example belong to Task 14 and are not part of this card yet.

**Fairness.** Not tested for this model yet (the screener's fairness audit is Task 12 and covers resume ranking only). The inputs contain no gender or age column, but that does not show the scores are equal across groups; `04_Validation_Vault/protected_attributes.csv` allows a test.

**Limits & risks.** 349 leavers: wide uncertainty. The data mixes two populations and the people to be scored resemble the smaller one. 333 of the 430 employees to be scored also appear in the training data (their 2025-09-30 rows, all labelled "stayed"); see `docs/task13_attrition_v2_report.md`. Watch: the share of scored employees in the High band, the distribution of months since last raise and engagement, and observed leaving rates against predicted rates.

**Version & owner.** model_version `attrition-v2`, built 2026-11-04, owner: (project owner to fill in).
