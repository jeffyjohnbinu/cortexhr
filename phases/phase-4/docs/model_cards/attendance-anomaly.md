# Model Card: attendance anomaly detector `iforest-rules-attendance-1.0`   (CX-20)
**Purpose** Flag employee-months of attendance that a person should look at, with a reason code and a plain sentence. **Not for** deciding anything about a person on its own (pay, discipline, hiring, exit): a flag only asks a human to check. Not for another country, shift pattern or leave policy than the ones in this data.

**Data** `attendance_monthly_features`: 7,339 employee-months, 2025-04 to 2026-09. Fitted with **no labels**. No name, gender, age or other protected column is used; only day counts and hours. Hidden labels (`04_Validation_Vault/unlock_CX-05`, 150 injected anomalies) were used only to measure, after the flags were frozen.

**Method** 11 ratio features, IsolationForest (300 trees, 3% flagged, `random_state=42`) plus 2 rules (zero attendance month; days do not add up). A row is flagged if the model or a rule fires; rule hits are ranked first. Validation: measured against hidden labels; there is no train/test split because nothing is learned from labels.

**Metrics** (re-run 2026-11-20 on the saved model, `reports/task20_final_evaluation.json`; benchmark `anomaly_baselines`: about 0.40 precision, 0.59 recall)

| | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|
| Model OR rules | 238 | 90 of 150 | 0.378 | 0.600 |

Recall by type: absence streak 1.00, sudden drop 1.00, zero attendance 1.00, late spike 0.13, impossible hours 0.03. About equal to the benchmark. This is a synthetic dataset with injected errors; real attendance will behave differently.

**Explanations** Each flag has a reason code (`NO_ATTENDANCE`, `IMPOSSIBLE_RECORD`, `FULL_MONTH_LEAVE`, `LONG_UNPAID_ABSENCE`, `FREQUENT_LATE`, `PATTERN_SHIFT`, ...) and a sentence with that row's own numbers; catalogue in `models/reason_catalogue.json`. The model part shows its two most unusual ratios (`why_odd`).

**Fairness** No protected attribute is an input. Flag rates checked by group (share of rows flagged): by job level 2.3% to 3.9%, by department 1.3% to 7.7%. Part of the difference is expected (different leave patterns). It is a warning to look at, not proof of bias; no correction was made. Gender and age were not tested for this model (no such column in the table).

**Limits & risks** Misses almost all impossible-hours and late-spike rows. Flags found only by the model are right far less often (31 of 141); treat them as a second pass after rule-proven flags. About 60% of flags are false alarms: a person must check. Drift signs: share flagged far from 3%, a new working calendar, new leave types. Refit with `python export_models.py`.

**Version & owner** `iforest-rules-attendance-1.0`, exported 2026-11-01, card dated 2026-11-20. Owner: Jeffy John Binu
