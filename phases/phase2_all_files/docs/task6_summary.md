# Task 6 summary: catch payroll mistakes

Notebook: `notebooks/06_payroll_anomaly.ipynb`. Code: `payroll_anomaly.py` (`PayrollDetector`, `apply_rules`, `build_features`, `catch_rate`, `recall_by_type`, `precision_by_type`, `precision_at_k`, post-hoc `apply_extra_rules`). 11 tests in `tests/test_payroll_anomaly.py`.

## What I built
- **Data:** 7,355 payslips (employee-months), 23 columns. Columns explained in the notebook (section 1).
- **Ratio features (12):** gross vs fixed gross, gross gap, deduction ratio, deduction gap, net ratio, net gap, tax ratio, overtime hours, overtime rate, variable share, fixed pay vs the person's usual, payable share. Ratios keep small and big salaries on one scale.
- **Rules (6, readable by a clerk):** R1 duplicate payment (15 rows), R2 net pay zero or negative (13), R3 gross does not equal earned + overtime + variable (35), R4 deductions total wrong (5), R5 net does not equal gross - deductions (42), R6 overtime above 50 hours or paid to a role not eligible (8).
- **Model:** IsolationForest, 300 trees, 2.5% contamination, no labels (`fit()` takes none; `build_features()` refuses label columns).
- **Combined:** flagged if model or any rule fires: 230 rows. Flags saved and hashed (`reports/task6_flags_frozen.sha256`) before the labels were opened.

## Measured against hidden labels (100 injected errors, 8 types)
| Detector | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|
| IsolationForest only (2.5%) | 184 | 35 | 0.190 | 0.35 |
| Rules only (R1-R6) | 78 | 78 | 1.000 | 0.78 |
| **Combined: reported result** | 230 | 81 | 0.352 | 0.81 |
| Benchmark sheet (IF, 2.5%) | 184 | 40 | 0.217 | 0.40 |

## Per error type (combined)
| Type | Caught | Recall | Model only | Rules only |
|---|---|---|---|---|
| DOUBLE_PAYMENT | 15 of 15 | 100% | 0% | 100% |
| ZERO_PAY | 5 of 5 | 100% | 0% | 100% |
| NEGATIVE_NET | 8 of 8 | 100% | 100% | 100% |
| WRONG_DECIMAL | 15 of 15 | 100% | 100% | 100% |
| ROLE_MISMATCH | 15 of 15 | 100% | 13% | 100% |
| STALE_SALARY | 12 of 12 | 100% | 0% | 100% |
| OVERTIME_SPIKE | 10 of 15 | 67% | 60% | 53% |
| MISSED_DEDUCTION | 1 of 15 | 7% | 7% | 0% |

## What the rules caught that the model missed
Rules found 46 real errors the model never flagged: all 15 DOUBLE_PAYMENT, all 12 STALE_SALARY, 5 ZERO_PAY, 13 ROLE_MISMATCH and a few others. The model added only 3 real catches (overtime) and 149 false alarms (part-month pay and big-bonus months look odd by ratio but are correct). On this data the rules beat the model on every error type. Rules plus model did not beat rules alone on precision.

## Think for yourself: hardest type
**MISSED_DEDUCTION** (1 of 15): a missing PF line is 1,800 of a 100,000 payslip, so no ratio moves. A person who knows "PF is always charged" sees it at once. **OVERTIME_SPIKE** next: 5 spikes (6 to 48 hours) sit inside the 50-hour cap.

## Review budget
Ranked rules first, then model score: top 50 flags are 50 of 50 real, top 100 is 78 of 100. Beyond 78 flags only model alerts remain (precision 0.52 at 150, 0.35 at 230). Suggested: review the rule hits first (about 78 a year of data), model alerts only as a second pass.

## Post-hoc result (NOT the reported score)
After seeing labels I added R7 (overtime pay must be 2 x hourly rate, hourly = fixed / (26 x 8)) and R8 (PF missing although the person is normally charged PF). R7 15 of 16 fired rows real overtime spikes (plus one ROLE_MISMATCH), R8 15 of 15 real. Result: rules R1-R8 alone flag 100 and catch all 100 (precision 1.0, recall 1.0); with the model 249 flagged, 100 caught (0.402 / 1.00). Decided after the labels, so it is a lesson, not a claim. My first overtime_rate feature used a 31-day basis and hid the spike. The data is synthetic and clean; needs a fresh month to prove.

## Disclosures
- Benchmark sheet `anomaly_baselines` (0.217 / 0.40, its feature list) read before building. I made my own features.
- `answer_key_*` sheets opened in Task 1, not used here.
- Labels: the first measurement used the workbook sheet `payroll_anomaly_labels`; the official `04_Validation_Vault/unlock_CX-06_payroll_anomaly_labels.csv` arrived later. The two are identical (100 rows), so no number changed, and the notebook now reads the official file (`reports/label_source_check.txt`).
- `catch_rate()` in `payroll_anomaly.py` is my own; a test checks it gives the same numbers as the official `05_Starter/cortexhr_helpers.py`.

## Completion checklist
- [x] Metrics reported for each error type
- [x] Rules plus model compared with the model alone
- [x] You never trained on the labels
- [x] You can explain each ratio you made (notebook section 2)
