# Task 5 summary: unusual attendance without labels

Notebook: `notebooks/04_attendance_anomaly.ipynb`. Code: `anomaly.py` (`AttendanceDetector`, `catch_rate`, `recall_by_type`, `precision_at_k`), 8 tests in `tests/test_anomaly.py` (all 20 tests in the repo pass).

## What I built
- **Columns:** the numeric attendance columns, turned into shares so a part-month (new joiner) is comparable: present, unpaid, paid-leave and WFH shares, late rate, hours, overtime, unpaid streak, half days, plus an "accounting gap" (scheduled days minus days accounted for, should be 0).
- **Model:** IsolationForest, 300 trees, 3% contamination, no labels. Odd rows are isolated after few random splits. Contamination only sets how many rows get flagged (221 of 7,339), it is not a claim that 3% are bad.
- **Rules (2):** R1 a whole scheduled month at zero days present that paid leave does not explain (15 rows). R2 days that do not add up: more WFH days than days present, or a day or more unaccounted for (82 rows).
- **Combined:** flagged if the model or a rule fires (238 rows). The flags were saved and hashed before the label file was opened.

## Measured against the hidden labels (150 injected anomalies, 5 types)
| Detector | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|
| IsolationForest only (3%) | 221 | 90 | 0.407 | 0.600 |
| Rules only (R1 + R2) | 97 | 59 | 0.608 | 0.393 |
| **Combined (model OR rules): reported result** | 238 | 90 | 0.378 | 0.600 |
| Benchmark sheet (Isolation Forest, 3%) | 221 | 89 | 0.403 | 0.593 |

Honest reading: the model matches the benchmark. **The rules added no true catches** (same 90) and 17 extra false alarms, so combining lowered precision. The rules are cleaner alone (0.61) but find only 39%. For this data, rules + model did not beat the model alone.

## Which anomaly types are hardest
| Type | Caught | Recall |
|---|---|---|
| ZERO_ATTENDANCE | 15 of 15 | 100% |
| SUDDEN_DROP | 30 of 30 | 100% |
| ABSENCE_STREAK | 40 of 40 | 100% |
| LATE_SPIKE | 4 of 30 | 13% |
| IMPOSSIBLE_HOURS | 1 of 35 | 3% |

All 60 misses are LATE_SPIKE or IMPOSSIBLE_HOURS (about 17 hours a day on average, about 16 late arrivals in a month). Why they are hard: each is odd in **one** column out of eleven while the rest look normal, and the forest cuts on random columns, so such rows are rarely isolated early. Each type is also a small cluster of similar odd rows (35 and 30), and similar odd points hide each other. They are easy for a human threshold: the pre-label check table already showed 35 rows above 12 hours and 33 rows with 8 or more lates. I looked at that table and did not turn it into rules. That was a design miss.

## Think for yourself: who reviews the flags?
This detector flags about 12 rows a month, easy to read. If it flagged 1,000, rank them. Top 50 flags are almost fully real (50 of 50 with rules first, 49 of 50 by score alone); around 100 flags precision falls to 0.6. Rules first was not clearly better than score alone beyond the top 50 here. Recommendation: **review budget about 50 a month, ranked by score, each flag showing `why_odd` (the two most unusual columns), repeat flags grouped by employee.**

## Post-hoc result (NOT the reported score)
After seeing the labels I tested two extra one-column rules with the thresholds from my pre-label table: R3 average hours above 12, R4 8 or more late arrivals. Result: 300 flagged, 150 caught, precision 0.50, recall 1.00 (R3 35 of 35 real, R4 31 of 33 real). Diagnostic: R2a (WFH above present) 19 of 19 real, but R2b (days do not add up) only 31 of 69 real. This was decided after the labels, so it is a lesson, not a claim. The data is synthetic and clean, thresholds are policy choices, and it needs a fresh month of data to prove.

## Disclosures
- The benchmark sheet `anomaly_baselines` (its feature list and 0.403 / 0.593) was read before I built the detector. I chose different features (ratios, accounting gap, WFH share), but I cannot claim I never saw its list.
- `answer_key_notes` was opened in Task 1; three rows mention anomalies or attendance. Not re-read, not used here.
- The daily sheet `attendance_daily_examples` has `is_anomaly` labels. Not used.
- Labels: the first measurement used the workbook sheet `attendance_anomaly_labels`; the official `04_Validation_Vault/unlock_CX-05_attendance_anomaly_labels.csv` arrived later. The two are identical (150 rows), so no number changed, and the notebook now reads the official file (`reports/label_source_check.txt`).
- `catch_rate()` in `anomaly.py` is my own; a test (`tests/test_official_files.py`) checks it gives the same numbers as the official `05_Starter/cortexhr_helpers.py`.

## Completion checklist
- [x] Precision and recall reported (above)
- [x] A note on the anomaly types that were hard (above)
- [x] You never trained on the labels (`fit()` takes no labels; `build_features()` refuses label columns; flags hashed before labels were read)
- [x] Rules and model are both explained

## Evidence for your report
- Metrics table: above, `reports/task5_metrics.csv`
- List of missed types and why: above, `reports/task5_recall_by_type.csv`, chart `reports/figures/task5_recall_by_type.png`
- Also: `reports/figures/task5_precision_at_k.png`, `reports/task5_flags_frozen.csv`, `reports/task5_posthoc_v2.csv`
