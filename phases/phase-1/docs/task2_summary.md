# Task 2 summary: reusable feature pipeline

**Deliverable:** `features.py` with `build_pipeline()`. Raw attrition rows go in, 71 model-ready numbers per row come out (42 numeric, 29 one-hot).
`FeatureBuilder` does the cleaning and joins; the sklearn `ColumnTransformer` imputes, scales and one-hot encodes.
Run `pytest -v tests/` (7 checks, all pass) or open `notebooks/02_feature_pipeline.ipynb`.

## Columns: drop, keep, transform
Full table: `reports/task2_column_decisions.csv`.
- **Drop:** 6 leakage columns, ids, `observation_date` (after it picks the monthly window), `role_id` (48 values), `source`.
- **Transform:** pay (3 typos blanked, log), `work_location` (16 spellings to 9 cities), `highest_education` (27 labels to 4 levels), negative tenure and experience blanked, attendance and WFH clipped to 0 to 1, four "blank means something" columns get a 0/1 flag.
- **Keep:** the other numeric columns and `department_id`, `work_mode`, `employment_type`.
- **New:** 12 monthly attendance and payroll summaries and `raise_drought_ratio`.

## Attendance and payroll: three things that would have gone wrong
1. **Future months.** The monthly tables run Apr 2025 to Sep 2026. The real snapshot is dated 30 Sep 2025. Leavers stop appearing in payroll after they go, so "months of data after the observation date" predicts the target with ROC-AUC 0.98 (leavers average 5.3 months after, stayers 12). The pipeline uses only months on or before the observation month (window of 3), and a test proves that wrecking every later month changes nothing.
2. **Duplicate payroll lines.** 15 lines repeat another line apart from the id (`PI-D...`). They are removed before summing.
3. **Negative net pay.** 8 payroll lines. Net pay is clipped at 0.

**Limit to state in your report:** only 383 of 2,383 rows (the real snapshot) have monthly history. The 2,000 simulated rows get blank monthly features, filled with one constant. Monthly features can only help on the real rows.
Join check: monthly 3-month attendance matches `attendance_rate_3m` (median gap 0.0014, correlation 0.83).

## New feature (think for yourself)
`raise_drought_ratio = months_since_last_raise / tenure_months`. Someone who waited 30 months for a raise after 3 years here is more at risk than someone who waited 30 months after 15 years.
Single-column ROC-AUC: 0.604 on all rows (raw months-since-raise 0.599), 0.632 on the real rows (raw 0.538). Share who left rises from 10.0% in the lowest quarter to 21.6% in the highest.
It is a modest gain, not a miracle. Task 3 decides whether it stays, using cross-validation.

## Why fit on training data only (3 lines)
1. The test rows stand in for people we have not met. If the median, mean or category list is learned from them, the model has peeked at the exam.
2. The leak is quiet: scores look a bit better, nothing crashes, and the gap shows only on truly new people.
3. In production the pipeline is fitted once on past people and then only transforms new ones, so training and test must follow the same rule.

## Completion checklist
- [x] No leaking column enters the pipeline (test + 3-row output)
- [x] Target column is never used as an input (test: passing it in by mistake changes nothing)
- [x] 3-row test passes (`reports/three_row_test_output.txt`)
- [x] Can explain "fit on training only" (above, plus demo in notebook section 6)

## Evidence for your report
- Pipeline code: `features.py` (paste the GitHub link after you push)
- Output of the 3-row test: `reports/three_row_test_output.txt`, `reports/pytest_output.txt`
