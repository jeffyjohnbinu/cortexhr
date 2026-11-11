# Task 13: attrition model v2 (LightGBM), report

Code: `attrition_model.py`, `features.py` (your Task 2 pipeline, unchanged). Notebook: `notebooks/13_attrition_v2.ipynb`. Evidence: `reports/task13_*`. Model: `models/attrition-v2/` (`model.joblib`, `metadata.json`, `MODEL_CARD.md`). Tests: `tests/test_attrition_model.py`.

## In one paragraph
I could **not prove a gain** from gradient boosting. LightGBM reaches about 0.72 ROC-AUC and the reproduced logistic regression 0.71. Over 25 paired folds the difference is +0.004 (95% interval -0.020 to +0.028), smaller than the fold-to-fold noise, and on the snapshot-type rows that look like the people to be scored in Task 14 the boosted model is nominally worse than logistic regression. The monthly attendance and payroll features add nothing and are excluded. The model is saved as **`attrition-v2`** (the programme needs it for Task 14) with these findings in its metadata and card.

## Original benchmark against reproduced results
The *original* numbers are the benchmark sheet. *Reproduced* means run here on `features.py` and the folds `StratifiedKFold(5, shuffle=True, random_state=42)`. **The seed is provisional**: the kit's starter notebook says 42, but I do not have your filled Task 3 notebook, so I cannot confirm your Task 3 used 42. The monthly ablation and the gain test use five different fold shuffles (seeds 42 to 46) and do not depend on that choice.

| Source | Model | ROC-AUC (mean ± sd over folds) | PR-AUC | High-band lift |
|---|---|---|---|---|
| ORIGINAL benchmark sheet | Logistic regression, balanced | 0.713 ± 0.010 | 0.332 | not in sheet |
| ORIGINAL benchmark sheet | Decision tree, depth 4 | 0.650 ± 0.019 | 0.256 | not in sheet |
| ORIGINAL benchmark sheet | Random forest, 300 trees | 0.715 ± 0.018 | 0.336 | not in sheet |
| REPRODUCED | Dummy (prior) | 0.500 | 0.146 | 1.06 |
| REPRODUCED | Logistic regression, balanced | 0.709 ± 0.008 | 0.318 | 2.55 |
| REPRODUCED | Decision tree, depth 4 | 0.648 ± 0.027 | 0.252 | 2.50 |
| REPRODUCED | Random forest, 300 trees | 0.712 ± 0.036 | 0.309 | 2.38 |
| v2 candidate | LightGBM, a-priori default, no tuning | 0.719 ± 0.022 | 0.339 | 2.64 |
| v2 candidate | LightGBM, tuned, rule-chosen parameters (optimistic: chosen on these folds) | 0.720 ± 0.025 | 0.341 | 2.67 |
| v2 candidate | **LightGBM, tuned inside each fold (nested, honest)** | **0.716 ± 0.027** | 0.342 | 2.61 |

Reproduced logistic regression, tree and forest are within 0.004 of the sheet; I do not know the sheet's exact settings. "High-band lift" is the leaver rate in the top 10% of scores divided by the base rate (14.6%). Source: `reports/task13_comparison.csv`.

## Is the gain real?
Rule written before the numbers: real only if the gain is at least 0.010 ROC-AUC and the 95% interval (Nadeau-Bengio corrected resampled t-test over 5 x 5 paired folds) is above 0.
- LightGBM default minus logistic regression: **+0.004 ROC-AUC, interval -0.020 to +0.028, p = 0.73**; PR-AUC +0.010, interval -0.037 to +0.056. **Not real by the rule.** Not proven to be zero either: with 349 leavers any gain is smaller than about 0.03.
- On the Task 3 folds alone the paired gains are +0.009 (default) and +0.006 (nested tuned), but they swing from fold to fold (-0.031 to +0.050); that split favours LightGBM more than the average split does.
- On the 383 snapshot rows, out of fold: logistic regression 0.709, nested LightGBM 0.676 (difference -0.033, bootstrap interval -0.091 to +0.026). Training on the 2,000 historical rows only and scoring the 383 snapshot rows: LightGBM 0.628, logistic regression 0.696.
- Why so little: the ceiling on this data looks like 0.72 (the benchmark random forest also reaches 0.715); logistic regression already captures the additive effects; 349 leavers leave little interaction signal for a boosted model.
- Sanity: no model above 0.9, shuffled labels give 0.50, no leak-like column.

## Monthly attendance and payroll features: excluded
Rule: keep only if they add at least 0.010 ROC-AUC with an interval above 0. Result over 25 paired folds: logistic regression -0.003 (interval -0.012 to +0.005), LightGBM +0.001 (-0.007 to +0.009). **Excluded from the primary model.** They exist for only 383 of 2,383 training rows (16%, the snapshot of 2025-09-30); the 2,000 historical rows get the median. On those 383 rows the models are slightly worse with them (logistic 0.709 to 0.689, LightGBM 0.692 to 0.675). At scoring all 430 rows would have monthly values, which would not match training. (`reports/task13_monthly_ablation.csv`, `task13_monthly_subset_check.csv`)

## Tuning log
24 candidates (the default plus 23 seeded random draws): `reports/task13_tuning_log.csv`. Mean ROC-AUC 0.710 to 0.726 (median 0.719, sd 0.004); 19 of 24 within 0.01 of the best; one standard error is 0.011. The rule (simplest candidate within one standard error of the best) picked **100 trees, learning rate 0.05, 4 leaves, minimum leaf size 40, subsample 0.9, column sample 0.8, L2 20** (0.720). Nested CV (choice made inside each outer fold): 0.716 ± 0.027, PR-AUC 0.342; three outer folds chose one configuration, two a variant that differs only in L2 (`reports/task13_nested_selection.csv`).

## Calibration
| | Brier | ECE | Slope | Mean predicted (base rate 14.7%) |
|---|---|---|---|---|
| Logistic regression, balanced | 0.209 | 0.277 | 0.71 | 42.4% |
| Logistic regression, no class weights | 0.116 | 0.035 | 0.76 | 14.6% |
| LightGBM v2, raw (nested) | 0.1143 | 0.0202 | 1.19 | 14.4% |
| LightGBM v2 + sigmoid (nested) | **0.1140** | **0.0128** | 1.04 | 14.5% |
| LightGBM v2 + isotonic (nested) | 0.1142 | 0.0146 | 0.89 | 14.6% |

The balanced logistic regression is a ranking score, not a probability. LightGBM raw is already close (slightly under-confident); the rule (lower ECE and no worse Brier) chose the **sigmoid** calibrator, learned on out-of-fold scores. The gain is small and the ranking does not change (ROC-AUC 0.7143 to 0.7147); every decile of the calibrated prediction is within 0.03 of the observed rate. (`reports/task13_calibration.csv`, `task13_reliability_table.csv`, `reports/figures/task13_calibration.png`)

## The 333 employees in both the training data and the scoring file
**Facts** (`reports/task13_scoring_overlap.csv`): 333 of the 430 scoring employees (77%) have a training row; each has exactly one, observed on **2025-09-30** (source `master_employee_snapshot`), and **all 333 have `left_within_12m = 0`**. The scoring file (2026-09-30) lists people still employed, so the overlap is the same people one year later; no employee has the same observation date in both files. The 383 snapshot rows split exactly into 333 stayers (in the scoring file) and 50 leavers (not in it). The other 97 scoring employees have no training row.

**Concerns:** (1) the model has seen each of the 333 a year earlier labelled "stayed"; (2) those 333 rows are the only snapshot-type stayers, and the snapshot rows are a different population from the 2,000 historical rows (the model-ready features tell them apart with AUC 0.999; months since last raise averages 5.1 for snapshot rows, 12.1 for historical rows and 5.0 for the scoring file).

**Sensitivity** (`reports/task13_overlap_sensitivity.csv`, 430 employees re-scored by models trained on different rows):

| Training set | Mean score, the 333 | Mean score, the 97 | Spearman with v2 | High-band people (of 43) in both |
|---|---|---|---|---|
| v2: all 2,383 rows | 0.103 | 0.145 | 1.00 | 43 |
| control: drop 333 random rows (10 runs) | 0.104 | 0.150 | 0.97 | 34.7 |
| control: drop 333 random historical stayers (10 runs) | 0.116 | 0.167 | 0.985 | 37.5 |
| train on the 2,000 historical rows only (no snapshot row at all) | 0.095 | 0.146 | 0.92 | 28 |
| drop exactly the 333 overlapping rows | 0.221 | 0.311 | 0.65 | 23 |

Reading it: a model that has never seen any snapshot row still scores the 333 lower than the 97 and ranks the 430 much like v2 (Spearman 0.92), so **memorising the overlap is not what makes the 333 look safer**: the 97 are recent hires (tenure 4.7 against 54 months) with lower engagement (3.30 against 3.54) and pay ratio (0.97 against 1.02). Dropping exactly the 333 is not a usable test: it leaves 50 snapshot rows that are all leavers, so the model learns "snapshot-like means leaves" and raises every score (an artefact of the data structure). Even random changes to the training set move about 8 of the 43 High-band people.
**For Task 14:** report the overlap next to the scores; do not read a gap between the 333 and the 97 as a finding about people; treat High-band membership near the edge as uncertain. A cleaner design needs snapshot-type stayers from outside the scoring file, which this data does not contain.

## Think for yourself: would I ship a slightly better but much harder to explain model?
Not on accuracy grounds, and here v2 is not even clearly better: no detectable gain, a nominal loss on the snapshot-type rows, a lift edge (2.6 against 2.55) that is within noise. What v2 offers is probabilities that are close to honest after a small calibration and tree-based explanations (SHAP) for Task 14. Against that it is harder to explain, has more ways to overfit with 349 leavers, and HR will act on its ranking. My rule: a complex model has to buy a gain that is bigger than its noise and that the people accountable can still question; otherwise ship the simpler one. By that rule logistic regression is the safer primary model; v2 stays as the calibrated, explainable scorer the programme asks for in Task 14; the choice belongs to HR and data governance, not to the accuracy table.

## Limits
- Only 349 leavers: every comparison has wide intervals.
- The data mixes two populations (snapshot and historical rows); the scoring population resembles the smaller one.
- The fold seed is provisional (not verified against Task 3); your own Task 3 numbers were not available, so "reproduced" means a rerun of your pipeline, not your Task 3 results.
- No fairness test of this attrition model has been done yet; the protected attributes for it are in `04_Validation_Vault/protected_attributes.csv`.
- A score supports a human conversation; it is never a decision about a person.
