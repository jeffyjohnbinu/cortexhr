# Task 3 summary: honest baselines

Notebook: `notebooks/02_baselines.ipynb` (named as in the task sheet; the Task 2 walkthrough is `02_feature_pipeline.ipynb`).

## Setup
- X = raw rows through the Task 2 pipeline, y = `left_within_12m`. The pipeline sits inside every model, so imputers, scalers and categories are fitted on the training part of each fold only.
- Stratified 5-fold, `random_state=42`, shuffled. The fold list is built once and passed to every model (about 70 leavers in every test fold).
- `cross_val_predict(..., method="predict_proba")` gives every row an out-of-fold score. Saved to `reports/task3_oof_probabilities.csv` for Task 4.

## Results (5-fold CV, mean)
| Model | ROC-AUC | PR-AUC | Precision | Recall | Accuracy | Benchmark ROC-AUC |
|---|---|---|---|---|---|---|
| Dummy (always stays) | 0.500 | 0.146 | 0.000 | 0.000 | 0.854 | 0.500 |
| Logistic regression, balanced | 0.707 (sd 0.009) | 0.316 | 0.254 | 0.619 | 0.678 | 0.713 |
| Decision tree, depth 4, balanced | 0.648 (sd 0.025) | 0.253 | 0.241 | 0.498 | 0.695 | 0.650 |
| Decision tree, no depth limit | 0.557 (sd 0.034) | 0.172 | 0.232 | 0.263 | 0.765 | not in sheet |

## Dummy result, explained
Always "will stay": right for 85.4% of rows, finds none of the leavers, ROC-AUC exactly 0.5 because everyone gets the same score. It is the floor.

## 5-sentence note
1. My Dummy matches the benchmark exactly, as expected because it ignores the features.
2. My logistic regression is slightly below the benchmark on every score: ROC-AUC 0.707 versus 0.713, PR-AUC 0.316 versus 0.332, recall 0.619 versus 0.630, precision 0.254 versus 0.260.
3. A gap of 0.006 ROC-AUC is smaller than the fold-to-fold spread (sd 0.009), so it is noise from different folds and a different feature set, not a real difference.
4. The depth-4 tree also lands on the benchmark (0.648 versus 0.650) and sits clearly below logistic regression, as a small tree should.
5. No honest score is near 0.9 and the task sheet says about 0.71 is right, so the gap is believable and nothing suggests leakage.

## Think for yourself: why a tree looks excellent on its training data
A tree with no depth limit keeps splitting until it has memorised the training rows, noise included: ROC-AUC 1.000 on the rows it was trained on, 0.557 on rows it never saw (`reports/figures/task3_tree_overfit.png`).
Depth sweep on unseen rows: depth 1 = 0.588, 2 = 0.643, 3 = 0.688, 4 = 0.648, 6 = 0.628, 12 = 0.572. The gap between "own rows" and "unseen rows" grows with depth, so cross-validation, not training score, is the number to trust.
Side finding for later: depth 3 beat the benchmark depth 4 on unseen rows in my run, but the difference is within fold noise.

## Tripwire shown in the notebook
Adding one leaking column (is `exit_reason` filled in?) lifts the logistic regression to ROC-AUC 1.000, like the "LEAKY" row in the benchmark sheet. A score above 0.9 means: go back and look for leakage. No honest model here passes 0.71.

## Completion checklist
- [x] Logistic regression near the benchmark (0.707 versus 0.713)
- [x] Can explain the Dummy result
- [x] No score above 0.9 (a leaky model is shown only as a demonstration)
- [x] Same folds used for every model

## Evidence for your report
- Comparison table: `reports/task3_benchmark_comparison.csv` and the table above; chart `reports/figures/task3_baselines_vs_benchmark.png`
- Your 5-sentence note: above (also in the notebook)
