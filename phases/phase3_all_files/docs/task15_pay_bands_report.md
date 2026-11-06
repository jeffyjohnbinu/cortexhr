# Task 15: Recommend fair pay bands

## Result
A recommender that turns a role's pay band, the pay-inflation index, years of experience and job level into a **range: recommended low, mid and high** annual fixed pay (INR), with a documented test for gaps between groups. It is advice for a manager, **not a number to apply**: the final offer stays with a manager and HR. Code: `pay_model.py`; notebook: `notebooks/15_pay_bands.ipynb`; saved model: `models/payband-v1/`; tests: `tests/test_pay_model.py`. Tasks 11 to 14 were not changed.

Headline numbers (5-fold out-of-fold, 2,934 hires, `reports/task15_model_comparison.csv`):

| Model | MAE (INR) | R2 | Typical error |
|---|---|---|---|
| Simple average by role (the task's baseline) | 115,413 | 0.9268 | 12.5% |
| Average by role, inflation-corrected (fairer baseline) | 55,170 | 0.9810 | 5.5% |
| **Linear on log pay (chosen)** | **53,473** | **0.9824** | **5.3%** |
| Gradient boosting (LightGBM) | 57,591 | 0.9790 | 5.8% |
| Linear + career gap (the bias-copy variant, not used) | 53,151 | 0.9825 | 5.3% |

- **R2 is high for every model because the role's band explains almost all of pay.** Read the typical error instead. The big win over the simple average is knowing the pay-inflation index, not the model: the paired MAE gain over the simple average is ₹61,940 (95% interval 57,842 to 65,651); over the inflation-corrected baseline it is real but small, ₹1,697 (905 to 2,513), about 3% of the error.
- **Gradient boosting is worse, not better**: ₹4,117 more error than linear (interval 2,873 to 5,363). Out of time (train on the 2,342 hires before 2025, test on the 592 hires of 2025 to 2026) the gap widens: linear MAE ₹61,445 (R2 0.9842), boosting ₹89,380 (R2 0.9598), simple average ₹206,503 (R2 0.8617), inflation-corrected average ₹64,154. Trees cannot extrapolate the rising index, which is why the linear model is kept (`reports/task15_out_of_time.csv`).
- **The band**: low is the mid minus 10.0%, high the mid plus 10.6% (10th and 90th percentile of how past offers fell around the mid, learned on training rows only). 80.1% of offers fall inside out of fold (folds from 78.4% to 81.9%) and 80.7% out of time; 9.9% fall below and 10.0% above (`task15_band_coverage.csv`). The recommended mid always sits inside the company band (company band: 20% below to 30% above the role mid-point), and 99.3% of past offers did too.
- **Fairness**: the recommended mid differs by 0.02 points of the role mid-point between men and women and 0.02 points between people with and without a career break (95% bootstrap intervals: -0.14 to +0.09 and -0.15 to +0.17). The variant that is allowed to see the career break copies the penalty: 1.99 points between break and no break, 3.10 points between breaks of a year or more and none. Details below.

## What the history contains
History is a record of past decisions, not of what people were worth. With career break and gender added only to **read** the data (`task15_history_bias_regression.csv`), after role band, index, experience and level:
- A career break goes with **2.0% lower pay** (95% interval 1.1% to 2.9%); about 0.15% per month of break, so about 1.8% for 12 months. Raw: people with a break of a year or more were offered 3.8 points less (against the role mid-point) than people with none; any break, 2.4 points.
- Men were offered **1.1% more** than women with the same band, index, experience and level (interval 0.5% to 1.7%). Raw: 1.4 points.
- A career break is **far more common among women**: 24.1% of women, 5.0% of men (11.7% of the 60 "Other"). The break therefore carries part of the gender gap, which is why leaving it out matters.

## Decisions I made (change them if you disagree)
| Decision | Why |
|---|---|
| Inputs: role band (2026 mid-point), pay-inflation index, years of experience, job level | They explain pay and are job-related. Coefficients (log pay): band 0.9998, index 1.0075 (pay moves one-for-one with both), experience +0.77% per year, job level -0.027 per level (the band already steps up with level) |
| `career_gap_months` left out | Carries the planted penalty (above) and is a stand-in for gender. A career break says nothing about what a role is worth |
| Department, work location, education, skills count, hire year left out | No effect once the role band is known (joint p-values 0.60, 0.74, 0.10; skills count p = 0.22, described in the data dictionary as noise); place and education can also stand in for personal background. Reasons in `pay_model.EXCLUDED` and `task15_feature_decisions.csv` |
| Gender and age never given to the model | They live only in the vault and are joined after prediction to read results |
| Linear model kept | Smaller error than boosting in cross-validation and out of time; easier to explain |
| Output is a range: 10th to 90th percentile around the mid | The task asks for a range; an 80% band says honestly how uncertain a single number would be |
| Groups under 100 people shown but not used for gaps | "Other" has 60 hires; its gap would be noise |
| Price of leaving the career break out | MAE rises by about ₹320 (53,151 to 53,473) |

## Gaps between groups (`group_gap`, `task15_fairness_gaps.csv`, `task15_fairness_groups.csv`)
Gap = largest difference in the group average, in points of the role mid-point (percentage points of share for the last column).

| Model | Attribute | Gap in past offers | Gap in recommended mid | Gap in share of past offers below the recommended low |
|---|---|---|---|---|
| Chosen | gender (women, men) | 1.38 | **0.02** | 4.57 |
| Chosen | career break (any, none) | 2.39 | **0.02** | 5.92 |
| Chosen | career break (none, under a year, a year or more) | 3.77 | **0.06** | 9.95 |
| Chosen | age band (under 25, 25 to 34, 35 to 44) | 1.50 | 1.69 | 0.99 |
| Bias-copy variant | career break (any, none) | 2.39 | 1.99 | 1.76 |
| Bias-copy variant | career break (three groups) | 3.77 | 3.10 | 3.14 |

- **What the table says.** The chosen model recommends almost the same to every gender and career-break group. The bias-copy variant would pass the history's penalty on.
- **Where history sits below the model.** Share of past offers below the recommended low: women 12.7% against men 8.1%; career break 15.1% against 9.1% without; a break of a year or more 19.1% against 9.1%. With a fair band about 10% would be below in every group. This shows where history paid less than the model now recommends; it is a reason for HR to look, not a verdict about any person (the band comes from the same history).
- **Age.** Age is not an input, but experience is, and experience rises with age (correlation above 0.5), so the recommended mid is 1.7 points higher for the 35 to 44 band than under 25. History has the same gap (1.5 points). Experience is job-related, so it stays; the gap is shown so it can be challenged.

## What I did not fix
- **The leftover gender gap in history** (about 1 point after the career-break effect) is still inside the labels the band is learned from. A gender-blind model cannot remove it, so the learned band is very slightly lower than it would be on clean data.
- **Existing pay.** Nothing here changes anybody's current pay. `task15_oof_recommendations.csv` shows where past offers sit against the recommended range, for HR to review; it is not a list of people to act on.
- **Experience as a stand-in for age** (above) and **hires before 2018**: only 87 of the 2,934 hires are from 2012 to 2017.

## Limits
1. **History is not truth.** The model reproduces what was offered, within about 5%. Offers had negotiation, performance and market factors that are not in the data (the unexplained spread is about 8% on the log scale).
2. **R2 flatters.** It is above 0.92 even for the simple average. Read the typical error and the gains over the fairer baseline (small).
3. **The band is not company policy.** It describes where past offers fell; the company band is wider (20% below to 30% above).
4. **The index drives time.** Recommendations for today use index 1.00 (April 2026); if the pay-inflation assumption (5.5% a year) is wrong, every recommendation is off by the same factor. The linear model extrapolates it; trees would not.
5. **Small groups.** 60 hires are "Other"; 385 had a career break (199 of a year or more). Group averages move by a few tenths of a point with a different sample.
6. **Fairness testing is a measurement, not a guarantee.** Equal averages do not mean equal treatment of every individual, and only gender, career break and age band were tested.
7. **A manager and HR decide.** The range is a starting point.

## Think for yourself
**If women in the data were paid less in the past, should the model copy that? What would I do?** No. Past pay records past decisions; a model trained on it repeats them at scale. What I did: kept gender and age out of the model entirely, also left out the career break (the input that carries the planted penalty and stands in for gender) and **measured** that this matters (the variant that sees it copies 2 to 3 points), kept only job-related inputs, and made the output a range for a person to read. What I did not do is repair history; I said so above. If a fairer recommendation fits history slightly worse (here about ₹320 of average error), the trade-off is for HR leadership to decide with these numbers in front of them, not for the model or the data team alone.

## Checklist
- [x] Compared with the simple baseline (MAE and R2 in the table; also against a fairer baseline)
- [x] Group gaps measured (gender, career break; age as an extra) and explained
- [x] Output is a range (low, mid, high), not one number
- [x] Limits written down

## Evidence for the Phase 3 report
`reports/task15_model_comparison.csv` (metrics table) and `reports/task15_fairness_gaps.csv` plus `reports/figures/task15_fairness.png` (gap table and chart). Extra: `task15_paired_gains.csv`, `task15_out_of_time.csv`, `task15_band_coverage.csv`, `task15_feature_decisions.csv`, `task15_history_bias_regression.csv`, `task15_fairness_groups.csv`, `task15_final_coefficients.csv`, `task15_oof_recommendations.csv` (frozen, with hash), `task15_example_recommendations.csv`, `task15_requirement_audit.csv`.

## You can now say
I built a pay model, tested it for hidden bias, and showed what the bias would have cost if I had let the model learn it.
