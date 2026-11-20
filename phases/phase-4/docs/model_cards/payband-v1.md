# Model Card: payband-v1   (CX-20)
**Purpose** Give a manager a recommended **range** (low / mid / high annual fixed pay, INR) for a new offer, from the role's pay band, the pay-inflation index, years of experience and job level. **Not for** setting anyone's pay automatically, changing existing pay, judging a person, or any use that needs gender, age or a career break. A manager and HR decide.

**Data** `salary_training`: 2,934 hires (2,200 historical, 734 master), 2012 to 2026, target `offered_annual_fixed`. Inputs: log role band mid-point, log pay-inflation index, prior experience years, job level. Left out and why (`models/payband-v1/metadata.json`): career break (a planted pay penalty, a stand-in for gender), department, location, education, skills count, hire year, band min/max. Gender and age are not in the table; `04_Validation_Vault` holds them for testing only.

**Method** Linear regression on log offered pay. Low and high = mid times exp of the 10th and 90th percentile of training residuals (-10.0% and +10.6%, log offsets -0.105 and +0.101). Gradient boosting was tried: worse, and it cannot extrapolate the index. Validation: KFold(5, shuffle, 42), plus out of time (2025 to 2026).

**Metrics** (5-fold out of fold; re-run 2026-11-20 reads the stored result)

| | MAE (INR) | R2 | Typical error |
|---|---|---|---|
| **payband-v1** | 53,473 | 0.9824 | 5.3% |
| Simple average by role | 115,413 | 0.9268 | 12.5% |

Out of time (2025 to 2026): MAE 61,445, R2 0.9842. Against a fairer inflation-corrected average the gain is real but small (INR 1,697). 80.1% of past offers fall inside the band. Worked example: band mid 500,000, market index 0.6533, 1.3 years experience, job level 1 gives low 293,000, mid 326,000, high 360,000.

**Explanations** Four inputs only; a manager can reproduce the mid by hand from the coefficients. The output is a range, never one number.

**Fairness** Tested on all 2,934 hires each week (`monitor.py`): the recommended mid, as a share of the role mid-point, is Female 0.9891, Male 0.9889, Other 0.9883 (gender gap 0.000242 as a proportion of band mid-point, about 0.024 percentage points); no career break 0.9889, 1 to 9 months 0.9893, 12 months or more 0.9889 (career-break gap 0.000441 as a proportion, about 0.044 percentage points). Status OK. Age band gap 1.69 points (experience rises with age). **History is not repaired:** past offers to women and to people with long breaks fall below the recommended low more often (12.7% vs 8.1%; 19.1% vs 9.1%), because the labels carry about a 1-point gender gap and a 2% career-break penalty. The model does not copy it, but it does not fix it either.

**Limits & risks** Learns past offers within about 5%; the band describes the past, not policy. Groups under 100 people are not read. Needs the role's 2026 band and a current index; a stale index gives a stale answer. Drift signs: market index outside its range, a group gap above 0.5 points (WATCH) or 2 points (ALERT).

**Version & owner** `payband-v1` (Task 15), card dated 2026-11-20 (supersedes `models/payband-v1/MODEL_CARD.md`). Owner: Jeffy John Binu
