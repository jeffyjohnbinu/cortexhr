# Model Card: payband-v1   (Task 15)
**Purpose.** Give a manager a recommended **range** (low / mid / high annual fixed pay, INR) for a new offer, from the role's pay band, the pay-inflation index, years of experience and job level. **Not for:** setting anyone's pay automatically, judging an individual, changing existing pay, or any use that needs gender, age or a career break.

**Data.** `03_Data/csv/salary_training.csv`: 2,934 hires (2,200 historical, 734 master hires), 2012 to 2026, target `offered_annual_fixed` at hire. Inputs: log role band mid-point, log pay-inflation index, prior experience years, job level. Left out and why: `pay_model.EXCLUDED` (career break, department, location, education, skills count, hire year, band min/max). Gender and age are not in the table (vault, test only).

**Method.** Linear regression on log offered pay. Low and high = mid times exp of the 10th and 90th percentile of training residuals (-10.0%, +10.6%).

**Metrics** (5-fold out-of-fold; `reports/task15_model_comparison.csv`): MAE ₹53,473, R2 0.9824, typical error 5.3%; simple average by role: ₹115,413, 0.9268, 12.5%. Out of time (2025 to 2026): MAE ₹61,445, R2 0.9842. 80.1% of offers fall inside the band (80.7% out of time).

**Fairness** (`reports/task15_fairness_gaps.csv`): recommended mid differs by 0.02 points of the role mid-point between men and women and between people with and without a career break. Age band: 1.69 points (experience rises with age). History is not repaired: past offers to women and to people with a long career break fall below the recommended low more often (12.7% against 8.1%; 19.1% against 9.1%).

**Limits.** Learns from history within about 5%; the band describes past offers, not policy; leftover gender gap (about 1 point) remains in the labels; groups under 100 people are not read; trees would not extrapolate the index, which is why the model is linear. **A manager and HR decide.** Owner: (project owner to fill in). Full report: `docs/task15_pay_bands_report.md`.
