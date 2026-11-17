# Task 16: headcount and exits forecast, with ranges and a backtest
Model `headcount-flow-v1`, trained on data through 2026-09, 6 months ahead (Oct 2026 to Mar 2027). Official output: `reports/task16_forecast.csv` (same columns as `sample_forecast`, 72 rows). Extra: `reports/task16_forecast_exits.csv` (expected exits per month). Every number below is read from the files in `reports/`.

## 1. What the history looks like (`reports/figures/task16_history.png`)
- **Trend.** Company headcount grew from 171 (Jan 2020) to 441 (Sep 2026). Net gain per year: 2020: +1, 2021: +31, 2022: +67, 2023: +66, 2024: +42, 2025: +20, 2026: +43 (2026 is 9 months). Growth peaked in 2022 and 2023, slowed in 2024 and 2025, and picked up again in 2026. End-of-year headcount 2020: 172, 2021: 203, 2022: 270, 2023: 336, 2024: 378, 2025: 398, 2026: 441.
- **Seasons.** Exits show no month-of-year pattern (likelihood-ratio test p = 0.34; counts behave like plain random Poisson counts, dispersion 0.98). Hires do (month-of-year pattern present, p = 0.001, event-free months only): the fitted month index is high (15% or more above average) in Jan, Feb, Jun and low (15% or more below) in Mar, Apr, May, Oct, Dec. The tuning table shows this pattern does not improve out-of-sample forecasts (section 3).
- **Unusual months** (`reports/task16_unusual_months.csv`): 26 company-month flags against the trailing 12-month median (the rule needs 12 months behind it, so 2020 cannot be flagged). Only 4 of them fall in a listed event; most high-hire months (for example Jun and Jul 2022, Sep 2023) have no event on file. The Apr to Jun 2020 freeze is clear in the department data: zero hires in all 30 department-months. **Sep 2026 has 17 hires (rank 2 of 81 months; the maximum is 18 in Jun 2022) and no event in `workforce_events`**, 9 of them in Engineering.
- Data checks (`reports/task16_data_checks.csv`): 10 of 10 pass: no gaps, headcount identity holds in every row, company = sum of departments, Executive Office is always 1 person. Not resolved: the history says 441 people at the end of Sep 2026, the attrition scoring file (Task 14) has 430 active employees at 30 Sep 2026.

## 2. Models
- **Baselines.** (a) `sample_baseline`: the method of the sample file, linear trend over 36 months plus half-strength seasonality; reproduced exactly (all 11 headcount series, maximum difference 0.0). (b) `seasonal_naive_drift`: "same as last year plus trend", last value plus last year's change over the same months. (c) `drift12`: last value plus the 12-month average change. (d) `naive`: last value. (e) `ets_damped`: exponential smoothing with damped trend (statsmodels).
- **Better model, `headcount-flow-v1`.** Hires minus exits for each department. Exits: one company-wide monthly rate (Poisson regression in statsmodels, last 36 months, hiring-freeze months left out) times headcount at the start of the month. Hires: half the department's own average of its last 12 event-free months, half a company-wide hires-per-head rate (Poisson regression) times headcount. Company = sum of departments + Executive Office, so numbers add up. No seasonal term (see section 3).

## 3. Settings were chosen on the earlier history only (`reports/task16_tuning_grid.csv`)
Eighteen settings were scored on 34 rolling origins up to Sep 2025; the last 6 months were not used. The chosen row: 12 event-free months, own weight 0.5, seasonal strength 0. The best row has seasonal strength 0 and the worst has 1, so the month-of-year pattern in hires is real in the data but not reliable enough to forecast with. Departments are scored relative to the `drift12` baseline (1.0), lower is better.

| event_free_months | own_weight | seasonal_strength | dept_relative_MAE | company_MAE | company_bias | chosen |
|---|---|---|---|---|---|---|
| 12 | 0.00 | 0.00 | 0.88 | 6.83 | -2.19 | False |
| 12 | 0.25 | 0.00 | 0.88 | 6.64 | -1.48 | False |
| 12 | 0.50 | 0.00 | 0.88 | 6.51 | -0.77 | True |
| 24 | 0.50 | 0.00 | 0.88 | 7.10 | -1.93 | False |
| 12 | 0.00 | 0.50 | 0.89 | 7.54 | -1.84 | False |
| 12 | 0.25 | 0.50 | 0.89 | 7.38 | -1.14 | False |

## 4. Events are handled, not ignored (`reports/task16_event_handling.csv`, `task16_event_effects.csv`)
| event_id | event_name | kind | handling | evidence |
|---|---|---|---|---|
| EV-01 | COVID-19 hiring freeze | freeze | Months left out of the exit-rate and hires-level windows. Size estimated for what-if scenarios. | hires 0 vs 12.0 expected (rate ratio 0.00, 95% interval 0.00 to 0.31) |
| EV-02 | Reduced increment cycle | other | Not modelled: no direct effect on hiring, and its effect on exits cannot be separated from ordinary noise. | exits per head in the event and 3 months after vs the 12 months before: ratio 1.61, p=0.20 (14 vs 24 exits) |
| EV-03 | Support scale-up for festive season | drive | That department's drive months are left out of its hires level (a one-off drive is not copied forward). Size estimated for scenarios. | all four drives together: hires 38 vs 16.3 expected (rate ratio 2.34, 95% interval 1.65 to 3.21) |
| EV-04 | Hybrid work policy introduced | other | Not modelled: no direct effect on hiring, and its effect on exits cannot be separated from ordinary noise. | exits per head in the event and 3 months after vs the 12 months before: ratio 0.76, p=0.45 (12 vs 41 exits) |
| EV-05 | Engineering hiring drive | drive | That department's drive months are left out of its hires level (a one-off drive is not copied forward). Size estimated for scenarios. | all four drives together: hires 38 vs 16.3 expected (rate ratio 2.34, 95% interval 1.65 to 3.21) |
| EV-06 | Sales expansion hiring drive | drive | That department's drive months are left out of its hires level (a one-off drive is not copied forward). Size estimated for scenarios. | all four drives together: hires 38 vs 16.3 expected (rate ratio 2.34, 95% interval 1.65 to 3.21) |
| EV-07 | Data & AI team build-out | drive | That department's drive months are left out of its hires level (a one-off drive is not copied forward). Size estimated for scenarios. | all four drives together: hires 38 vs 16.3 expected (rate ratio 2.34, 95% interval 1.65 to 3.21) |
| EV-08 | New 5-point appraisal framework | other | Not modelled: no direct effect on hiring, and its effect on exits cannot be separated from ordinary noise. | exits per head in the event and 3 months after vs the 12 months before: ratio 1.14, p=0.60 (22 vs 56 exits) |
| EV-09 | Performance bonus paid with April payroll | other | Not modelled: no direct effect on hiring, and its effect on exits cannot be separated from ordinary noise. | exits per head in the event and 3 months after vs the 12 months before: ratio 0.92, p=0.90 (20 vs 62 exits) |

No event is planned inside the forecast window, so the official forecast assumes none. Rough what-if sizes (company headcount; effect sizes come from only a few events, so treat as indicative):

| scenario | headcount_Dec_2026 | headcount_Mar_2027 | difference_Mar_2027_vs_official | exits_Oct_to_Mar |
|---|---|---|---|---|
| no event (official forecast) | 451.60 | 461.80 | 0.00 | 33.30 |
| hiring freeze Oct-Dec 2026, whole company | 424.90 | 436.10 | -25.70 | 31.90 |
| Engineering hiring drive Oct-Nov 2026 | 461.00 | 470.90 | 9.10 | 33.90 |

## 5. Backtest, part A: 34 rolling origins (company headcount, 6 months ahead; `reports/task16_backtest_rolling.csv`)
| model_description | MAE | RMSE | bias | MAPE_pct | dept_relative_MAE_vs_drift12 |
|---|---|---|---|---|---|
| headcount-flow-v1 (this model) | 6.51 | 8.25 | -0.77 | 1.86 | 0.88 |
| ETS damped trend (statsmodels) | 7.39 | 9.83 | -1.78 | 2.10 | 0.95 |
| last value + 12-month average change | 7.42 | 9.53 | -2.87 | 2.10 | 1.00 |
| same as last year plus trend | 9.18 | 11.71 | -4.12 | 2.57 | 1.14 |
| last value | 12.81 | 16.62 | 12.38 | 3.70 | 0.90 |
| sample file method (linear 36m + half seasonality) | 19.39 | 21.61 | -5.06 | 5.38 | 1.45 |

`headcount-flow-v1` has the lowest company error (6.5 people against 7.4 for the next best, ETS damped trend (statsmodels)) and the lowest department error (0.88 of the `drift12` error; plain `naive` is close at 0.90, so department differences are small). The sample-file method is the worst: its fitted line does not start from the latest headcount. These are the same origins the settings were chosen on, so part B is the fairer test.

## 6. Backtest, part B: hide the last 6 known months (Apr to Sep 2026; `reports/task16_holdout_summary.csv`, `reports/figures/task16_holdout.png`)
| model_description | MAE | RMSE | bias | MAPE_pct | dept_mean_abs_error |
|---|---|---|---|---|---|
| same as last year plus trend | 5.50 | 8.71 | 2.83 | 1.28 | 2.05 |
| last value + 12-month average change | 5.88 | 7.98 | 3.29 | 1.37 | 1.51 |
| headcount-flow-v1 (this model) | 6.49 | 8.73 | 4.09 | 1.51 | 1.25 |
| ETS damped trend (statsmodels) | 6.89 | 9.22 | 4.64 | 1.61 | 1.49 |
| sample file method (linear 36m + half seasonality) | 8.21 | 8.75 | -7.08 | 1.97 | 3.10 |
| last value | 12.67 | 16.84 | 12.33 | 2.94 | 1.57 |

Read this honestly: on the **company total** `headcount-flow-v1` (MAE 6.5) is **not** the best of these on 6 months: `seasonal_naive_drift` and `drift12` have lower MAE. The gap comes from one month, Sep 2026, when headcount jumped to 441 against a forecast of 422.0 (range 404.7 to 433.8); six numbers cannot separate these methods. On the **departments** `headcount-flow-v1` has the lowest mean absolute error (1.25 people per department-month). Against the sample-file method it is better on MAE for the company total (6.5 against 8.2); RMSE is level (8.73 against 8.75); on departments it is clearly better.

## 7. The 80% ranges
They are the 10th and 90th percentile of past errors of this same method, for the same number of months ahead, using only errors already known at the time (`reports/task16_interval_quantiles.csv`). Out-of-sample check, origins Jun 2024 to Aug 2026 (`reports/task16_interval_coverage.csv`), target 80%:

| group | coverage | mean_width | n |
|---|---|---|---|
| attrition_rate_pct / ALL | 0.82 | 1.64 | 147 |
| exits / ALL | 0.80 | 5.44 | 147 |
| headcount_end / ALL | 0.86 | 21.08 | 147 |
| headcount_end / dept | 0.81 | 5.71 | 1470 |

The company range is a little wide (86% against the 80% target); the other three are close to 80%.

In the hold-out the company range held the real value in 5 of 6 months (Sep 2026 fell outside) and the department ranges in 100% of department-months.

## 8. The forecast (`reports/figures/task16_forecast.png`, `task16_forecast_departments.png`)
| forecast_month | forecast_value | lower_80 | upper_80 | relative_half_width_pct |
|---|---|---|---|---|
| 2026-10 | 444.60 | 439.10 | 450.10 | 1.24 |
| 2026-11 | 448.10 | 441.60 | 456.30 | 1.64 |
| 2026-12 | 451.60 | 442.20 | 462.40 | 2.24 |
| 2027-01 | 455.10 | 444.30 | 466.90 | 2.48 |
| 2027-02 | 458.50 | 446.60 | 471.00 | 2.66 |
| 2027-03 | 461.80 | 447.30 | 474.30 | 2.92 |

Monthly attrition rate: 1.24% a month in every month (range 0.45% to 2.03%), because exits show no seasonal pattern. The sample file has 1.02, 1.01, 1.66, 0.92, 1.23, 1.84. Expected exits are about 5.6 a month (`task16_forecast_exits.csv`). The forecast reaches 461.8 in Mar 2027; the sample file says 439.8, because its line starts from below the real Sep 2026 headcount.

## 9. Which month would I trust least?
**Mar 2027**: it is 6 months out, so its range is the widest (about plus or minus 2.9% of the forecast). Two more reasons for care with Jan 2027 and Feb 2027: a hiring drive started in January in both 2024 and 2025, and the model deliberately ignores the January hiring peak because seasonality did not help in testing; and Sep 2026 showed that hiring surges can arrive with no event on file. In the past the largest one-month errors fell in Feb (mean absolute error 9.1 people).

## 10. Limits
- Headcount is conditional on **no new hiring drive or freeze**; hiring is a management decision, the biggest source of error, and the range includes only the surprises of the past.
- Only 45 monthly origins and 81 months of history; the departments are small (7 to 160 people), so department ranges are rough.
- The settings were chosen on the earlier part of the history; the hold-out is only 6 months.
- Event sizes in `task16_event_effects.csv` rest on 3 to 4 events each and apply to what-if tables only.
- 441 against 430 people (history against the Task 14 scoring file) is unexplained.
