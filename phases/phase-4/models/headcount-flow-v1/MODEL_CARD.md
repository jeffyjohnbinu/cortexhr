# Model Card: headcount-flow-v1
**Purpose.** Forecast company and department headcount, monthly exits and the monthly attrition rate for the next 6 months, with an 80% range, so that HR and finance can plan hiring and budgets. **Not for:** decisions about individuals, or forecasts when a hiring freeze or drive is known (use the what-if tables and say so).

**Data.** `03_Data/csv/monthly_headcount_history.csv` (81 months, Jan 2020 to Sep 2026, company + 11 departments, checks in `reports/task16_data_checks.csv`) and `workforce_events.csv` (9 events). Trained through 2026-09. No personal data.

**Method.** Hires minus exits per department (D01 to D10), company = sum + Executive Office. Exit rate 1.24% a month (Poisson regression, last 36 months, freeze months left out). Hires per month: half the department's own average of its last 12 event-free months, half a company-wide hires-per-head rate (2.14% a month) times headcount. No seasonal term (tested, did not help out of sample). 80% range from past errors of the same method for the same horizon.

**Metrics.** Company headcount, 6 months ahead. Rolling backtest, 34 origins: MAE 6.5 (sample-file method 19.4, last value + 12-month change 7.4). Hold-out Apr to Sep 2026: MAE 6.5, best baseline 5.5 (not the best on the company total over these 6 months; best on departments). Out-of-sample coverage of the 80% ranges: departments 81%, company 86%.

**Fairness.** The model uses only counts of people per department and month. It has no person-level input and no protected attribute, so there is no fairness test; how the forecast is used (for example a freeze that falls on one department) still needs human judgement.

**Limits & risks.** Assumes no new hiring drive or freeze; Sep 2026 (17 hires, no event on file) shows surprises happen. 81 months only. Small departments give rough ranges. Event sizes are rough. History (441) and the Task 14 scoring file (430) disagree on headcount at 30 Sep 2026.

**Version & owner.** model_version `headcount-flow-v1`, artifact `model.json` (state, ranges, event effects, data hashes; forecasts can be rebuilt from it with `forecast.forecast_from_artifact`). Owner: (project owner to fill in).
