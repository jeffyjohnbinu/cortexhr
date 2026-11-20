# Model Card: headcount-flow-v1   (CX-20)
**Purpose** Forecast company and department headcount, monthly exits and the monthly attrition rate for the next 6 months with an 80% range, so HR and finance can plan hiring and budgets. **Not for** decisions about individuals, or for a period when a hiring freeze or drive is known (use the what-if tables and say so).

**Data** `monthly_headcount_history` (81 months, Jan 2020 to Sep 2026, company plus 11 departments) and `workforce_events` (9 events). Trained through 2026-09. No personal data.

**Method** Hires minus exits per department. Exit rate 1.24% a month (Poisson regression, last 36 months, freeze months left out). Hires: half the department's own average of its last 12 event-free months, half a company-wide hires-per-head rate (2.14% a month) times headcount. Company = sum of departments. No seasonal term (tested; using it made forecasts worse out of sample). 80% range from the past errors of the same method for the same horizon. Event months are handled, not ignored (`reports/task16_event_handling.csv`).

**Metrics** (company headcount, 6 months ahead; re-run 2026-11-20)

| Method | Rolling backtest, 34 origins (MAE, people) | Hold-out Apr to Sep 2026 (MAE) |
|---|---|---|
| **headcount-flow-v1** | **6.51** | 6.49 |
| ETS damped | 7.39 | 6.89 |
| Last value + 12-month change | 7.42 | 5.88 |
| Same as last year plus trend | 9.18 | 5.50 |
| Sample file method | 19.39 | 8.21 |

Best in the rolling backtest and on departments; **not the best** on the company total in the hold-out (one month, Sep 2026 with 17 hires and no event on file, explains the gap). 80% ranges in the hold-out: company 83% (5 of 6 months), departments 100%; out of sample over time 81% departments, 86% company. Forecast Oct 2026 to Mar 2027: company 444.6 rising to 461.8 (80% range 447.3 to 474.3). The output has the same 10 columns and 72 rows as `sample_forecast`.

**Explanations** Three parts a person can follow: exit rate, hires rate, events. A what-if (`/v1/forecast/scenario`) shows the effect of a hiring freeze or drive.

**Fairness** Only counts of people per department and month; no person-level input or protected attribute, so no fairness test applies. How the forecast is used (for example a freeze that falls on one department) still needs human judgement.

**Limits & risks** Assumes no new freeze or drive. 81 months only; small departments give rough ranges; event sizes are rough. History says 441 people at 30 Sep 2026, the attrition scoring file has 430: unresolved. Drift signs: actual headcount outside the 80% range two months running, a new event, a change in hiring policy.

**Version & owner** `headcount-flow-v1`, `models/headcount-flow-v1/model.json` (forecasts can be rebuilt with `forecast.forecast_from_artifact`), card dated 2026-11-20 (supersedes `models/headcount-flow-v1/MODEL_CARD.md`). Owner: Jeffy John Binu
