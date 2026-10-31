# Task 8: curl commands and real responses

Service started from the project folder with `uvicorn api.app.main:app --port 8000`. Every response below was produced by that running service (not by the test client). `result_id` of a single-row call and `scored_at` change on every call; everything else is the same each time.

## 1. Health: is the service up and which models are loaded

```
curl -s http://localhost:8000/v1/health
```

```json
{
  "status": "ok",
  "service": "cortexhr",
  "models": {
    "attendance": "iforest-rules-attendance-1.0",
    "payroll": "iforest-rules-payroll-1.0"
  },
  "max_batch_rows": 1000
}
```

## 2. Attendance month with no day at work (flagged)

```
curl -s -X POST http://localhost:8000/v1/anomaly/attendance -H "Content-Type: application/json" -d @api/examples/attendance_flagged.json
```

```json
{
  "result_id": "AN-9EAC40BB",
  "source_dataset": "attendance_monthly_features",
  "record_id": "AF-03170",
  "employee_id": "EMP-0356",
  "period": "2025-07-01",
  "anomaly_score": 0.996,
  "flagged": "Y",
  "reason_code": "NO_ATTENDANCE",
  "reason_text": "No day at work recorded for the whole month and approved leave does not explain it. Check the record with the manager.",
  "money_at_risk": null,
  "model_version": "iforest-rules-attendance-1.0",
  "scored_at": "2026-10-27 20:39:51"
}
```

## 3. Payslip where deductions are more than pay (flagged, with money at risk)

```
curl -s -X POST http://localhost:8000/v1/anomaly/payroll -H "Content-Type: application/json" -d @api/examples/payroll_negative_net.json
```

```json
{
  "result_id": "AN-C2713DC1",
  "source_dataset": "payroll_monthly_features",
  "record_id": "PI-005869",
  "employee_id": "EMP-0503",
  "period": "2026-06-01",
  "anomaly_score": 1.0,
  "flagged": "Y",
  "reason_code": "NEGATIVE_NET_PAY",
  "reason_text": "Deductions (Rs 6,88,445) are more than gross pay (Rs 5,14,201), so take-home is -Rs 1,74,244; about Rs 6,63,912 of the deductions look too high. Check the deductions before paying.",
  "money_at_risk": 663912.35,
  "model_version": "iforest-rules-payroll-1.0",
  "scored_at": "2026-10-27 20:39:51"
}
```

## 4. A clean payslip (not flagged)

```
curl -s -X POST http://localhost:8000/v1/anomaly/payroll -H "Content-Type: application/json" -d @api/examples/payroll_clean.json
```

```json
{
  "result_id": "AN-CE9712C2",
  "source_dataset": "payroll_monthly_features",
  "record_id": "ADHOC-P0001",
  "employee_id": "E00001",
  "period": "2026-01-01",
  "anomaly_score": 0.09,
  "flagged": "N",
  "reason_code": "NONE",
  "reason_text": "No anomaly found: nothing in this payslip breaks a rule or looks unusual",
  "money_at_risk": 0.0,
  "model_version": "iforest-rules-payroll-1.0",
  "scored_at": "2026-10-27 20:39:51"
}
```

## 5. Bad input: 422 naming each problem, no salary echoed back

```
curl -s -w "\nHTTP status: %{http_code}\n" -X POST http://localhost:8000/v1/anomaly/payroll -H "Content-Type: application/json" -d @api/examples/payroll_bad_input.json
```

```json
{
  "detail": "invalid input",
  "errors": [
    {
      "field": "payable_days",
      "problem": "Input should be greater than or equal to 0",
      "type": "greater_than_equal"
    },
    {
      "field": "gross_pay",
      "problem": "Input should be a valid number, unable to parse string as a number",
      "type": "float_parsing"
    },
    {
      "field": "net_pay",
      "problem": "Field required",
      "type": "missing"
    }
  ]
}
```

HTTP status: 422

## 6. Batch of 5 payslips (a duplicate pair, zero pay, overtime over the cap, one clean): ranked, flagged rows only

```
curl -s -X POST http://localhost:8000/v1/anomaly/payroll/batch -H "Content-Type: application/json" -d @api/examples/payroll_batch.json
```

```json
{
  "model_version": "iforest-rules-payroll-1.0",
  "rows_received": 5,
  "rows_flagged": 3,
  "results": [
    {
      "result_id": "AN-0001",
      "source_dataset": "payroll_monthly_features",
      "record_id": "PI-D00002",
      "employee_id": "EMP-0112",
      "period": "2025-10-01",
      "anomaly_score": 0.9,
      "flagged": "Y",
      "reason_code": "DUPLICATE_PAYMENT",
      "reason_text": "Paid twice for the same month: this payslip repeats payslip PI-002412, so Rs 2,72,123 went out a second time. Stop or recover the second payment.",
      "money_at_risk": 272123.47,
      "model_version": "iforest-rules-payroll-1.0",
      "scored_at": "2026-10-27 20:39:52"
    },
    {
      "result_id": "AN-0002",
      "source_dataset": "payroll_monthly_features",
      "record_id": "PI-005048",
      "employee_id": "EMP-0503",
      "period": "2026-04-01",
      "anomaly_score": 0.9,
      "flagged": "Y",
      "reason_code": "ZERO_PAY",
      "reason_text": "Gross pay is zero but the employee was due Rs 2,43,544 for 29 payable days, so that amount was not paid; also: total deductions are not the sum of the separate deductions. Check why pay is zero.",
      "money_at_risk": 243543.95,
      "model_version": "iforest-rules-payroll-1.0",
      "scored_at": "2026-10-27 20:39:52"
    },
    {
      "result_id": "AN-0003",
      "source_dataset": "payroll_monthly_features",
      "record_id": "PI-002209",
      "employee_id": "EMP-0464",
      "period": "2025-09-01",
      "anomaly_score": 0.9,
      "flagged": "Y",
      "reason_code": "OVERTIME_ABOVE_CAP",
      "reason_text": "99 paid overtime hours in the month is above the 50-hour monthly limit; about Rs 30,614 of the overtime pay is above what policy allows. Check the overtime approval.",
      "money_at_risk": 30614.37,
      "model_version": "iforest-rules-payroll-1.0",
      "scored_at": "2026-10-27 20:39:52"
    }
  ]
}
```
