# Model Card: payroll anomaly detector `iforest-rules-payroll-1.0`   (CX-20)
**Purpose** Flag payslips that a person should check before payment, with a reason code, a plain sentence and the money at risk in rupees. **Not for** changing, holding or recovering anyone's pay on its own: a flag asks a human to look. Not for other payroll rules or countries than the ones in this data.

**Data** `payroll_monthly_features`: 7,355 payslips, 2025-04 to 2026-09. Fitted with **no labels**. Only pay amounts, days and overtime are used; no personal attribute. Hidden labels (`unlock_CX-06`, 100 injected errors of 8 types) were used only to measure.

**Method** 12 ratio features (gross vs the person's own fixed gross, deduction ratio, net ratio, ...), IsolationForest (300 trees, 2.5% flagged) plus 6 rules (duplicate payment, net not above zero, gross / deductions / net do not add up, overtime policy). A row is flagged if the model or a rule fires. Validation: measured against hidden labels after the flags were frozen.

**Metrics** (re-run 2026-11-20; benchmark about 0.40 precision, 0.59 recall)

| | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|
| Model OR rules | 230 | 81 of 100 | 0.352 | 0.810 |
| Rules only | 78 | 78 of 100 | 1.000 | 0.780 |
| Model only (not a rule) | 152 | 3 of 100 | 0.020 | 0.030 |

Recall by type: double payment, negative net, role mismatch, stale salary, wrong decimal, zero pay all 1.00; overtime spike 0.67; missed deduction 0.07 (1 of 15). The readable rules do almost all the work; the model adds 3 finds at the cost of 149 false alarms.

**Explanations** 21 reason codes (`DUPLICATE_PAYMENT`, `NEGATIVE_NET_PAY`, `GROSS_ABOVE_EXPECTED`, `OVERTIME_ABOVE_CAP`, ...). Example, `NEGATIVE_NET_PAY`: "Deductions (Rs 6,88,445) are more than gross pay (Rs 5,14,201), so take-home is -Rs 1,74,244; about Rs 6,63,912 of the deductions look too high. Check the deductions before paying." Flags are ranked by money at risk.

**Fairness** No protected attribute is an input. Flag rates by group (share flagged): job level 2.1% to 7.1%, department 1.3% to 11.4%; senior levels have more pay components. A warning to look at, not proof of bias. Not tested by gender or age (not in the table).

**Limits & risks** A single payslip sent alone cannot be found to be a duplicate (needs the other payslip: use the batch endpoint). Misses a missing PF deduction. Money at risk is an estimate. Synthetic data with injected errors. Drift signs: share flagged far from 2.5%, new pay components, changed overtime policy.

**Version & owner** `iforest-rules-payroll-1.0`, exported 2026-11-01, card dated 2026-11-20. Owner: Jeffy John Binu
