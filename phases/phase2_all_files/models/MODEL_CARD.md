# Model Card: CortexHR anomaly detectors, attendance and payroll   (CX-20)

**Purpose** Flag attendance months and payslips that a person should check, with a reason code, a plain sentence and (payroll) the money at risk. **Not for** deciding anything about a person on its own (pay, discipline, hiring): a flag only asks a human to look. Not for any other country, pay system or payroll rules than the ones in this data.

**Data** `attendance_monthly_features` (7,339 employee-months) and `payroll_monthly_features` (7,355 payslips), months 2025-04 to 2026-09. Fitted with no labels. No names, gender, age, religion or other protected columns are used. Payroll uses pay amounts, days and overtime; attendance uses day counts and hours.

**Method** Attendance: 11 ratio features, IsolationForest (300 trees, 3% flagged) plus 2 rules (R1 zero attendance month, R2 days do not add up). Payroll: 12 ratio features, IsolationForest (300 trees, 2.5% flagged) plus 6 rules (duplicate payment, net not above zero, gross / deductions / net do not add up, overtime policy). A row is flagged if the model or any rule fires. Validation: measured against hidden injected-error labels after the flags were frozen; labels never used for fitting.

**Metrics** (hidden labels, `04_Validation_Vault`)

| Detector | Flagged | Precision | Recall |
|---|---|---|---|
| Attendance, model OR rules | 238 | 0.378 | 0.600 |
| Payroll, model OR rules | 230 | 0.352 | 0.810 |
| Payroll, rules only | 78 | 1.000 | 0.780 |

Payroll rules alone are always right but find 78% of the injected errors; the model adds a few more at the price of many false alarms. Weak spots: missed PF deduction (1 of 15 found) and moderate overtime spikes (10 of 15). This is a synthetic dataset with injected errors; real payroll will behave differently.

**Explanations** Every flag carries a reason code and a sentence with that row's own numbers. Example, `NEGATIVE_NET_PAY`: "Deductions (Rs 6,88,445) are more than gross pay (Rs 5,14,201), so take-home is -Rs 1,74,244; about Rs 6,63,912 of the deductions look too high. Check the deductions before paying.". Codes and the way money is worked out: `models/reason_catalogue.json`.

**Fairness** No protected attributes are used, but flag rates were checked by group (share of rows flagged): attendance by job level 2.3% to 3.9%, by department 1.3% to 7.7%; payroll by job level 2.1% to 7.1%, by department 1.3% to 11.4%. Differences are expected in part (more pay components at senior levels). They are a warning to look at, not proof of bias, and no correction was made.

**Limits & risks** A single payslip sent alone cannot be found to be a duplicate (that needs the other payslip; use the batch endpoint). Flags found only by the model are right far less often (payroll 3 of 152, attendance 31 of 141 in the measurement); treat them as a second pass after the rule-proven flags. Drift signs to watch: share of rows flagged moving far from 2.5 to 3%, many new pay components, a change in the working-day calendar. Refit with `python export_models.py` after such a change.

**Chatbot intent classifier (`tfidf-lr-intent-1.0`, Task 9).** Understands 33 HR intents from a message: cleaning and one-edit typo repair, word and character TF-IDF, logistic regression. Below a confidence of 0.60 it does not guess: it says it is not sure and gives the HR contact. Measured on the 132-message test set (never used for choices): accuracy of the best guess 80.3%; with the fallback it answers 77 of 132 and 94.8% of those answers are right (4 confident wrong answers, 33 right answers declined). Cross-validation on the training messages looks far better (about 99%) only because they are near-copies of each other. Limits: trained on 858 templated English messages; unseen phrasings are often missed; it answers only HR policy questions and never looks up a person's own data (Task 10).

**Version & owner** attendance `iforest-rules-attendance-1.0`, payroll `iforest-rules-payroll-1.0`. Exported 2026-11-01. Owner: <your name>
