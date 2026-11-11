# Task 1 Summary: Audit of the Attrition Data

## 1. What Is One Row? What Is the Target?

One row represents one employee at a particular observation date. It contains information such as tenure, pay, raises, engagement, and attendance.

The target `left_within_12m` is 1 if the employee left within 12 months after the observation date and 0 otherwise.

The dataset contains 2,389 rows: 389 real snapshots dated 30 September 2025 and 2,000 simulated historical rows with IDs beginning with `HIST-`.

## 2. Class Imbalance

Only 349 of the 2,389 rows (14.6%) are leavers. The remaining 2,040 employees (85.4%) stayed.

A model that always predicts "will stay" would achieve 85.4% accuracy but fail to identify any leavers. Therefore, accuracy alone is not a useful measure of model performance for this problem.

The evaluation should use ROC-AUC, PR-AUC, recall, and performance within the top 10% of predicted risk.

## 3. Data Leakage and Evidence

The audit identified six leakage-related columns:

- `exit_date`
- `resignation_date`
- `exit_reason`
- `exit_interview_done`
- `fnf_settlement_amount`
- `voluntary_left_within_12m`

The first five contain information associated with events after an employee leaves. The final column is another outcome-related label and must not be used as a model input.

Single-column prediction checks reported ROC-AUC values between 0.96 and 1.00 for these leakage-related fields. The best ordinary feature, `last_engagement_score`, had a reported ROC-AUC of 0.61.

All 349 leavers have an `exit_date`, while none of the 2,040 stayers do. This demonstrates why post-outcome information could produce misleadingly strong model results.

These columns must be excluded from model inputs. The audit also identified `dept_attrition_rate_prior_12m`, `comp_ratio`, `months_since_last_raise`, and attendance-window features for consideration as candidate predictors.

## 4. Audit Findings

The audit table in `reports/audit_table.md` and `reports/audit_table.csv` contains 18 distinct data-quality findings, including:

- Post-outcome leakage and a duplicate target label
- Class imbalance and six duplicate rows
- Negative tenure and negative experience
- Salary inconsistencies
- Attendance and work-from-home values outside valid ranges
- Inconsistent location categories
- Missing and structurally missing values
- Extreme values and differences between real and simulated records
- Education-category inconsistencies and a data-dictionary mismatch

Each finding records the affected field or location, number of affected rows, proposed action, and severity.

The audit also identified three annual-pay records that were approximately ten times too high. A role-consistency check identified all three, while a simple fixed threshold caught only one. This highlights the importance of checking relationships between columns rather than relying only on fixed limits.

## 5. Validation and Remaining Checks

The audit table and summary have been prepared, and the findings are documented. However, the final comparison against both official `unlock_CX-01` files in `04_Validation_Vault` still needs to be verified.

The workbook sheets `answer_key_planted_dirt` and `answer_key_notes` were used for an initial comparison. They do not replace the required comparison against the two official validation-vault files.

The repository link must also be opened and tested before it can be marked as verified.

##

## 6. Evidence for the Final Report

- `reports/figures/class_balance.png`
- `reports/figures/leakage_auc.png`
- `reports/audit_table.md`
- `reports/audit_table.csv`
- `notebooks/01_data_audit.ipynb`

These files contain the audit findings, supporting visual evidence, and notebook work for review.
