# Task 7 summary: explain every flag

Notebook: `notebooks/07_explain_flags.ipynb`. Code: `anomaly_results.py` (`build_anomaly_results`, `explain_attendance`, `explain_payroll`, `REASONS`, `twenty_row_sample`, `readability_problems`). 15 tests in `tests/test_anomaly_results.py`. Task 8 serves these same functions.

## What I built
Every flag from Task 5 (238 attendance months) and Task 6 (230 payslips) gets a **reason code**, a **one-sentence reason** with that row's real numbers, a **money at risk** value (payroll only) and the official 12 columns of `sample_anomaly_results` (same names, same order; checked by a test). Output: `reports/task7_anomaly_results.csv` (468 rows).

- **Catalogue:** 21 reason codes in `REASONS` (`reports/task7_reason_catalogue.csv`), 15 of them occur in this data. A broken rule gives a specific sentence ("Net pay is Rs 5,82,645 but gross pay minus deductions is Rs 6,50,683: Rs 68,038 difference"). Rows found only by the model say what looks unusual in a clerk's words ("Possible issue, not confirmed: deductions are 27% of gross pay but most payslips show 5%; about Rs 2,21,659 more than usual (estimate)").
- **Money at risk** = amount paid minus what the rules or the usual pattern expect. Duplicate = net pay paid twice; over/under-paid gross = gap to days + overtime + bonus; negative net pay = deductions above the usual share of gross; overtime above cap = overtime pay above what policy allows (a lower bound); mismatches = size of the difference. Model-only amounts are estimates. Only the main reason's amount counts, so nothing is counted twice. Attendance rows have no amount (as in the official sample).
- **Totals:** payroll flags carry Rs 2.62 crore; the 78 rule-proven flags carry Rs 1.88 crore, the 152 model-only estimates Rs 0.74 crore.
- **Score:** model score scaled to 0..1; a broken rule scores at least 0.90.
- **Model version:** `iforest-rules-payroll-1.0` and `iforest-rules-attendance-1.0`.

## Ranking
Tier 1 = rule-proven, tier 2 = model only. Inside a tier, biggest money first (attendance rows have no money, so they follow the payroll rows by score). Ties: higher score, then older period, then record id.
Measured on the labels (real injected errors among the first K payroll flags):

| First K flags | Tiered (used) | Flat money order |
|---|---|---|
| 20 | 20 | 19 |
| 50 | 50 | 26 |
| 78 | 78 | 31 |
| 100 | 78 | 37 |

A flat list lets a guessed estimate outrank a proven error, so I deliberately did not use one (`tiered=False` gives it).

## Think for yourself: same reason, which first?
Bigger money first. Ties: higher score, then the older period (it waited longest), then record id so the order never changes.

## Is the money right? (checked against the amount that was really changed)
| Error type | Flags checked | Median error |
|---|---|---|
| WRONG_DECIMAL (10x gross) | 15 | 0% |
| ZERO_PAY | 5 | 0% |
| STALE_SALARY | 12 | 0% |
| NEGATIVE_NET | 8 | 1.4% (max 17%) |
| OVERTIME_SPIKE above cap | 8 | 39.6% (understates: lower bound) |

The 0% rows are exact because the dataset is synthetic. NEGATIVE_NET started at 86.6% and OVERTIME at 57.6% error; I changed both formulas after seeing that (version 2 in `reports/task7_freeze_history.txt`).

## Agreement with the official sample (measured after freezing)
Same-meaning codes agree: NEGATIVE_NET_PAY 8/8, ZERO_PAY 5/5, OVERTIME_ABOVE_CAP 8/8, NO_ATTENDANCE 15/15, LONG_UNPAID_ABSENCE 29/29, PATTERN_SHIFT 51/51, FULL_MONTH_LEAVE 35/35 (the sample calls these NO_ATTENDANCE), GROSS_ABOVE_EXPECTED 13/15. I name the kind of model-only flag (`DEDUCTIONS_UNUSUAL`, `TAKE_HOME_UNUSUAL`) where the sample says `STATISTICAL_OUTLIER`. Money for the same code can differ (e.g. negative net pay and overtime are defined differently); `reports/task7_official_agreement.csv` and the notebook show the ratios.

## Can a clerk read it?
**Automatic check** on all 468 sentences: no jargon words, no raw column names, none over 40 words (longest 34, median 21), none blank. Only a first filter.

**Friend's feedback** (`reports/task7_friend_feedback.csv`, 20 rows). The comments were **supplied by the developer as his friend's feedback and added exactly as given; Claude did not collect or verify them** (the pasted table was headed "Suggested feedback comment"; if they were drafted rather than spoken by the friend, say so in the report). The Y/N column was filled by reading each comment: all 20 say the sentence was understood. Four also ask for something: rows 1 and 5 want the sentence shorter, row 3 wants to know how the expected amount was calculated, row 176 wants to check the payslip itself. **The friend read the version-2 sentences**; the file keeps the exact text they read (`reason_text_friend_read`) next to the current text (`reason_text_now`).

**AI readers (not human, not independent: Claude wrote the sentences).** One read per wording version, each kept: v2 `reports/task7_reader_feedback_v2.csv` (18 of 20 understood), v3 `reports/task7_reader_feedback_v3.csv` (18 of 20; the two N were the work-from-home row and the late-arrivals row, because neither said why it was flagged), **v4 `reports/task7_reader_feedback.csv` (20 of 20 understood, with caveats written in the comments)**, plus `reports/task7_ai_cold_read.md` (the v2 list of stumbling points with a status block). Label all of these as AI in any report. Leftovers in v4: rows 3 to 6 are near-identical, rows 1 and 2 are still about 38 words (your friend found them long), "Check before paying" assumes the run is not paid yet, "what policy allows" does not state the policy rate.

**What version 3 changed (wording only, after the friend comments and the first AI read).**
- The money is in the sentence: "...so Rs 2,72,123 went out a second time", "about Rs 6,63,912 of the deductions look too high". (The AI read: row 7 showed Rs 6,63,912 in the money column beside a sentence about Rs 1,74,244.)
- Model-only guesses now start with "Possible issue, not confirmed:" and say "(estimate)"; a guess within a quarter of the usual value starts with "Weak flag, low priority:" (43 payslips, including the 99% against 95% row). Proven errors carry no such label.
- "also: net pay does not add up" became "also: net pay is not gross pay minus deductions", and the other "also" clauses say what to compare.
- The gross sentence shows how the expected amount is built ("pay for the days worked (Rs 1,97,044) + bonus (Rs 85,320) comes to Rs 2,82,364") and says "too much" or "too little".
- Overtime says "in the month ... monthly limit"; full-month leave says "usually fine; check the leave was approved".
- Flags, reason codes, scores, money and ranking are identical to v2 (a test compares every non-text column with the saved v2 copy). The new hash and the reason for the change are in `reports/task7_freeze_history.txt` (v3).

**Version 4 (wording only, after the AI read of v3).** Every sentence except weak flags and full-month leave ends with a next step ("Check before paying.", "Stop or recover the second payment."); the long-unpaid-absence and late-arrival sentences say where the flag starts and what is typical ("flagged from 10; 95% of months have 4 or fewer"); the work-from-home sentence says why it is wrong. 390 of 468 sentences changed again; longest sentence 39 words. Everything else identical (same guard test). Hash and reason: `task7_freeze_history.txt` (v4).

**Not done:** no person has read the version-3 or version-4 sentences. The friend's comments describe v2. Ask a person to read the 20 rows in `reports/task7_twenty_row_sample.csv` (always regenerated blank, with the current v3 text) if you want feedback on the final wording. The 20 rows still include six near-identical `GROSS_ABOVE_EXPECTED` rows; I kept the same 20 so the friend's comments stay attached to the same row ids.

## Disclosures
- Sample sheet read first for the format; my codes reuse its names only where my own rule or signal means the same thing.
- After comparing with the sample I gave full-month paid leave its own code and sentence (35 rows; they were `PATTERN_SHIFT` with a confusing "average hours is 0"). Both versions are in the freeze history.
- Labels opened only after freezing, for ranking and money checks. They are the official `unlock_CX-06` file (the workbook sheet used in the first run is identical, so nothing changed).
- Post-hoc rules R7 and R8 from Task 6 exist here as codes `OVERTIME_RATE_ABOVE_POLICY` and `PF_NOT_DEDUCTED` (`include_posthoc=True`) but are off in the reported table.
- Task 5 and 6 flags are unchanged (frozen-flag hashes still match). I only added a read-only `signals()` method to each detector.

## Completion checklist
- [x] Columns match the sample sheet
- [x] Every flag has a reason a clerk can read (automatic check; friend comments, as supplied, on the v2 wording; v3 not yet re-read by a person)
- [x] Flags are ranked by money at risk (in two tiers, see above)
- [x] 20-row test passes (`test_twenty_row_evidence_sample_covers_every_code`); reader feedback done by an AI (see above), a human read is still better
