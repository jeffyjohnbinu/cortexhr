# Task 7: AI cold read of the 20 sample rows

> **Status after version 3 (wording only).** This cold read was about the version-2 sentences. Of the 9 points: fixed, 2 (sum shown), 3 ("also" says what to compare), 4 (weak flags are labeled), 7 (money inside the sentence). Partly, 5 (guesses now say "possible issue" but still do not say what to check). Not fixed, 1 (the 20 rows still include six near-identical rows; kept so the friend's comments stay attached to the same ids), 6 (no "what to do next" verb), 8 (attendance has no money, as in the official sample), 9 (the work-from-home sentence still does not say why it is wrong). **Version 4 then fixed 6 (no "what to do next") and 9 (the work-from-home sentence now says why it is wrong).** Fresh reads: v3 `task7_reader_feedback_v3.csv` (18 of 20), v4 `task7_reader_feedback.csv` (20 of 20).

**This is feedback from an AI (Claude), not from a human reader. It is NOT the friend feedback required for the report and must not be presented as that.** It only points out sentences a clerk may stumble on, so they can be fixed before a real person reads them.

## What reads well
- Row 8 (duplicate payment) names the other payslip, so a clerk knows where to look.
- Rows 12, 14, 17, 20 are short and say one thing.
- Row 7 (deductions more than pay, take-home -Rs 1,74,244) is clear.

## Where a clerk may get stuck
1. **Rows 1 to 6 are the same sentence six times.** The 20-row sample has only 15 different codes, and the top-ranked leftovers are all huge `GROSS_ABOVE_EXPECTED` rows. A reader learns nothing from rows 2 to 6. Fix: when filling the sample past one-per-code, take the next row of a code not yet repeated.
2. **"higher than days worked, overtime and bonus add up to (Rs 2,82,364)"** (rows 1 to 6, 11) is hard to parse. Try: "Gross pay is Rs 28,23,640 but days worked + overtime + bonus come to only Rs 2,82,364 (Rs 25,41,276 too much)".
3. **"; also: net pay does not add up" / "also: deductions do not add up"** (rows 1 to 6, 9, 11) is unexplained. Try saying what to compare: "net pay is not gross minus deductions".
4. **Row 16 (take-home 99% against 95%)** looks harmless, so a reader will ask why it was flagged. The flag is a weak model suspicion worth Rs 9,575; the sentence should say it is a weak flag.
5. **Row 15 (deductions 27% against 5%)** does not say what to check. Often this is just tax for a high earner; the sentence could say "check the tax amount".
6. **No sentence says what to do next.** A clerk acts faster with a verb: "check", "stop payment", "recover".
7. **Money is only in its own column.** The sentences for payroll flags could carry the amount ("about Rs 2.5 lakh at risk").
8. **Attendance rows (13, 14, 17 to 20) have no money.** That matches the official sample, but a reader may think it was forgotten; the sheet or doc should say why.
9. **Row 13 "14 work-from-home days recorded but only 5 days present"**: clear to HR, but the problem (more work-from-home days than days present) could be stated outright.

## What this cold read cannot tell you
Whether a real clerk understands these. Only a person who does not know the project can say that. Use the two blank columns in `task7_twenty_row_sample.csv`.
