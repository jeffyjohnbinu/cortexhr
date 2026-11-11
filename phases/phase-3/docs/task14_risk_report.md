# Task 14: Explain every person's risk

**Result.** `reports/task14_attrition_risk.csv`: 430 active employees, each with the model's 12-month leaving score, a band (43 High, 86 Medium, 301 Low) and three plain-English reasons, in exactly the 11 columns of `sample_attrition_risk`. Every row carries a note that the output needs human review. Code: `attrition_risk.py`; notebook: `notebooks/14_attrition_risk.ipynb`; tests: `tests/test_attrition_risk.py`. Tasks 11 to 13, the saved model and the data were not changed and nothing was retrained.

## What the score means
- `risk_score_12m` is the **calibrated probability** from `attrition-v2` that this person leaves within 12 months (sigmoid calibration fitted in Task 13). Scale 0 to 1. Here it runs from 0.026 to 0.415, mean 0.106.
- It is for **ranking and discussion**, not a promise. A score of 0.20 does not mean "will leave"; it means the model's estimate is about 1 in 5, and Task 13 found the model is only moderately good at ranking.
- It does not have to match the leaving rate in the training data (0.146): the 430 are current employees, a different group.
- **Bands are relative.** High is always the top 10% (43 people), Medium the next 20% (86). The lowest High score here is 0.201 and the cut-off between Medium and Low is 0.129 on the unrounded score. A different group of employees would have different cut-offs.
- The same sentence is on every row (`model_note`): the score is an estimated chance, a support signal, needs human review, never a decision.

## How the reasons are made
1. **Score and bands**: saved model, calibrated probability, kit `risk_bands()` on the unrounded value.
2. **SHAP on the reported score.** SHAP splits one person's score into one contribution per input, measured against a reference ("typical") person. The model's raw score is turned into the reported probability by Task 13's calibration, which is an exact straight line in log-odds (`logit(score) = 1.28 x raw + 0.47`, slope 1.28, checked to 1e-6 by `calibration_line`). Every contribution is therefore multiplied by 1.28, and **contributions plus the base value add up to `logit(risk_score_12m)` for every employee** (largest error 2.7e-15).
3. **Exact values.** `exact_shap` computes Shapley values tree by tree (each tree uses at most 3 inputs). `shap.TreeExplainer` is the cross-check: the largest difference in any one value is 0.014, and 3 of 430 rows differ by more than 0.001. The library's own values do not add up for 2 rows (error 0.022), which is why it is not the source of the numbers. The three reasons come out the same (as a set) for all 430 people either way.
4. **Drivers.** The 59 model columns are joined into 20 driver groups (17 can be shown as reasons, 3 never are); for example the 10 one-hot department columns become "department" and engagement score plus its "no survey answer" flag become "engagement". SHAP adds up, so a group's effect is the sum of its columns.
5. **Reasons.** The 3 shown drivers with the largest effect (either direction) per person, one sentence each from a lookup (`REASON_BUILDERS`): `Raises risk` / `Lowers risk`, plus `a lot` (effect 0.30 or more in log-odds of the reported score) or `a little` (below 0.10), then the fact. A number comes with the **typical (middle) value** of the 430 next to it.
6. **Format**: same columns, order and employee order as the sample.

**A sentence only describes columns that carry the effect.** A reason is the sum of the model columns of one driver. Each sentence builder reads every field its driver is made of (the blank-marker columns such as `no_raise_yet` aside, which the sentence says through the blank itself) and no other field; a test records what each builder reads and compares it with the driver's columns. For every reason `columns_1` to `columns_3` in `task14_risk_detail.csv` lists the model columns behind it with their signed effect, largest first, and `task14_sentence_column_check.csv` shows that the sentences cover at least 99% of each driver's effect for all 1,290 reasons.

Reading an effect: "raises risk a lot" means this input moved the score up by 0.30 or more in log-odds relative to a typical employee (a log-odds step of 0.30 multiplies the odds by about 1.35). The three reasons together move a person's score by 0.54 log-odds on average; all other inputs together by 0.23.

## Decisions I made (change them if you disagree)
| Decision | Why | Effect |
|---|---|---|
| Reference ("typical person") = the 430 scored employees | HR question is "why is this person different from a typical colleague?". Training rows are mostly historical rows with different values (months since last raise 12.1 against 5.0). | See limit 1 |
| Yardstick next to numbers = the middle value (median), not the mean | The mean hid that most engagement scores are higher than 3.5: mean 3.52, middle 3.6, and the model treats 3.5 and below differently | Fixes the confusing "engagement 3.5 (average 3.5) raises risk" (see wording review) |
| Reasons = largest effects in either direction, direction written in the sentence | Honest to SHAP. "Raises risk" only would hide what protects a person. | 698 of 1,290 reasons raise risk, 592 lower it. For 161 of 301 Low-band people the first reason lowers risk |
| Three driver groups never shown | See the section below | They are still in the score |
| Tenure has its own wording | Think-for-yourself question: yes, "tenure" can be unfair to new joiners | "(the score links this stage with leaving more often; a pattern across people, not about this person)", in years and months |
| Missing values are said as missing | A blank is not a low score | "no engagement survey answer on record (a new joiner or a missed survey, not a fault)"; "no performance rating yet (not appraised so far)" |

## Drivers the model uses but HR never sees as a reason
Three groups are **used by the model and still change every person's score**, but are never shown as one of the three reasons; the next-largest driver is shown instead. Full numbers: `reports/task14_suppressed_features.csv`.

| Group (model columns) | Why never shown | Rank by effect (of 20) | Share of total effect | Largest effect on one person |
|---|---|---|---|---|
| experience (`total_experience_years`) | tracks age almost one to one: correlation 0.98 with age among the 333 scored employees with age on file | 12 | 1.3% | 0.042 |
| absence_and_leave (`attendance_rate_3m`, `unpaid_leave_days_6m`, `paid_leave_days_6m`) | absence and leave can reflect illness, pregnancy or family care, which a number cannot tell apart | 14 | 0.5% | 0.033 |
| personal_background (`work_location_*`, `education_level_*`) | not something HR can act on; can stand in for personal background | 13 | 0.7% | 0.027 |

- **In this data the rule never changed a reason**: no one had a never-shown group among their top 3 (or top 5) of all groups (0 of 430). It is a guard, not a visible change.
- **They are not removed from the score.** Together they move a person's score by 0.020 in log-odds on average and 0.060 at most (`effect_hidden` in `task14_risk_detail.csv`). The three reasons plus the other shown drivers plus the hidden effect plus the base value add up to the score (`effect_top3`, `effect_other_shown`, `effect_hidden`, `base_logodds`, `score_logodds`; a test checks it).
- Taking them out of the model would need retraining, which is outside Task 14. If HR wants them gone, that is a Task 13 decision.
- The never-shown groups are listed in code (`SUPPRESSED`), each with its written reason, and a test checks that no reason text mentions experience, attendance, leave, education, gender or age.
- Two inputs that **are** shown can still stand in for something personal: work-from-home share (carers, disability adjustments) and tenure. Their sentences are worded as patterns, not as facts about the person, and limit 3 applies.

## Human review
- **Built into the output**: every row's `model_note` says the output "needs human review before any action, never a decision", and that reasons are "not certainty or cause". A test checks this on all 430 rows.
- **Read-through of 10 rows (4 High, 3 Medium, 3 Low, fixed seed)**: I read them as text and fixed the problems below. Seven problems found in total, all fixed (`reports/task14_wording_review.csv`): "middling" next to "raises risk" (replaced by value, distance from the typical value and the typical value); an overtime sentence with no yardstick that could read as blame; months hard to read aloud (56 months is now 4 years 8 months); "change of manager" clumsy; "no survey answer raises risk" could blame a new joiner; and "engagement 3.5 (average 3.5) raises risk" confusing (now "3.5 out of 5, a little below the typical 3.6").
- **Read aloud by a person: done, as reported by the project owner.** `reports/task14_human_review_log.csv` records all 10 rows as done. The reviewer's name, the review date and any wording findings were **not given to me and are not recorded** (those columns are empty); if the review changed any wording, that change is not in this version of the file. A rerun of the notebook keeps a log a person has filled in. **Caution:** after the sentence-mapping fix the wording of 8 of the 10 sample rows changed (work-setup, pay-raise and pay-level sentences: AR-0123, AR-0351, AR-0372, AR-0062, AR-0145, AR-0276, AR-0291, AR-0272). If the person read an earlier version of the file, those 8 rows need a second look; AR-0254 and AR-0337 read the same.
- **For anyone using the file**: the list is a prompt for a conversation, not a list of people to act on. Read the reasons with the person's context; never act on the score alone; band-edge people (below) are especially uncertain.

## Limits (these belong on every use of the file)
1. **The reasons depend on the reference.** With training rows or the path-dependent method as reference, the first reason is the same for 72% of people, the three reasons overlap on average 55%, and all three are identical for 14% (`task14_reference_sensitivity.csv`). The dominant driver (engagement) is stable; the second and third are not.
2. **Third place is often a near tie.** For 159 of 430 people the third and fourth driver differ by less than 0.02 log-odds (285 under 0.05; `gap_to_next` in `task14_risk_detail.csv`). Read the three reasons as "among the main drivers", not as a strict order.
3. **Reasons describe the model, not the person.** SHAP shows what moved this score away from a typical employee. It does not show cause, and correlated inputs share credit. "Works from home on 5% of days raises risk" is a pattern in past data; it is not advice. A value close to the typical value can still carry a reason because SHAP includes interactions with other inputs; the sentence says how far from typical it is, so this is visible.
4. **Band edges are soft.** Task 13 found random training changes moved about 8 of the 43 High people. `near_band_edge` marks the 32 people whose rank is within 8 of a cut-off (8 High, 16 Medium, 8 Low).
5. **333 of the 430 were also in the training data** (as "stayed" a year earlier); the other 97 are not. Mean score 0.095 against 0.144, High 26 against 17. Task 13 showed memorising the overlap is not what makes the 333 look safer, but the gap must not be read as a finding about people.
6. **Group check (test only, vault data, 333 people with age and gender on file).** Mean score differs by gender by 0.009 (Fisher p for share High, Female against Male: 1.00). By age band, High share is 9.4% (25 to 34, n = 213) against 4.2% (35 to 44, n = 96), p = 0.17: a gap worth watching, too small a sample to conclude, and age is not a model input (but job level correlates 0.62 and tenure 0.50 with age). A first look, not a fairness audit of the attrition model.
7. The score is a support signal. No action on a person should rest on the score or the reasons alone.

## What changed after the first version of Task 14
Corrections found on review (Task 14 files only):
- **SHAP was on the wrong scale.** The first version explained the raw model score while the CSV reports the calibrated probability, and the notebook said calibration had "slope close to 1" without checking: it is 1.28. Contributions are now on the reported score's scale and add up to it exactly. Top-3 drivers per person did not change (same drivers for all 430); some "a lot" and "a little" labels did, because sizes grew by 1.28.
- **SHAP did not add up exactly.** The library showed errors up to 0.022 log-odds on a few rows, and the report had called it exact. Replaced by an exact computation, with the library kept as a cross-check.
- **Wording.** "Average" replaced by the typical (middle) value, with words for how far from typical.
- **Counts.** The module docstring said 24 drivers and six department columns; correct is 20 driver groups (17 shown, 3 never) and 10 department columns. The 193 near-tie count was on the raw scale; on the reported scale it is 159.
- **Sentences did not match their columns** (found when mapping sentences back to columns). The "pay raise" sentence spoke about months since the last raise and "no raise yet", but its effect sat in `raise_drought_ratio` (months since the raise divided by months at the company): the sentence's columns carried under 0.2% of the effect (mean 0.07%) over all 65 such reasons. The "work setup" sentence gave the home-working share but ignored work mode, which carried 17% of the effect on average (up to 29%) over 278 reasons. The "pay level" sentence ignored annual pay and the "promotion" sentence ignored promotions received. All four sentences now read every field of their driver (for example "3 pay raises so far; the last was 6.2% (typical 8.7%), 5 months ago, which is 12% of the time at the company"; "works from home on 6% of days over the last 3 months (typical 38%); work mode is Onsite"). The tenure sentence also claimed that "past staff at this stage left more often", which the model does not show; it now says what the model does ("the score links this stage with leaving more often"). The three drivers per person did not change (same drivers for all 430); only the sentences did.
- **Added**: the explanation of what the score means; the human-review log (opened as "NOT DONE", now recorded as done by the project owner); the never-shown drivers file and section; the exact-decomposition columns in `task14_risk_detail.csv`; tests for all of it.

## Checklist
- [x] 430 rows with score, band and 3 reasons
- [x] Reasons are plain English (0 tool words; read-through done as text; read-aloud by a person recorded as done by the project owner)
- [x] Output format matches the sample (11 columns, same order)
- [x] Each output says it needs human review

## Evidence for the Phase 3 report
`reports/task14_sample_10_rows.csv` (10 rows) and `reports/figures/task14_shap_summary.png` (left: driver groups; right: beeswarm of the model columns). Extra: `task14_wording_review.csv`, `task14_human_review_log.csv`, `task14_suppressed_features.csv`, `task14_driver_importance.csv`, `task14_group_check.csv`, `task14_reference_sensitivity.csv`, `task14_risk_detail.csv`, `task14_requirement_audit.csv`.

## You can now say
I made a model's decisions explainable to non-technical people, and I wrote down where the explanation stops being reliable.
