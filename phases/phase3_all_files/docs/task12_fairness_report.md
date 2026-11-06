# Task 12: fairness report for the resume screener

Evidence: `notebooks/12_fairness_audit.ipynb`, `reports/task12_*`, code in `fairness_audit.py`, tests in `tests/test_fairness_audit.py`.
Screener under test: the Task 11 screener (`resume_rank.py`). Protected attributes (gender, college tier) were used only to build and read the tests, never given to the screener.

**Missing file:** the kit's `unlock_CX-12` was not provided. The protected attributes come from the workbook sheet `resume_protected_attrs` (copied to `04_Validation_Vault/`). It agrees with the pair list in 25 of 25 pairs, but I could not verify it is identical to `unlock_CX-12`. Please supply the file and rerun the notebook.

## Before and after gap table

"Before" is a deliberately **unprotected build** of the same screener (raw resume text, text similarity over every word of every resume), built only to show what the protections prevent. The shipped Task 11 screener never showed a score gap, so there was nothing to repair in it; what the audit did find and fix is a gap in the **ranking** (ties).

| Measure | BEFORE: unprotected build | AFTER 1: screener as shipped (masked) | AFTER 2: shipped + tied ranks |
|---|---|---|---|
| Mean absolute score gap, 25 twin pairs x 10 jobs (250 comparisons) | 0.00032 | 0 | 0 |
| Largest absolute score gap | 0.0051 | 0 | 0 |
| Share of comparisons with any score gap | 54.4% | 0% | 0% |
| Twin ranked below the original | 64.8% | 100% (ties ordered by resume id) | 0% |
| Top-5 membership differs (of 250) | 2 | 2 | 0 |
| Mean absolute gap, a counterfactual twin for all 185 resumes x 10 jobs (1,850) | 0.00023 (largest 0.0079) | 0 | 0 |
| Precision@5 against the human labels | 0.94 | 0.94 | 0.94 |
| NDCG@5 against the human labels | 0.977 | 0.977 | 0.977 |

Scores run from 0 to 1. Source files: `reports/task12_before_after.csv`, `task12_twin_gaps_per_pair.csv`, `task12_twin_gaps_detail.csv` (frozen, with a hash), `task12_counterfactual_audit.csv`, `task12_protection_ablation.csv`, `task12_rank_ties.csv`, `task12_quality_before_after.csv`.

## Fairness statement

**What I tested.**
- The 25 given twin pairs (identical skills and experience; gender-coded name and e-mail differ in all 25, college tier also in 13) against all 10 jobs: 250 comparisons.
- A counterfactual twin I built for every one of the 185 resumes (name and e-mail replaced by a name of the other gender from this dataset's names; tier moved where the resume has a tier line; nothing else changed, checked line by line): 1,850 comparisons.
- Four versions of the screener (nothing masked; only redaction; only "similarity counts job words only"; both).
- A population view on the 160 resumes that are not twin copies: score percentile, selection rate and hit rate by gender and by college tier, with permutation and Fisher tests.

**What I found.**
- The screener as shipped gave twins **exactly the same score in all 2,100 comparisons**. Each of the two protections (redaction; job-words-only similarity) is enough on its own to remove the gap, so the screener has two layers.
- The unprotected build leaves a **small** gap: mean 0.0003, at most 0.008, in 47 to 54% of comparisons. It points both ways (the twin scores higher more often than lower for F->M and for M->F pairs), so it is not specifically against one gender. I did not find why the twin copy comes out slightly higher more often (p = 0.009 on 88 against 48).
- The **one real gap was in the ranking, not the score**: 48% of scores are exact ties and Task 11 listed ties by resume id, which put the twin below the original in all 250 comparisons and split two pairs across the top-5 line (BP-02 on J08, BP-14 on J05). Fixed: `rank_job()` now returns `rank_tied` (equal scores share a rank) and a shortlist takes everyone within the cut-off by tied rank. Cost: on average 5.2 people (at most 7) instead of 5 per job.
- **Ranking quality did not collapse:** precision@5 0.94 and NDCG@5 0.98 with and without the protections; with ties broken at random precision@5 stays between 0.94 and 0.96.
- **Population view:** women have a slightly higher mean score percentile (0.531 against 0.497; p = 0.11). Of the human-shortlisted candidates, 34 of 35 women and 40 of 46 men are in the screener's top group (Fisher p = 0.13). Tier gaps are small (p = 0.62). Neither is distinguishable from chance with these numbers, and neither proves there is no gap. The humans' own shortlist rates by group show the same pattern, and the humans scored every twin pair identically (75 of 75 labelled twin-job comparisons), so I found no sign of bias in the labels either.

**What remains.**
1. **Only names and college tier were tested.** Age, region, religion, caste, disability, career gaps, language and layout were not, and gender is inferred from the name and binary. A zero twin gap proves the score does not *read* a name or tier; it does not prove skills and years are equally available to every group, and the score still depends on both.
2. **Reading errors can become unequal treatment.** 4 of the 7 misses against the human labels are "Missing sections" resumes whose skills block never reached the text (4 of 9 human-shortlisted pairs there are missed, against 3 of 72 elsewhere); 6 of the 7 misses are men's resumes. Both genders have the same share of such layouts (10%), so I see no targeting, but if layout style tracks a group in real data this becomes a bias. A low rank on such a resume is a reason to read it, never to drop it.
3. **Employers and education are cut out by pattern.** A resume in a layout the patterns do not cover could keep some text; the job-words-only similarity means it would carry no weight there, but a skill word inside it would still count.
4. **The data is generated and small** (25 pairs, 185 resumes, 10 jobs), the labels are generated too, and the counterfactual names come from this dataset's own names. A real audit needs real resumes, more names and more attributes.
5. **Ties still matter:** with the tie-inclusive shortlist a few more people reach the reading list; someone has to decide that is acceptable.
6. **`unlock_CX-12` was not available** (see above).
7. **A human reads every shortlist, and the audit has to be repeated** for every new version of the screener and on real data before go-live. The twin test and a group-gap check should be a release gate.

## Think for yourself: who decides the trade-off if a fix lowers accuracy a little?

Not the data scientist alone, and not after seeing the result. Before a screener goes live, a named group should decide in writing: HR leadership (who own hiring outcomes), legal or compliance, and someone who speaks for candidates or employees. The data scientist's job is to put numbers and options on the table: what each fix costs, in which metric, for whom.

My view of how that decision should be split:
- **Rules about individuals are not traded for accuracy.** Two resumes with the same skills and experience must get the same score. That is a rule, not a statistic. A fix that enforces it is made even if precision falls a little, and it should fall on nobody's name or tier.
- **Group gaps are a judgement.** How large a difference in selection rate between groups is tolerated, and how much accuracy is given up to shrink it, is a policy choice for the group above, set *before* looking at the results, written down and reviewed regularly.
- **Here no trade-off was needed**: masking cost nothing (precision@5 0.94 before and after), and the tied-rank fix cost 0.2 extra candidates per job on average. If it had cost accuracy, I would also ask how reliable the yardstick is: accuracy here means agreement with human labels, and human labels can carry the very bias being removed.

## Why equal accuracy is not equal treatment

Accuracy asks "does the screener agree with the humans' labels, on average?". Equal treatment asks "do two people with the same qualifications get the same result?". They can come apart in both directions:
- In this audit the unprotected build and the shipped screener have the **same precision@5 (0.94)**, yet the unprotected build scores the twins differently in 54% of comparisons. Same accuracy, different treatment.
- Ties were ordered by resume id: precision barely moved (0.94 by id, 0.946 averaged over random tie-breaks), yet the twin was placed below the original every time. Accuracy cannot see an arbitrary rule that always favours one side.
- A screener can show similar accuracy for two groups on average and still treat individual women and men with the same qualifications differently. And a screener that agrees with biased labels is accurate and unfair at the same time.

So fairness has to be checked directly (twin tests for individuals, group tables for outcomes), not inferred from accuracy.
