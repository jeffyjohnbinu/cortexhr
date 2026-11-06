# Task 11 summary: rank resumes against job descriptions

Code: `resume_rank.py`. Notebook: `notebooks/11_resume_ranking.ipynb` (reruns everything). Tests: `tests/test_resume_rank.py` (34). Evidence: `reports/task11_*`. API notes: `docs/task11_ranking_api_notes.md`.
Data used: `job_descriptions`, `resumes`, `resume_job_labels` (labels for measuring only) and `resume_bias_pairs` (to test the promise), all in `03_Data/csv/`.

## What it does
`resume text -> take out name / e-mail / city / gender words / age words / college tier / employer names / education lines -> find skills and years -> score against each job -> rank per job -> one sentence of explanation`.

`score = 0.45 x must-have coverage + 0.15 x nice-to-have coverage + 0.25 x text similarity (TF-IDF cosine) + 0.15 x experience fit`
- Experience fit is `min(years / years asked, 1)`: **capped**, so more years never help once the job's minimum is met.
- The text similarity counts only words and word pairs that stand in the job (title + skills): a word that exists only in a resume (a company, a degree, a name) has no weight. It is scaled by the 90th percentile of the similarities seen while fitting (no labels).
- The skill dictionary is the 79 skills named in the 10 job descriptions and nothing else.
- Weights were fixed by reasoning before any measurement; nothing was tuned on the labels.

## Result against the human labels (555 pairs, 10 jobs)
Scores are only comparable inside one job, so **every number is computed inside each job and then averaged over the 10 jobs** (nothing is pooled across jobs).

| | My ranking | Random | Best possible |
|---|---|---|---|
| Precision@5 (shortlisted people in the top 5) | **0.94** | 0.17 | 0.96 |
| NDCG@5 | 0.98 | 0.38 | 1.0 |
| Shortlisted people found in the top 10 | 0.90 | 0.18 | 1.0 |
| Spearman with the human 1 to 5 score, mean over jobs | 0.81 (worst job J06: 0.47) | 0.00 | |
| ROC-AUC for the shortlist, mean over jobs | 0.99 (worst job: 0.98) | 0.50 | |

Per-job table: `reports/task11_per_job.csv`. The first version of this task pooled Spearman and AUC across jobs (0.84 and 0.994); the per-job values above replace them.

**Treat the numbers with suspicion.** They are close to the ceiling because this dataset is generated: the humans' score follows skill coverage and experience, which is what my score measures, and the skill dictionary comes from the same job descriptions the labels were built from. No label is read by `fit()` or `rank_all()`; no protected, employer, degree, skills-column or answer-key column (`target_job_family`, the label sheet's coverage columns) reaches the score. I looked at how the labels relate to skill coverage while planning the score, but the weights were not tuned on it. Real recruiters disagree far more, so expect a lower number in real life.

What each part adds (precision@5): must-have skills only 0.90, skills only 0.90, no experience part 0.92, no similarity part 0.92, full score 0.94, **text similarity only 0.52**, **years of experience only 0.26** (random 0.17). Switching the alias table off ("MS Excel" and "Excel" become different skills, as in the label sheet) gives 0.96: one more candidate in one job. I keep the aliases (one skill to a recruiter) rather than move a rule towards the labels.

## The promise: nothing protected reaches the score
| Check | Result |
|---|---|
| Name part, e-mail, city, "tier"/"institution", employer name or degree left in the scoring text, of 185 resumes | 0 |
| Largest score change after swapping names, e-mails, cities and college tiers between resumes | 0.0 |
| Largest score change after swapping every employer and every degree for another one | 0.0 |
| Largest score change when the resumes' `skills` column is deleted or filled with nonsense | 0.0 |
| Largest score gap inside the 25 bias-twin pairs, over all 10 jobs | 0.0 |
| Score needs the name / city / college / company / degree / answer-key columns at all? | No (same top 5 for every job without them) |

This proves the score **does not read** those things. It does not prove it is **fair**: skills and years can still differ between groups. That is Task 12.

## Five misranks (all 14 on the wrong side of the cut-off are in `reports/task11_all_cutoff_errors.csv`)
| Resume / job | What happened |
|---|---|
| RES-0090 / J02 (ranked 10th, humans: shortlist) | No skills block in the text, so Python and REST APIs cannot be read (must-have coverage 0.2 instead of 0.6). Layout problem, not a candidate problem. |
| RES-0012 / J09 (ranked 18th, humans: 5 of 5) | Same cause: Lead Generation and Presentation Skills are on the candidate's list but not in the text. A strong candidate hidden by formatting. |
| RES-0103 / J08 (ranked 4th, humans: partial) | Counted as 5 of 5 must-haves: 3 from the skills list, others from experience lines and a certification; "Excel" treated as "MS Excel" (the label sheet counts 2 of 5). |
| RES-0087 / J08 (ranked 9th, humans: partial) | GST and bank reconciliation found only in experience lines; 1.2 years against 2 asked. |
| RES-0129 / J02 (ranked 4th, humans: partial) | Borderline: 0.6 must-have coverage and a good nice-to-have list; only 3 people were shortlisted for this job, so the cut-off is razor thin. |

Pattern across all 14: 5 come from reading the text (3 missing skills block, 2 skills found only in experience lines or certifications), 9 are borderline cut-off cases. 12 of the 14 are the same as in the first version.

## Think for yourself: years of experience alone?
No. On this data it is barely better than random (precision@5 0.26 against 0.17). It disadvantages career changers, people with career breaks (often women after caring leave), young people and anyone whose experience is not counted in "years". That is why the experience part is capped. Whether it really favours a group here is tested in Task 12.

## Changes in this version (what was reviewed and what moved)
1. **Skill dictionary was partly built from the resumes' `skills` column.** It added only 5 soft skills no job asks for, so no score or rank changed (checked: identical to the last digit), but it made the skill-extraction check circular. The dictionary is now built from the job descriptions only; the column is only the yardstick (restricted to the dictionary). Extraction check: precision 0.95, recall 0.97 (0.77 on "Missing sections").
2. **ROC-AUC and Spearman were pooled across jobs**; now computed per job (mean 0.99 and 0.81; worst job Spearman 0.47). Headline precision@5 and NDCG@5 were already per job.
3. **The documentation claimed employers and degrees were not used, which was not true of the text** (they stayed in the resume text, where a company called "Harbor Analytics" or a degree "M.Sc Statistics" could be read as a skill or a similarity match). They are now removed from the text, the similarity counts only job words, and tests swap every employer and degree to prove it. Effect on results: precision@5 unchanged (0.94), NDCG@5 0.972 to 0.977; text similarity alone fell from 0.90 to 0.52 and "no experience part" from 0.94 to 0.92. I did not investigate why the text-only variant fell; the full score does not depend on it.

## Added in Task 12
`rank_job()` now also returns `rank_tied` (equal scores share a rank), because ties were listed by resume id and that always put a twin below its original (see `docs/task12_fairness_report.md`). The score, the `rank` column and every Task 11 result are unchanged; `ResumeRanker` also gained two audit-only switches (`redact_text`, `job_words_only`, both on by default) that build the unprotected variant used in the audit.

## Limits
- Skills are found with a dictionary and exact words (plus a short alias list). A skill written differently, or a resume whose skills block is missing, is under-read.
- A skill found in an experience line counts the same as a listed one; the label sheet counts listed skills only.
- Employers and degrees are cut out by pattern (`Role, Company (N yrs)`, the lines under an EDUCATION heading); a resume in a layout that does not follow these patterns could keep some, though the job-word-only similarity means such words carry no weight in the similarity unless they are also job words (a skill-dictionary word inside leftover text would still count as a skill).
- The score ranks people **within one job**; it is not comparable across jobs.
- It is a reading list for a person, never a decision.

## Checklist
- [x] Ranking quality reported against human labels, per job (`reports/task11_ranking_quality.csv`, `task11_per_job.csv`)
- [x] 5 misranks explained (`reports/task11_misranks.csv`)
- [x] No name, gender, age, college tier, employer or degree in the score (`reports/task11_protected_terms_check.csv`, tests)
- [x] Can explain the score to a recruiter (`RR.explain()`; the four-line formula above)
- [x] Ranking endpoint idea in the API notes (`docs/task11_ranking_api_notes.md`)
