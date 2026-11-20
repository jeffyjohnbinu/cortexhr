# Model Card: resume ranker `resume-rank-v1`   (CX-20)
**Purpose** Rank resumes against a job description so a recruiter reads the best matches first, with one sentence of explanation. **Not for** rejecting anyone automatically, hiring decisions, or ranking on anything but job-related skills and experience. Resumes with a missing skills section may be under-scored: read them.

**Data** `job_descriptions` (10 jobs), `resumes` (185), compared with `resume_job_labels` (555 human-labelled pairs). Before scoring, the text is stripped of name, e-mail, city, gender words, age words, college tier, employer names and education lines. The skill dictionary is built from the job descriptions only. `resume_bias_pairs` (25 twin pairs) and `04_Validation_Vault/resume_protected_attrs.csv` are used only to test.

**Method** `score = 0.45 x must-have skill coverage + 0.15 x nice-to-have coverage + 0.25 x TF-IDF text similarity + 0.15 x experience fit` (experience fit capped at the years the job asks for). Nothing is learned from the human labels. Ties get an equal rank (`rank_tied`).

**Metrics** (re-run 2026-11-20; every number computed inside each job, then averaged over 10 jobs)

| Precision@5 | Best possible | Random | NDCG@5 | ROC-AUC (mean / worst job) | Spearman (mean / worst job) |
|---|---|---|---|---|---|
| 0.94 | 0.96 | 0.17 | 0.977 | 0.993 / 0.977 | 0.808 / 0.473 |

The practice data are generated, so expect a lower number on real resumes.

**Explanations** One sentence per score: "Shows 5 of 5 must-have skills; 6.7 years of experience against 3 asked." Each row lists the must-have skills found and missing.

**Fairness** Twin-resume test: 25 pairs x 10 jobs = 250 comparisons, largest score gap **0.0**, all 250 scores equal; protected and employer information left in the text after cleaning: 0. Ties were once listed by resume id (the twin always below the original); fixed with `rank_tied`. Checked weekly by `monitor.py` (twin check: OK). Remaining: only names and college tier were tested; reading errors on resumes with odd layout; small generated data. Equal scores are a necessary check, not proof of fairness.

**Limits & risks** Skill dictionary has 79 skills and comes from 10 jobs only; new job types need new dictionaries. Synonyms outside the alias list are missed. Weakest job: Spearman 0.47. Drift signs: new job families, many resumes with no skills section, any twin gap above 0.

**Version & owner** `resume-rank-v1` (Task 11, listed in `models/release_manifest.json`), card dated 2026-11-20. Owner: Jeffy John Binu
