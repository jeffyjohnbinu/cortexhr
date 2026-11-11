# Task 11: ranking endpoint idea (API notes, not built yet)

Idea only: the ranker lives in `resume_rank.py` (`ResumeRanker.rank_job`, `score_pair`). This note says how it would be served by a FastAPI service (the Phase 2 service is not part of this Phase 3 workspace, so this would be a new one or added to it later). Nothing here is implemented, so nothing here is tested beyond the ranker itself (`tests/test_resume_rank.py`).

## `POST /v1/resumes/rank`

### Input (JSON)
| Field | Type | Rule |
|---|---|---|
| `job_id` | string, `J01` to `J10` | required; an unknown id returns 404 |
| `resumes` | list of `{ "resume_id": string, "resume_text": string }` | 1 to 200 items, each text 50 to 20,000 characters, unique `resume_id`; anything outside returns 422 |
| `top_k` | integer 1 to 50, default 10 | how many ranked candidates to return |

The request model **forbids extra fields** (`extra = "forbid"`): a request that sends `gender`, `age`, `college_tier`, `name` and so on as separate fields is answered with 422. The resume text itself still contains a name, e-mail, city, employers and an education section, so the server runs `redact()` on it before anything else (it cuts out name, e-mail, city, gender words, age words, college tier or institution, employer names and the lines under the EDUCATION heading) and never stores or logs the raw text.

### Output (JSON)
```json
{
  "model_version": "resume-rank-v1",
  "job_id": "J04",
  "candidates_scored": 62,
  "ranked": [
    {
      "rank": 1,
      "resume_id": "RES-0140",
      "score": 0.944,
      "parts": {"required_coverage": 1.0, "nice_coverage": 0.8, "text_similarity": 0.403, "experience_fit": 1.0},
      "skills_found": ["Python", "Machine Learning", "scikit-learn", "SQL", "Model Deployment"],
      "years_found": 6.7,
      "explanation": "Shows 5 of 5 must-have skills; 6.7 years of experience against 3 asked."
    }
  ],
  "notice": "Ranking supports a human reading the resumes. It is not a hiring decision. Resumes with a missing skills section may be under-scored: read them."
}
```
`parts` are exactly the four numbers behind the score, so a recruiter (or an auditor) can see why a person is where they are. `skills_found` also tells the reader what the machine could and could not read.

## Rules for the service
1. **Same input, same output.** The ranking is deterministic and carries `model_version` (the saved `ResumeRanker` settings and the weights), so any shortlist can be traced to the exact version that made it.
2. **No auto-reject.** The endpoint only ranks and explains. It returns the top `top_k` for reading; it never returns "rejected". Section 7 of the notebook shows why: 3 of 14 mistakes were strong resumes whose skills block did not survive the layout.
3. **What is used is written down.** Allowed: skills and years found in the redacted text, and text similarity that only counts words from the job title and skills (so a word that is only in a resume, such as a company or degree name, has no weight). Removed before scoring, by pattern: name, e-mail, city, gender words, age words, college tier or institution, employer names, education lines. Never read at all: the other resume columns, the labels, the protected-attribute data. The list is returned by a `GET /v1/resumes/rank/features` endpoint (idea) and the claims are checked by `tests/test_resume_rank.py` (swap tests for names, cities, tiers, employers and degrees; the skills column has no effect). A resume whose layout does not follow the patterns could keep some employer or education text; it carries no weight in the similarity unless it is also a job word (a skill-dictionary word inside it would still count as a skill).
4. **Privacy.** Redact first, score the redacted text, keep only `resume_id`, the score parts and the model version in the audit log. Raw text is not written to disk or logs.
5. **Limits.** At most 200 resumes and 20,000 characters per resume per call, so one request cannot block the service; a batch above that limit would be a background job, not this endpoint.
6. **Fairness monitoring (Task 12).** The twin-resume test and a group-gap check become a release gate: a new `model_version` is not deployed if either gets worse.
7. **Who may call it.** Recruiter and HR roles only, with a role check; the role must come from a verified login, not from the request body.

## Questions still open
- How should a resume with a **missing skills block** be flagged to the recruiter (a `text_quality` field such as `"skills section not found"`)?
- Should a skill found only in an experience line count less than a skill the person lists? (Misranks RES-0103 and RES-0087 say yes.)
- Who reviews the fairness numbers before each new version goes live?
