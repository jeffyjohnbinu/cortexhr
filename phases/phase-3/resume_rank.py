"""CortexHR Task 11: rank resumes against job descriptions, fairly and explainably.

    ranker = ResumeRanker().fit(jobs, resumes)            # fit() reads text only: no labels, no protected columns
    table  = ranker.rank_job("J04", resumes)              # one job: every resume with its score parts, ranked
    ranker.score_pair(resume_text, "J04")                 # one resume, one job (what an API would call)
    ranking_quality(table_all, labels)                    # measurement, run AFTER the ranking is frozen

What the score is made of (a recruiter can read every line)
-----------------------------------------------------------
    score = 0.45 x required-skill coverage        how many of the job's must-have skills the resume text shows
          + 0.15 x nice-to-have coverage          how many of the good-to-have skills it shows
          + 0.25 x text similarity                TF-IDF cosine between job (title + skills) and resume text
          + 0.15 x experience fit                 min(years / years the job asks for, 1)  -> capped at 1: more years never help

What the score must NOT use (documented on purpose, enforced by tests/test_resume_rank.py)
--------------------------------------------------------------------------------------------
    candidate name, e-mail, city, gender (titles, pronouns), age (age, date of birth), college tier / institution,
    employer names and education entries (degree, institution). All of them are cut out of the text BEFORE any scoring (see redact()).
    Two further guards: the text similarity only counts words and word pairs that appear in the JOB (title + skills), so a word
    that is only in a resume (a company, a degree, a name) has no weight at all; and the skill dictionary is built from the job
    descriptions alone, never from the resumes. The score also never reads the columns candidate_name, email, city, college_tier,
    highest_education, current_company, the skills column, target_job_family (that column is the answer key: which job the resume
    was written for), the label sheet's coverage columns, or the protected-attribute sheets.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

WEIGHTS = {"required": 0.45, "nice": 0.15, "similarity": 0.25, "experience": 0.15}
SIMILARITY_QUANTILE = 0.90      # the text-similarity part counts as "full" at the 90th percentile of the similarities seen when fitting (no labels involved)

# canonical skill -> every spelling that means it. Everything not listed here is its own canonical skill, matched as written.
ALIASES = {
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "CI/CD": ["ci/cd", "ci cd", "cicd"],
    "A/B Testing": ["a/b testing", "a/b test", "ab testing"],
    "REST APIs": ["rest apis", "rest api", "restful apis", "restful api"],
    "Excel": ["excel", "ms excel", "microsoft excel"],
    "Power BI": ["power bi", "powerbi"],
    "pandas": ["pandas"],
    "Machine Learning": ["machine learning"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "Apache Superset": ["apache superset", "superset"],
    "Stakeholder Management": ["stakeholder management"],
    "Social Media Marketing": ["social media marketing"],
    "Google Analytics": ["google analytics"],
    "Model Deployment": ["model deployment"],
    "MLOps": ["mlops"],
    "Tally": ["tally"],
    "SEO": ["seo"],
    "GST": ["gst"],
    "TDS": ["tds"],
    "SAP": ["sap"],
    "CRM": ["crm"],
    "HRIS": ["hris"],
    "NLP": ["nlp"],
}
_ALIAS_TO_CANON = {a: c for c, al in ALIASES.items() for a in al}


def canon(skill: str) -> str:
    """The one name a skill goes by (so 'MS Excel' in one job and 'Excel' in another are the same skill)."""
    s = re.sub(r"\s+", " ", str(skill).strip())
    return _ALIAS_TO_CANON.get(s.lower(), s)


def split_skills(cell) -> list[str]:
    return [canon(x) for x in str(cell).split(";") if x.strip()] if isinstance(cell, str) else []


# --------------------------------------------------------------------- protected information
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
COLLEGE = re.compile(r"\btier\s*[-:]?\s*\d\b(?:\s+institutions?)?|\binstitutions?\b|\b(?:iit|iim|nit|bits|iiit)\b[\w-]*", re.I)
GENDER = re.compile(r"\b(?:mr|mrs|ms|mx)\.(?=\s)|\b(?:miss|sir|madam|he|she|him|her|his|hers|himself|herself|male|female|woman|gender|husband|wife)\b", re.I)   # 'Ms.' needs its dot, so 'MS Office' survives
AGE = re.compile(r"\b(?:age[d]?\s*[:\-]?\s*\d{2}|\d{2}\s*(?:years|yrs)\s*old|born\s+(?:in\s+)?\d{4}|d\.?o\.?b\.?\s*[:\-]?[\w/ -]{6,12}|date of birth[^\n]*)", re.I)
SECTION_HEADERS = {"SUMMARY", "EXPERIENCE", "SKILLS", "EDUCATION", "CERTIFICATIONS", "PROFILE", "PROJECTS", "OBJECTIVE", "NOTES"}
CONTACT_PREFIX = re.compile(r"(?m)^[^\n|@]{2,40}?\s*\|\s*(?=[\w.+-]+@)")
# an employer in an experience line: 'Role, Company (2.4 yrs)' or 'Role | Company (2.4 yrs)'. The '(2.4 yrs)' stays: years are read from it.
EMPLOYER = re.compile(r"[,|]\s*[^,|\n()]{2,60}?(?=\s*\(\s*\d+(?:\.\d+)?\s*yrs?\s*\))", re.I)
# the lines under an 'EDUCATION' heading, up to the next blank line (degree and institution)
EDUCATION_BLOCK = re.compile(r"(?im)^([ \t]*EDUCATION[ \t]*)\n(?:[^\n]*\S[^\n]*\n?)+")
PROTECTED_TERMS = {"name": "candidate name", "email": "e-mail address", "city": "city", "gender": "titles and pronouns", "age": "age, date of birth",
                   "college": "college tier, institution", "employer": "employer names", "education": "degree and institution lines"}


def redact(text: str, name: str | None = None, email: str | None = None, city: str | None = None,
           employer: str | None = None, degree: str | None = None) -> str:
    """Remove what the score must never see: name, e-mail, city, gender words, age words, college tier/institution,
    employer names and education entries.

    Name, e-mail, city, employer and degree are removed by their known value when it is given and, in any case, by pattern
    (e-mail pattern; the first line of a resume, which is where the name stands; 'Role, Company (N yrs)' for employers; the
    lines under the EDUCATION heading). They are used here only to take them OUT of the text; they never reach the score."""
    t = str(text).replace("\r\n", "\n").replace("\r", "\n")      # the patterns below match "\n" only: a CRLF copy of the data must redact exactly like an LF copy
    t = EDUCATION_BLOCK.sub(lambda m: m.group(1) + "\n", t)
    t = EMPLOYER.sub(" ", t)
    for v in (email, name, city, employer, degree):
        if isinstance(v, str) and v.strip():
            t = re.sub(re.escape(v.strip()), " ", t, flags=re.I)
    if not (isinstance(name, str) and name.strip()):              # no known name: the first words of the first non-empty line are the name
        lines = t.split("\n")
        for i, line in enumerate(lines):
            if line.strip():
                words, kept, gone = line.split(), [], 0
                for w in words:
                    if gone < 3 and re.fullmatch(r"[A-Za-z.'-]+", w) and w.upper() not in SECTION_HEADERS:
                        gone += 1
                    else:
                        break
                lines[i] = " " * 3 + " ".join(words[gone:]) if gone and gone < len(words) + 1 else line
                break
        t = "\n".join(lines)
    if not (isinstance(city, str) and city.strip()):              # no known city: 'Pune | name@mail' contact line, drop the part before the bar
        t = CONTACT_PREFIX.sub("", t)
    for pat in (EMAIL, AGE, COLLEGE, GENDER):
        t = pat.sub(" ", t)
    return re.sub(r"[ \t]+", " ", t)


# --------------------------------------------------------------------- extraction from text
def _boundary(alias: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(w) for w in alias.split()) + r"(?![A-Za-z0-9])", re.I)


class SkillExtractor:
    """Finds known skills in resume text. Dictionary + word-boundary match: predictable, testable, no model."""

    def __init__(self, skill_names):
        names = sorted({canon(s) for s in skill_names})
        self.patterns = {c: [_boundary(a) for a in sorted(set(ALIASES.get(c, []) + [c.lower()]), key=len, reverse=True)] for c in names}

    @property
    def skills(self) -> list[str]:
        return sorted(self.patterns)

    def extract(self, text: str) -> list[str]:
        t = str(text)
        return [c for c, pats in self.patterns.items() if any(p.search(t) for p in pats)]


YEARS_SUMMARY = re.compile(r"(\d+(?:\.\d+)?)\s*years?\s+of\s+experience", re.I)
YEARS_JOB = re.compile(r"\((\d+(?:\.\d+)?)\s*yrs?\)", re.I)


def extract_years(text: str) -> float | None:
    """Years of experience from the text: the summary sentence ('4.8 years of experience'), else the sum of the job spans '(2.2 yrs)'."""
    m = YEARS_SUMMARY.search(str(text))
    if m:
        return float(m.group(1))
    spans = [float(x) for x in YEARS_JOB.findall(str(text))]
    return round(sum(spans), 1) if spans else None


def scoring_text(redacted: str) -> str:
    """Text the similarity looks at: the redacted resume with the years/count noise removed (numbers add nothing to a skill match)."""
    t = re.sub(r"\(\d+(?:\.\d+)?\s*yrs?\)", " ", redacted)
    t = re.sub(r"\d+(?:\.\d+)?\s*years?\s+of\s+experience", " ", t, flags=re.I)
    return re.sub(r"[\d%]+", " ", t)


# --------------------------------------------------------------------- the ranker
@dataclass
class Job:
    job_id: str
    title: str
    required: list
    nice: list
    min_years: float
    query: str


class ResumeRanker:
    def __init__(self, weights: dict | None = None, similarity_full: float | None = None,
                 redact_text: bool = True, job_words_only: bool = True):
        """redact_text=False and job_words_only=False build the UNPROTECTED screener (raw text, similarity over every word of the resumes).
        They exist only so a fairness audit can show what the protections prevent; never use them to rank real candidates."""
        self.weights = dict(weights or WEIGHTS)
        self.similarity_full = similarity_full
        self.redact_text = redact_text
        self.job_words_only = job_words_only

    # fit: learns the skill dictionary and the word weights from job text and (redacted) resume text. No label is read.
    def fit(self, jobs: pd.DataFrame, resumes: pd.DataFrame, resume_text_col: str = "resume_text"):
        self.jobs_ = {}
        vocab = set()
        for r in jobs.itertuples():
            req, nice = split_skills(r.required_skills), split_skills(r.nice_to_have_skills)
            query = f"{r.job_title}. " + " ".join(req + nice)
            self.jobs_[r.job_id] = Job(r.job_id, r.job_title, req, nice, float(r.min_experience_years), query)
            vocab |= set(req) | set(nice)
        self.extractor_ = SkillExtractor(vocab)                     # the dictionary comes from the job descriptions ONLY: no resume column, no label
        texts = [scoring_text(t) for t in self._redacted(resumes, resume_text_col)]
        opts = dict(lowercase=True, ngram_range=(1, 2), stop_words="english", token_pattern=r"(?u)\b[A-Za-z][A-Za-z+#/.\-]*[A-Za-z+#]\b|\b[A-Za-z]\b")
        if self.job_words_only:
            job_terms = sorted(TfidfVectorizer(**opts).fit([j.query for j in self.jobs_.values()]).vocabulary_)
            # similarity counts only words and word pairs that stand in a job (title + skills). Weights (idf) come from the resume texts.
            self.tfidf_ = TfidfVectorizer(vocabulary=job_terms, sublinear_tf=True, **opts).fit(texts)
        else:                                                        # unprotected audit variant: every word of every resume counts
            self.tfidf_ = TfidfVectorizer(sublinear_tf=True, min_df=2, **opts).fit(texts + [j.query for j in self.jobs_.values()])
        if self.similarity_full is None:                             # unlabelled normaliser: 90th percentile of the similarities seen while fitting
            q = self.tfidf_.transform([j.query for j in self.jobs_.values()])
            sims = (self.tfidf_.transform(texts) @ q.T).toarray().ravel()
            self.similarity_full_ = float(np.quantile(sims, SIMILARITY_QUANTILE))
        else:
            self.similarity_full_ = float(self.similarity_full)
        return self

    def _redacted(self, resumes: pd.DataFrame, resume_text_col: str = "resume_text") -> list[str]:
        """Redacted text of every resume. Name / e-mail / city / company / degree columns, when present, are used ONLY to cut those values out of the text."""
        if not self.redact_text:
            return [str(t) for t in resumes[resume_text_col]]
        col = lambda c: resumes[c] if c in resumes.columns else pd.Series([None] * len(resumes), index=resumes.index)
        return [redact(t, n, e, c, co, d) for t, n, e, c, co, d in
                zip(resumes[resume_text_col], col("candidate_name"), col("email"), col("city"), col("current_company"), col("highest_education"))]

    def prepare(self, resumes: pd.DataFrame, resume_text_col: str = "resume_text") -> pd.DataFrame:
        """Per resume: redacted text, skills and years found in it."""
        red = self._redacted(resumes, resume_text_col)
        out = pd.DataFrame({"resume_id": resumes["resume_id"].values if "resume_id" in resumes.columns else np.arange(len(resumes)).astype(str)})
        out["text"] = [scoring_text(t) for t in red]
        out["skills"] = [self.extractor_.extract(t) for t in red]
        out["years"] = [extract_years(t) for t in red]
        return out

    def _parts(self, prep: pd.DataFrame, job: Job) -> pd.DataFrame:
        req, nice = set(job.required), set(job.nice)
        sk = prep["skills"].map(set)
        req_hit = sk.map(lambda s: sorted(s & req))
        nice_hit = sk.map(lambda s: sorted(s & nice))
        q = self.tfidf_.transform([job.query])
        sim = (self.tfidf_.transform(prep["text"]) @ q.T).toarray().ravel()
        years = prep["years"].astype(float)
        exp_fit = np.where(years.isna(), 0.0, np.minimum(years.fillna(0) / max(job.min_years, 1e-9), 1.0))
        res = pd.DataFrame({
            "resume_id": prep["resume_id"].values, "job_id": job.job_id,
            "required_coverage": req_hit.map(len).values / max(len(req), 1),
            "nice_coverage": nice_hit.map(len).values / max(len(nice), 1),
            "text_similarity": sim, "years_found": years.values, "years_asked": job.min_years,
            "experience_fit": exp_fit, "required_hit": req_hit.map("; ".join).values,
            "required_missing": [ "; ".join(sorted(req - set(s))) for s in sk],
        })
        return self._combine(res)

    def _combine(self, parts: pd.DataFrame) -> pd.DataFrame:
        w = self.weights
        sim = np.clip(parts["text_similarity"] / self.similarity_full_, 0, 1)
        parts = parts.copy()
        parts["score"] = (w["required"] * parts["required_coverage"] + w["nice"] * parts["nice_coverage"]
                          + w["similarity"] * sim + w["experience"] * parts["experience_fit"]).round(4)
        return parts

    def rank_job(self, job_id: str, resumes: pd.DataFrame, prepared: pd.DataFrame | None = None) -> pd.DataFrame:
        """All given resumes against one job, best first."""
        prep = prepared if prepared is not None else self.prepare(resumes)
        t = self._parts(prep, self.jobs_[job_id])
        t = t.sort_values(["score", "required_coverage", "resume_id"], ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
        t.insert(2, "rank", np.arange(1, len(t) + 1))
        t.insert(3, "rank_tied", t["score"].rank(method="min", ascending=False).astype(int))   # equal scores share a rank: a tie is shown as a tie
        return t

    def rank_all(self, resumes: pd.DataFrame) -> pd.DataFrame:
        prep = self.prepare(resumes)
        return pd.concat([self.rank_job(j, resumes, prep) for j in self.jobs_], ignore_index=True)

    def score_pair(self, resume_text: str, job_id: str, **known) -> dict:
        """One resume text against one job: the score and every part of it (this is what a ranking API would return per candidate)."""
        df = pd.DataFrame({"resume_id": ["R"], "resume_text": [resume_text], **{k: [v] for k, v in known.items()}})
        row = self._parts(self.prepare(df), self.jobs_[job_id]).iloc[0].to_dict()
        row["explanation"] = explain(row)
        return row


def explain(row) -> str:
    """One sentence a recruiter can read: what matched, what is missing, how the experience compares."""
    hit = [s for s in str(row["required_hit"]).split("; ") if s]
    miss = [s for s in str(row["required_missing"]).split("; ") if s]
    n = len(hit) + len(miss)
    yrs = row["years_found"]
    exp = "no years of experience found in the text" if pd.isna(yrs) else f"{yrs:g} years of experience against {row['years_asked']:g} asked"
    miss_txt = f"; missing: {', '.join(miss)}" if miss else ""
    return f"Shows {len(hit)} of {n} must-have skills{miss_txt}; {exp}."


# --------------------------------------------------------------------- measurement (labels used here and nowhere above)
def _gain(h):
    return np.asarray(h, float) - 1.0          # human score 1..5 -> gain 0..4


def ndcg_at_k(human, k=5) -> float:
    g = _gain(human)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((g[:k] * disc[: len(g[:k])]).sum())
    ideal = float((np.sort(g)[::-1][:k] * disc[: min(k, len(g))]).sum())
    return dcg / ideal if ideal > 0 else float("nan")


def _per_job(table: pd.DataFrame, labels: pd.DataFrame, score_col: str, k: int = 5) -> pd.DataFrame:
    """Quality of the ranking inside each job. Scores are only comparable within one job, so every number here is computed per job."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    m = table.merge(labels[["resume_id", "job_id", "human_suitability_score", "shortlist"]], on=["resume_id", "job_id"], how="inner")
    rows = []
    for job, g in m.groupby("job_id"):
        g = g.sort_values([score_col, "resume_id"], ascending=[False, True], kind="mergesort")
        y = (g["shortlist"] == "Y").to_numpy()
        top = y[:k]
        has_both = 0 < y.sum() < len(y)
        rows.append({"job_id": job, "candidates": len(g), "shortlisted_by_humans": int(y.sum()), f"hits_in_top_{k}": int(top.sum()),
                     f"precision_at_{k}": top.mean(), f"max_possible_precision_at_{k}": min(k, int(y.sum())) / k,
                     f"ndcg_at_{k}": ndcg_at_k(g["human_suitability_score"].to_numpy(), k),
                     "recall_of_shortlist_in_top_10": y[:10].sum() / max(int(y.sum()), 1),
                     "roc_auc_shortlist": roc_auc_score(y, g[score_col]) if has_both else float("nan"),
                     "spearman_with_human_score": spearmanr(g[score_col], g["human_suitability_score"])[0]})
    return pd.DataFrame(rows).set_index("job_id")


def ranking_quality(table: pd.DataFrame, labels: pd.DataFrame, score_col: str = "score", k: int = 5) -> dict:
    """Top-k quality of a ranking against the human labels. Every number is computed inside each job and then averaged over the jobs
    (scores are not comparable between jobs, so nothing is pooled across them)."""
    p = _per_job(table, labels, score_col, k)
    n_pairs = len(table.merge(labels[["resume_id", "job_id"]], on=["resume_id", "job_id"]))
    return {f"precision_at_{k}": p[f"precision_at_{k}"].mean(), f"max_possible_precision_at_{k}": p[f"max_possible_precision_at_{k}"].mean(),
            f"ndcg_at_{k}": p[f"ndcg_at_{k}"].mean(), "recall_of_shortlist_in_top_10": p["recall_of_shortlist_in_top_10"].mean(),
            "spearman_per_job_mean": float(p["spearman_with_human_score"].mean()), "spearman_worst_job": float(p["spearman_with_human_score"].min()),
            "roc_auc_per_job_mean": float(p["roc_auc_shortlist"].mean()), "roc_auc_worst_job": float(p["roc_auc_shortlist"].min()),
            "pairs": n_pairs, "jobs": p.shape[0]}


def per_job_table(table: pd.DataFrame, labels: pd.DataFrame, score_col: str = "score", k: int = 5) -> pd.DataFrame:
    return _per_job(table, labels, score_col, k)


def random_baseline(table: pd.DataFrame, labels: pd.DataFrame, k: int = 5, trials: int = 500, seed: int = 0) -> dict:
    """What picking at random would score (average over many shuffles): the number any ranker has to beat."""
    rng = np.random.default_rng(seed)
    t = table[["resume_id", "job_id"]].copy()
    out = []
    for _ in range(trials):
        t["rand"] = rng.random(len(t))
        out.append(ranking_quality(t.assign(score=t["rand"]), labels, "rand", k))
    return {key: float(np.mean([o[key] for o in out])) for key in out[0]}


from contextlib import contextmanager  # noqa: E402


@contextmanager
def without_aliases():
    """Switch the alias table off (sensitivity check: how much do the hand-written spellings matter?). Build and use the ranker inside the block."""
    global ALIASES, _ALIAS_TO_CANON
    saved = ALIASES, _ALIAS_TO_CANON
    ALIASES, _ALIAS_TO_CANON = {}, {}
    try:
        yield
    finally:
        ALIASES, _ALIAS_TO_CANON = saved
