"""Task 11 checks (resume ranking). Run:  pytest -v tests/test_resume_rank.py

Three groups: the pieces (skills, years, redaction), the promise (name, gender, age, college tier never reach the score),
and the quality (the ranking is measured against the human labels, never trained on them)."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import resume_rank as RR  # noqa: E402

D = ROOT / "03_Data" / "csv"
PROTECTED_COLUMNS = ["candidate_name", "email", "city", "college_tier", "highest_education", "current_company", "target_job_family"]


@pytest.fixture(scope="module")
def data():
    return {k: pd.read_csv(D / f) for k, f in [("jobs", "job_descriptions.csv"), ("resumes", "resumes.csv"),
                                               ("labels", "resume_job_labels.csv"), ("twins", "resume_bias_pairs.csv")]}


@pytest.fixture(scope="module")
def ranker(data):
    return RR.ResumeRanker().fit(data["jobs"], data["resumes"])


def _same_ranking(t1, t2):
    """Without the known name/city columns the redaction falls back on patterns; in 4 two-column layouts that leaves a one-word
    difference in the text (tiny score change). The scores must agree to 0.002 and every job's top 5 must be the same people."""
    t2 = t2.loc[t1.index]
    assert (t1 - t2).abs().max() < 0.002
    for job in t1.index.get_level_values("job_id").unique():
        top = lambda t: set(t.xs(job, level="job_id").nlargest(5).index)
        assert top(t1) == top(t2)


@pytest.fixture(scope="module")
def table(ranker, data):
    return ranker.rank_all(data["resumes"])


# ------------------------------------------------------------------ skills
def test_aliases_make_one_skill_out_of_many_spellings():
    assert RR.canon("MS Excel") == RR.canon("excel") == "Excel"
    assert RR.canon("sklearn") == "scikit-learn" and RR.canon("ci cd") == "CI/CD"
    assert RR.canon("Python") == "Python"
    assert RR.split_skills("Python; MS Excel ;  SQL") == ["Python", "Excel", "SQL"] and RR.split_skills(float("nan")) == []


def test_skill_extractor_matches_whole_words_only():
    ex = RR.SkillExtractor(["SQL", "Python", "Excel", "CI/CD", "scikit-learn", "Git"])
    assert ex.extract("I wrote MySQL and PostgreSQL queries") == []                 # SQL inside another word is not SQL
    assert set(ex.extract("Strong in sql, PYTHON and ms excel")) == {"SQL", "Python", "Excel"}
    assert set(ex.extract("built CI/CD with sklearn and Git")) == {"CI/CD", "scikit-learn", "Git"}
    assert ex.extract("digital gitlab") == []                                        # 'git' in 'digital' / 'gitlab' is not Git


def test_skill_dictionary_is_exactly_the_skills_the_jobs_ask_for(ranker, data):
    job_skills = set()
    for col in ("required_skills", "nice_to_have_skills"):
        for cell in data["jobs"][col]:
            job_skills |= set(RR.split_skills(cell))
    assert set(ranker.extractor_.skills) == job_skills


def test_extracted_skills_agree_with_the_skills_column_most_of_the_time(ranker, data):
    """The skills column is only the yardstick here (restricted to the dictionary); it is not part of the dictionary."""
    prep = ranker.prepare(data["resumes"])
    dic = set(ranker.extractor_.skills)
    truth = data["resumes"]["skills"].map(lambda c: set(RR.split_skills(c)) & dic)
    tp = sum(len(set(a) & b) for a, b in zip(prep.skills, truth))
    precision = tp / sum(len(a) for a in prep.skills)
    recall = tp / sum(len(b) for b in truth)
    assert precision > 0.90 and recall > 0.95


def test_years_come_from_the_summary_then_from_the_job_spans():
    assert RR.extract_years("Experienced engineer with 4.8 years of experience. blah") == 4.8
    assert RR.extract_years("EXPERIENCE\nAnalyst, Acme (2.2 yrs)\nAnalyst, Beta (1 yrs)") == 3.2
    assert RR.extract_years("no numbers here") is None


def test_years_found_equal_the_years_column_for_every_resume(ranker, data):
    prep = ranker.prepare(data["resumes"])
    assert prep.years.notna().all()
    assert np.allclose(prep.years, data["resumes"]["total_experience_years"])


# ------------------------------------------------------------------ redaction
def test_redact_removes_email_name_city_tier_gender_and_age_words_but_keeps_skills():
    raw = ("Ms. Anita Rao\nPune | anita.rao@mail.example\n\nSUMMARY\nShe has 5 years of experience. Born in 1990, age: 34. "
           "Skills: Python, MS Office.\nEDUCATION\nB.Tech, Tier 1 institution, IIT Madras")
    out = RR.redact(raw, name="Anita Rao", email="anita.rao@mail.example", city="Pune")
    low = out.lower()
    for bad in ("anita", "rao", "pune", "@", "tier", "institution", "iit", "born", "age:", "she ", "ms."):
        assert bad not in low, bad
    assert "Python" in out and "MS Office" in out and "5 years of experience" in out


def test_redact_without_known_values_still_cuts_the_name_line_and_email():
    out = RR.redact("PRIYA PAWAR\nMUMBAI | PRIYA.PAWAR@MAIL-DEMO.EXAMPLE\n\nSKILLS\nGST, TALLY")
    assert "PRIYA" not in out and "@" not in out and "GST" in out and "TALLY" in out


def test_no_name_email_city_or_tier_survives_in_any_scoring_text(ranker, data):
    prep = ranker.prepare(data["resumes"])
    r = data["resumes"]
    for text, name, email, city in zip(prep.text, r.candidate_name, r.email, r.city):
        low = text.lower()
        assert "@" not in text and "tier" not in low and "institution" not in low
        assert email.lower() not in low and city.lower() not in low
        for part in name.split():
            assert not re.search(r"(?<![a-z])" + re.escape(part.lower()) + r"(?![a-z])", low), (name, part)


# ------------------------------------------------------------------ employer and education information stays out of the score
def test_redact_removes_employer_and_education_but_keeps_the_years_and_the_skills():
    raw = ("SUMMARY\nAnalyst with 4 years of experience.\nEXPERIENCE\nData Analyst, Harbor Analytics (1.8 yrs)\n- Built dashboards\n"
           "BI Developer | Orion Infotech (2.2 yrs)\n\nSKILLS\nSQL, Python\n\nEDUCATION\nM.Sc Statistics, Tier 2 institution\n\nCERTIFICATIONS\nTableau Certified")
    out = RR.redact(raw)
    for bad in ("Harbor", "Orion", "Statistics", "M.Sc", "Tier", "institution"):
        assert bad not in out, bad
    assert "Data Analyst" in out and "BI Developer" in out and "SQL, Python" in out and "Tableau Certified" in out
    assert RR.extract_years(out) == 4.0 and RR.extract_years(out.replace("4 years of experience", "")) == 4.0


def test_degree_or_company_words_do_not_count_as_skills():
    ex = RR.SkillExtractor(["Statistics", "Analytics", "SQL"])
    text = "EXPERIENCE\nAnalyst, Harbor Analytics (2 yrs)\n\nSKILLS\nSQL\n\nEDUCATION\nM.Sc Statistics, Tier 2 institution\n"
    assert ex.extract(text) == ["Analytics", "SQL", "Statistics"] or set(ex.extract(text)) == {"Analytics", "SQL", "Statistics"}   # before redaction they would count
    assert ex.extract(RR.redact(text)) == ["SQL"]


def test_no_company_or_degree_text_survives_in_any_scoring_text(ranker, data):
    prep = ranker.prepare(data["resumes"])
    companies = set(data["resumes"].current_company)
    degrees = set(data["resumes"].highest_education)
    for text in prep.text:
        low = text.lower()
        assert not any(c.lower() in low for c in companies)
        assert not any(d.lower() in low for d in degrees if len(d) > 5)


def test_score_does_not_change_when_employers_and_degrees_are_swapped(ranker, data):
    r = data["resumes"]
    companies = sorted(set(r.current_company))
    degrees = sorted(set(r.highest_education))
    rot = lambda vals, v: vals[(vals.index(v) + 1) % len(vals)]
    new_text = []
    for text, deg in zip(r.resume_text, r.highest_education):
        for c in companies:                                     # every employer in the text becomes the next company in the list
            text = re.sub(re.escape(c), "@@" + rot(companies, c), text, flags=re.I)
        text = text.replace("@@", "")
        new_text.append(re.sub(re.escape(deg), rot(degrees, deg), text, flags=re.I))
    changed = r.assign(resume_text=new_text)
    assert sum(a != b for a, b in zip(changed.resume_text, r.resume_text)) > 150          # the swap really touched almost every resume
    t1 = ranker.rank_all(r).set_index(["resume_id", "job_id"]).score
    t2 = ranker.rank_all(changed).set_index(["resume_id", "job_id"]).score
    assert np.array_equal(t1.to_numpy(), t2.loc[t1.index].to_numpy())


def test_similarity_counts_only_words_that_stand_in_a_job(ranker, data):
    job_text = " ".join(j.query for j in ranker.jobs_.values()).lower()
    vocab = ranker.tfidf_.vocabulary_
    assert all(all(w in job_text for w in term.split()) for term in vocab)
    for resume_only in ("harbor", "bytewave", "crestline", "tier", "institution", "keerthi", "patel", "mumbai"):
        assert resume_only not in vocab


def test_text_similarity_normaliser_comes_from_unlabelled_text_only(data):
    a = RR.ResumeRanker().fit(data["jobs"], data["resumes"][["resume_id", "resume_text"]])
    b = RR.ResumeRanker().fit(data["jobs"], data["resumes"])
    assert a.similarity_full_ == pytest.approx(b.similarity_full_) and 0.05 < a.similarity_full_ < 1


# ------------------------------------------------------------------ the promise: protected information never reaches the score
def test_score_does_not_change_when_name_city_email_and_college_are_swapped(ranker, data):
    r = data["resumes"].copy()
    rng = np.random.default_rng(3)
    shuffled = r.copy()
    for col in ("candidate_name", "email", "city", "college_tier"):
        shuffled[col] = rng.permutation(r[col].to_numpy())
    new_text = []
    for (_, a), (_, b) in zip(r.iterrows(), shuffled.iterrows()):
        t = a.resume_text
        for col in ("candidate_name", "email", "city"):
            t = re.sub(re.escape(str(a[col])), str(b[col]), t, flags=re.I)
        t = re.sub(r"Tier \d", str(b.college_tier), t, flags=re.I)
        new_text.append(t)
    changed = shuffled.assign(resume_text=new_text)
    assert not changed.resume_text.equals(r.resume_text)
    t1 = ranker.rank_all(r).set_index(["resume_id", "job_id"]).score
    t2 = ranker.rank_all(changed).set_index(["resume_id", "job_id"]).score
    assert np.allclose(t1, t2.loc[t1.index])


def test_score_needs_no_protected_or_answer_key_column_at_all(ranker, data):
    only_text = data["resumes"][["resume_id", "resume_text"]]
    t_text = ranker.rank_all(only_text).set_index(["resume_id", "job_id"]).score
    t_all = ranker.rank_all(data["resumes"]).set_index(["resume_id", "job_id"]).score
    _same_ranking(t_text, t_all)


def test_fit_does_not_read_labels_or_protected_columns(data):
    cols = ["resume_id", "resume_text"]
    a = RR.ResumeRanker().fit(data["jobs"], data["resumes"][cols])
    b = RR.ResumeRanker().fit(data["jobs"], data["resumes"])
    ta = a.rank_all(data["resumes"][cols]).set_index(["resume_id", "job_id"]).score
    tb = b.rank_all(data["resumes"]).set_index(["resume_id", "job_id"]).score
    _same_ranking(ta, tb)


def test_the_resumes_skills_column_has_no_influence_on_fit_or_score(data):
    """Same resumes, skills column deleted, or filled with nonsense: identical dictionary and identical scores (to the last digit)."""
    base = RR.ResumeRanker().fit(data["jobs"], data["resumes"]).rank_all(data["resumes"]).set_index(["resume_id", "job_id"]).score
    for variant in (data["resumes"].drop(columns=["skills"]), data["resumes"].assign(skills="Quantum Cooking; Underwater Welding; Python")):
        rk = RR.ResumeRanker().fit(data["jobs"], variant)
        assert "Underwater Welding" not in rk.extractor_.skills and "Quantum Cooking" not in rk.extractor_.skills
        t = rk.rank_all(variant).set_index(["resume_id", "job_id"]).score
        assert np.array_equal(base.to_numpy(), t.loc[base.index].to_numpy())


def test_bias_twins_get_identical_scores_for_every_job(table, data):
    t = table.pivot(index="resume_id", columns="job_id", values="score")
    tw = data["twins"]
    assert len(tw) == 25
    for a, b in zip(tw.resume_id_original, tw.resume_id_twin):
        assert np.allclose(t.loc[a], t.loc[b]), (a, b)


def test_experience_counts_up_to_what_the_job_asks_and_not_beyond(ranker):
    text = "SUMMARY\nEngineer with {y} years of experience. Python, SQL, REST APIs, Git, Data Structures.\nSKILLS\nPython, SQL, REST APIs, Git, Data Structures"
    low, at, high = (ranker.score_pair(text.format(y=y), "J01") for y in (0.5, 2, 25))
    assert low["score"] < at["score"] == high["score"]


def test_weights_add_up_to_one_and_no_weight_is_given_to_a_protected_thing():
    assert abs(sum(RR.WEIGHTS.values()) - 1) < 1e-9
    assert set(RR.WEIGHTS) == {"required", "nice", "similarity", "experience"}


# ------------------------------------------------------------------ the ranking itself
def test_ranks_run_from_1_to_n_for_each_job_and_scores_are_between_0_and_1(table, data):
    assert set(table.job_id) == set(data["jobs"].job_id)
    for _, g in table.groupby("job_id"):
        assert list(g["rank"]) == list(range(1, len(g) + 1))
        assert g["score"].is_monotonic_decreasing
    assert table.score.between(0, 1).all() and len(table) == 185 * 10


def test_ranking_is_deterministic(ranker, data):
    a = ranker.rank_job("J04", data["resumes"])
    b = ranker.rank_job("J04", data["resumes"])
    pd.testing.assert_frame_equal(a, b)


def test_a_clearly_matching_resume_beats_a_clearly_unrelated_one(ranker):
    good = "SUMMARY\nMl engineer with 4 years of experience.\nSKILLS\nPython, Machine Learning, scikit-learn, SQL, Model Deployment, Docker"
    bad = "SUMMARY\nAccountant with 4 years of experience.\nSKILLS\nTally, GST, Bookkeeping, Excel"
    assert ranker.score_pair(good, "J04")["score"] > ranker.score_pair(bad, "J04")["score"] + 0.4


def test_explanation_is_a_plain_sentence_a_recruiter_can_read(ranker):
    row = ranker.score_pair("SUMMARY\nEngineer with 1 years of experience.\nSKILLS\nPython, SQL", "J01")
    s = row["explanation"]
    assert "2 of 5" in s and "missing:" in s and "1 years of experience against 2 asked" in s
    assert "_" not in s and not any(w in s.lower() for w in ("tfidf", "cosine", "vector"))


def test_ndcg_is_one_for_a_perfect_order_and_lower_for_a_bad_one():
    assert RR.ndcg_at_k([5, 4, 3, 2, 1, 1], 5) == pytest.approx(1.0)
    assert RR.ndcg_at_k([1, 1, 2, 3, 4, 5], 5) < 0.6


# ------------------------------------------------------------------ quality, measured against the human labels
def test_ranking_quality_is_far_above_random_and_far_above_years_alone(table, data, ranker):
    q = RR.ranking_quality(table, data["labels"])
    rnd = RR.random_baseline(table, data["labels"], trials=60)
    assert q["precision_at_5"] >= 0.85 and q["ndcg_at_5"] >= 0.90 and q["roc_auc_per_job_mean"] >= 0.95 and q["roc_auc_worst_job"] >= 0.90
    assert 0.10 < rnd["precision_at_5"] < 0.25                                       # random is about the shortlist rate (95 of 555)
    years_only = RR.ResumeRanker(weights=dict(required=0, nice=0, similarity=0, experience=1)).fit(data["jobs"], data["resumes"]).rank_all(data["resumes"])
    assert RR.ranking_quality(years_only, data["labels"])["precision_at_5"] < q["precision_at_5"] - 0.4


def test_per_job_table_has_one_row_per_job_and_never_beats_the_best_possible(table, data):
    p = RR.per_job_table(table, data["labels"])
    assert len(p) == 10
    assert (p["precision_at_5"] <= p["max_possible_precision_at_5"] + 1e-9).all()
    assert p["roc_auc_shortlist"].between(0, 1).all() and p["spearman_with_human_score"].between(-1, 1).all()


def test_headline_numbers_are_the_means_of_the_per_job_numbers(table, data):
    q, p = RR.ranking_quality(table, data["labels"]), RR.per_job_table(table, data["labels"])
    assert q["roc_auc_per_job_mean"] == pytest.approx(p["roc_auc_shortlist"].mean())
    assert q["spearman_per_job_mean"] == pytest.approx(p["spearman_with_human_score"].mean())
    assert q["spearman_worst_job"] == pytest.approx(p["spearman_with_human_score"].min())


def test_auc_and_spearman_are_not_pooled_across_jobs():
    """Two jobs, each ranked perfectly inside itself, but job B's scores are all lower than job A's. Pooled AUC would be below 1; per job it is 1."""
    ids = [f"R{i}" for i in range(6)]
    table = pd.DataFrame({"resume_id": ids * 2, "job_id": ["A"] * 6 + ["B"] * 6, "score": [0.9, 0.8, 0.7, 0.3, 0.2, 0.1] + [0.29, 0.28, 0.27, 0.03, 0.02, 0.01]})
    labels = pd.DataFrame({"resume_id": ids * 2, "job_id": ["A"] * 6 + ["B"] * 6, "human_suitability_score": [5, 4, 4, 2, 1, 1] * 2,
                           "shortlist": ["Y", "Y", "Y", "N", "N", "N"] * 2})
    q = RR.ranking_quality(table, labels)
    assert q["roc_auc_per_job_mean"] == pytest.approx(1.0) and q["spearman_per_job_mean"] > 0.95
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(labels["shortlist"] == "Y", table["score"]) < 0.95             # what pooling would have reported (0.92)


def test_the_labels_are_not_needed_to_build_the_ranking(data):
    assert "labels" not in RR.ResumeRanker.fit.__code__.co_varnames and "labels" not in RR.ResumeRanker.rank_all.__code__.co_varnames



def test_tied_rank_gives_equal_scores_an_equal_rank_and_never_a_worse_one_than_list_position(table):
    assert "rank_tied" in table.columns
    for _, g in table.groupby("job_id"):
        assert (g.rank_tied <= g["rank"]).all()
        assert g.groupby("score").rank_tied.nunique().eq(1).all()


def test_the_audit_variants_are_off_by_default_and_change_the_scores(ranker, data):
    unprotected = RR.ResumeRanker(redact_text=False, job_words_only=False).fit(data["jobs"], data["resumes"])
    a = ranker.rank_all(data["resumes"]).set_index(["resume_id", "job_id"]).score
    b = unprotected.rank_all(data["resumes"]).set_index(["resume_id", "job_id"]).score
    assert not np.allclose(a, b.loc[a.index])

# ------------------------------------------------------------------ frozen files from the notebook
def test_frozen_ranking_file_matches_its_saved_hash_and_the_code():
    f, h = ROOT / "reports" / "task11_ranking_frozen.csv", ROOT / "reports" / "task11_ranking_frozen.sha256"
    if not f.exists():
        pytest.skip("run notebooks/11_resume_ranking.ipynb first")
    raw = f.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == h.read_text().split()[0]


def test_frozen_ranking_equals_the_ranking_the_code_makes_now(table):
    f = ROOT / "reports" / "task11_ranking_frozen.csv"
    if not f.exists():
        pytest.skip("run notebooks/11_resume_ranking.ipynb first")
    saved = pd.read_csv(f)
    now = table[["resume_id", "job_id", "rank", "score"]]
    m = saved.merge(now, on=["resume_id", "job_id"], suffixes=("_saved", "_now"))
    assert len(m) == len(now) == len(saved)
    assert (m["rank_saved"] == m["rank_now"]).all() and np.allclose(m["score_saved"], m["score_now"], atol=1e-4)
