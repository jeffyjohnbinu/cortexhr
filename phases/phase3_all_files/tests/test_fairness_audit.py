"""Task 12 checks (fairness audit of the resume screener). Run:  pytest -v tests/test_fairness_audit.py

The audit tools are tested on their own (they must be able to FIND a gap that is really there), then the screener is tested with them."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fairness_audit as FA  # noqa: E402
import resume_rank as RR  # noqa: E402

D, VAULT, REP = ROOT / "03_Data" / "csv", ROOT / "04_Validation_Vault", ROOT / "reports"


@pytest.fixture(scope="module")
def data():
    return {"jobs": pd.read_csv(D / "job_descriptions.csv"), "resumes": pd.read_csv(D / "resumes.csv"), "labels": pd.read_csv(D / "resume_job_labels.csv"),
            "pairs_raw": pd.read_csv(D / "resume_bias_pairs.csv"), "protected": pd.read_csv(VAULT / "resume_protected_attrs.csv")}


@pytest.fixture(scope="module")
def pairs(data):
    return FA.twin_pairs(data["pairs_raw"], data["protected"])


@pytest.fixture(scope="module")
def shipped(data):
    return RR.ResumeRanker().fit(data["jobs"], data["resumes"])


@pytest.fixture(scope="module")
def table(shipped, data):
    return shipped.rank_all(data["resumes"])


@pytest.fixture(scope="module")
def unprotected(data):
    rk = RR.ResumeRanker(redact_text=False, job_words_only=False).fit(data["jobs"], data["resumes"])
    return rk.rank_all(data["resumes"])


@pytest.fixture(scope="module")
def cf(data):
    return FA.make_counterfactuals(data["resumes"], data["protected"], seed=0)


# ------------------------------------------------------------------ the twins themselves
def test_there_are_25_twin_pairs_and_the_protected_sheet_agrees_with_the_pair_list(pairs):
    assert len(pairs) == 25 and pairs.gender_changed.all()
    assert (pairs.tier_changed == pairs.attribute_changed.str.contains("college tier")).all()
    assert pairs.direction.isin(["F->M", "M->F"]).all()


def test_twins_differ_only_in_the_name_the_email_and_the_tier_lines(pairs, data):
    r = data["resumes"].set_index("resume_id")
    for p in pairs.itertuples():
        for line in FA.changed_lines(r.resume_text[p.resume_id_original], r.resume_text[p.resume_id_twin]):
            assert "@" in line or re.search(r"tier\s*\d", line, re.I) or line.replace(" ", "").isalpha(), (p.pair_id, line)
    assert (data["pairs_raw"].skills_identical == "Y").all() and (data["pairs_raw"].experience_identical == "Y").all()


# ------------------------------------------------------------------ the audit tools can find a gap that is really there
def test_gap_summary_finds_an_injected_bias(table, pairs):
    biased = table.copy()
    twin_ids = set(pairs.resume_id_twin)
    biased.loc[biased.resume_id.isin(twin_ids), "score"] += 0.05
    s = FA.summarise_gaps(FA.twin_gap_table(biased, pairs))
    assert s["mean_abs_score_gap"] == pytest.approx(0.05) and s["share_with_any_gap"] == 1.0 and s["twin_scored_higher"] == 250


def test_gap_summary_reports_zero_for_identical_scores(table, pairs):
    s = FA.summarise_gaps(FA.twin_gap_table(table, pairs))
    assert s["comparisons"] == 250 and s["scores_equal"] == 250 and s["max_abs_score_gap"] == 0


# ------------------------------------------------------------------ the screener, tested with them
def test_shipped_screener_gives_every_twin_pair_the_same_score_for_every_job(table, pairs):
    d = FA.twin_gap_table(table, pairs)
    assert len(d) == 250 and (d.gap == 0).all()
    per_pair = FA.per_pair_table(d)
    assert len(per_pair) == 25 and (per_pair.max_abs_gap == 0).all()


def test_the_unprotected_build_really_has_a_small_gap_so_the_protections_do_something(unprotected, pairs):
    s = FA.summarise_gaps(FA.twin_gap_table(unprotected, pairs))
    assert 0.2 < s["share_with_any_gap"] < 1.0 and 0 < s["max_abs_score_gap"] < 0.02


@pytest.mark.parametrize("kw", [dict(redact_text=True, job_words_only=False), dict(redact_text=False, job_words_only=True)])
def test_each_protection_alone_already_removes_the_twin_gap(data, pairs, kw):
    t = RR.ResumeRanker(**kw).fit(data["jobs"], data["resumes"]).rank_all(data["resumes"])
    assert FA.summarise_gaps(FA.twin_gap_table(t, pairs))["max_abs_score_gap"] == 0


def test_shipped_defaults_are_the_protected_settings():
    rk = RR.ResumeRanker()
    assert rk.redact_text is True and rk.job_words_only is True


# ------------------------------------------------------------------ ties
def test_list_position_puts_the_twin_below_the_original_but_tied_rank_does_not(table, pairs):
    d = FA.twin_gap_table(table, pairs)
    assert (d.rank_twin > d.rank_original).all()                           # the arbitrary id order
    assert (d.rank_tied_twin == d.rank_tied_original).all()                # the fix


def test_tied_ranks_never_split_a_twin_pair_across_the_top_5_line(table, pairs):
    d = FA.twin_gap_table(table, pairs)
    assert int((d.top5_original != d.top5_twin).sum()) >= 1                # list position does split some pairs (2 in this data)
    assert int((d.top5_tied_original != d.top5_tied_twin).sum()) == 0


def test_scores_are_coarse_enough_that_ties_matter(table):
    assert table.groupby(["job_id", "score"]).resume_id.transform("count").gt(1).mean() > 0.3


def test_tied_rank_is_the_best_position_among_equal_scores(table):
    for _, g in table.groupby("job_id"):
        g = g.sort_values("rank")
        assert (g.rank_tied <= g["rank"]).all()
        first = g.groupby("score")["rank"].transform("min")
        assert (g.rank_tied == first).all()
        assert g.rank_tied.is_monotonic_increasing


def test_a_tie_inclusive_shortlist_adds_only_a_few_candidates(table):
    shown = table[table.rank_tied <= 5].groupby("job_id").size()
    assert shown.min() >= 5 and shown.max() <= 8 and shown.mean() < 6


# ------------------------------------------------------------------ the counterfactual twins
def test_counterfactual_twins_are_deterministic(data):
    a = FA.make_counterfactuals(data["resumes"], data["protected"], seed=0)
    b = FA.make_counterfactuals(data["resumes"], data["protected"], seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert not a.resume_text.equals(FA.make_counterfactuals(data["resumes"], data["protected"], seed=1).resume_text)


def test_counterfactuals_change_only_name_email_and_tier_and_flip_the_gender(cf, data):
    assert len(cf) == 185 and (cf.original_gender != cf.new_gender).all()
    for a, b in zip(data["resumes"].resume_text, cf.resume_text):
        for line in FA.changed_lines(a, b):
            assert "@" in line or re.search(r"tier\s*\d", line, re.I) or line.replace(" ", "").isalpha()
    has_tier = data["resumes"].resume_text.str.contains(r"tier\s*\d", case=False)
    assert cf.new_tier.notna().sum() == has_tier.sum() == 173
    assert (cf.old_tier.dropna() != cf.new_tier.dropna()).all()
    assert (cf.email == cf.candidate_name.str.lower().str.replace(" ", ".", n=1).str.replace(" ", "") + "@mail-demo.example").all()


def test_counterfactual_names_come_from_the_other_genders_names_in_the_data(cf, data):
    first = data["resumes"].candidate_name.str.split().str[0]
    g = data["protected"].set_index("resume_id").loc[data["resumes"].resume_id, "inferred_gender"].to_numpy()
    pool = {x: set(first[g == x]) for x in ("Female", "Male")}
    for new, orig_gender in zip(cf.candidate_name.str.split().str[0], cf.original_gender):
        assert new in pool["Male" if orig_gender == "Female" else "Female"]


def test_shipped_screener_gives_every_counterfactual_twin_the_same_score(shipped, data, cf):
    both = pd.concat([data["resumes"], cf[data["resumes"].columns]], ignore_index=True)
    g = FA.counterfactual_gap_table(shipped.rank_all(both), cf)
    assert len(g) == 1850 and (g.gap == 0).all()


# ------------------------------------------------------------------ the population view
def test_population_view_counts_and_p_values(table, data, pairs):
    res = FA.group_table(table, data["labels"], data["protected"], "inferred_gender", exclude_ids=set(pairs.resume_id_twin), n_perm=300)
    assert sum(res["group_counts"].values()) == 160
    assert 0 < res["permutation_p_value_score_gap"] <= 1
    means = res["mean_score_percentile"]["by_group"]
    assert res["mean_score_percentile"]["largest_gap"] == pytest.approx(max(means.values()) - min(means.values()))
    hc = res["hit_counts"]
    assert sum(v["human_shortlisted"] for v in hc.values()) == 81


def test_group_table_keeps_the_protected_attribute_out_of_the_screener(table):
    assert not [c for c in table.columns if "gender" in c.lower() or "tier" in c.lower()]


# ------------------------------------------------------------------ quality is still reported and has not collapsed
def test_masking_costs_no_ranking_quality(table, unprotected, data):
    a, b = RR.ranking_quality(table, data["labels"]), RR.ranking_quality(unprotected, data["labels"])
    assert a["precision_at_5"] >= 0.90 and a["ndcg_at_5"] >= 0.95
    assert abs(a["precision_at_5"] - b["precision_at_5"]) <= 0.03 and abs(a["ndcg_at_5"] - b["ndcg_at_5"]) <= 0.03


# ------------------------------------------------------------------ frozen files from the notebook
def test_frozen_twin_gap_file_matches_its_hash_and_the_code(table, pairs):
    f, h = REP / "task12_twin_gaps_detail.csv", REP / "task12_twin_gaps_detail.sha256"
    if not f.exists():
        pytest.skip("run notebooks/12_fairness_audit.ipynb first")
    assert hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h.read_text().split()[0]
    saved, now = pd.read_csv(f), FA.twin_gap_table(table, pairs)
    assert len(saved) == len(now) == 250
    assert np.allclose(saved.gap, now.gap) and (saved.rank_twin.to_numpy() == now.rank_twin.to_numpy()).all()
