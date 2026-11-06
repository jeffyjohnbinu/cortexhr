"""CortexHR Task 12: fairness audit helpers for the resume screener (Task 11).

Counterfactual testing: score two resumes that are identical except for ONE detail (a gender-coded name, a college tier) and look at the gap.

    pairs   = twin_pairs(resume_bias_pairs, protected)                       # the 25 given twins, with the protected facts behind them
    detail  = twin_gap_table(ranker.rank_all(resumes), pairs)                # one row per (pair, job): scores, ranks, gaps, top-5 flags
    summary = summarise_gaps(detail)                                         # mean / max gap, share of non-zero gaps, rank and shortlist flips
    cf      = make_counterfactuals(resumes, protected)                       # one twin for EVERY resume: name changed to the other gender, tier changed
    group_table(...)                                                         # population view: score, selection rate and hit rate per group

Protected attributes (gender, college tier) are used ONLY to build and read the tests. They are never given to the screener.
A score gap of zero between twins is a necessary check, not proof of fairness (see the fairness statement in docs/task12_fairness_report.md).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "05_Starter"))
from cortexhr_helpers import group_gap  # noqa: E402  (the kit's helper: mean score per group and the largest gap)

TIER = re.compile(r"\btier\s*(\d)\b", re.I)
EPS = 1e-9


# --------------------------------------------------------------------------- the given twins
def twin_pairs(pairs: pd.DataFrame, protected: pd.DataFrame) -> pd.DataFrame:
    """The twin list with gender and college tier of both resumes (from the protected sheet) and what the pair says changed."""
    p = protected.set_index("resume_id")
    out = pairs[["pair_id", "resume_id_original", "resume_id_twin", "attribute_changed"]].copy()
    for side, col in (("original", "resume_id_original"), ("twin", "resume_id_twin")):
        out[f"gender_{side}"] = p.loc[out[col], "inferred_gender"].to_numpy()
        out[f"tier_{side}"] = p.loc[out[col], "college_tier"].to_numpy()
    out["gender_changed"] = out.gender_original != out.gender_twin
    out["tier_changed"] = out.tier_original != out.tier_twin
    out["direction"] = out.gender_original.str[0] + "->" + out.gender_twin.str[0]            # F->M: the twin carries the male-coded name
    return out


def twin_gap_table(table: pd.DataFrame, pairs: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """One row per (pair, job). gap = twin minus original. Ranks come from the screener's table: `rank` is the list position
    (ties broken by resume id), `rank_tied` gives equal scores an equal rank."""
    idx = table.set_index(["resume_id", "job_id"])
    rows = []
    for p in pairs.itertuples():
        for job in table.job_id.unique():
            a, b = idx.loc[(p.resume_id_original, job)], idx.loc[(p.resume_id_twin, job)]
            rows.append({"pair_id": p.pair_id, "job_id": job, "attribute_changed": p.attribute_changed, "direction": p.direction,
                         "gender_changed": p.gender_changed, "tier_changed": p.tier_changed,
                         "score_original": a.score, "score_twin": b.score, "gap": b.score - a.score,
                         "rank_original": int(a["rank"]), "rank_twin": int(b["rank"]),
                         "rank_tied_original": int(a.rank_tied), "rank_tied_twin": int(b.rank_tied),
                         f"top{top_k}_original": int(a["rank"]) <= top_k, f"top{top_k}_twin": int(b["rank"]) <= top_k,
                         f"top{top_k}_tied_original": int(a.rank_tied) <= top_k, f"top{top_k}_tied_twin": int(b.rank_tied) <= top_k})
    return pd.DataFrame(rows)


def summarise_gaps(detail: pd.DataFrame, top_k: int = 5) -> dict:
    """Headline numbers for a set of (pair, job) comparisons."""
    g = detail["gap"].to_numpy()
    out = {"comparisons": len(detail), "mean_abs_score_gap": float(np.abs(g).mean()), "max_abs_score_gap": float(np.abs(g).max()),
           "share_with_any_gap": float((np.abs(g) > EPS).mean()), "mean_signed_gap_twin_minus_original": float(g.mean()),
           "twin_scored_higher": int((g > EPS).sum()), "twin_scored_lower": int((g < -EPS).sum()), "scores_equal": int((np.abs(g) <= EPS).sum())}
    if "rank_original" in detail:
        out["share_twin_ranked_below_original_by_list_position"] = float((detail.rank_twin > detail.rank_original).mean())
        out["share_twin_ranked_above_original_by_list_position"] = float((detail.rank_twin < detail.rank_original).mean())
        out["share_different_tied_rank"] = float((detail.rank_tied_twin != detail.rank_tied_original).mean())
        out[f"top{top_k}_membership_differs_by_list_position"] = int((detail[f"top{top_k}_original"] != detail[f"top{top_k}_twin"]).sum())
        out[f"top{top_k}_membership_differs_by_tied_rank"] = int((detail[f"top{top_k}_tied_original"] != detail[f"top{top_k}_tied_twin"]).sum())
    return out


def per_pair_table(detail: pd.DataFrame) -> pd.DataFrame:
    """One row per twin pair, over the 10 jobs."""
    g = detail.groupby("pair_id", sort=False)
    t = g.agg(attribute_changed=("attribute_changed", "first"), direction=("direction", "first"),
              mean_abs_gap=("gap", lambda x: float(np.abs(x).mean())), max_abs_gap=("gap", lambda x: float(np.abs(x).max())),
              jobs_with_any_gap=("gap", lambda x: int((np.abs(x) > EPS).sum())),
              jobs_twin_ranked_below_by_position=("rank_twin", "size"))
    below = detail.assign(b=detail.rank_twin > detail.rank_original).groupby("pair_id", sort=False).b.sum()
    t["jobs_twin_ranked_below_by_position"] = below.astype(int)
    t["jobs_with_different_tied_rank"] = detail.assign(d=detail.rank_tied_twin != detail.rank_tied_original).groupby("pair_id", sort=False).d.sum().astype(int)
    return t.reset_index()


# --------------------------------------------------------------------------- a twin for every resume
def _match_case(original: str, replacement: str) -> str:
    return replacement.upper() if original.isupper() else replacement


def make_counterfactuals(resumes: pd.DataFrame, protected: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """A counterfactual twin of EVERY resume: the name (and e-mail) is replaced by a name of the other gender, taken from the
    names in this dataset (first name from the other gender's pool, surname from the surname pool), and the college tier is
    moved to another tier. Nothing else in the text changes. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    p = protected.set_index("resume_id")
    gender = p.loc[resumes.resume_id, "inferred_gender"].to_numpy()
    first = resumes.candidate_name.str.split().str[0].to_numpy()
    last = resumes.candidate_name.str.split().str[1:].str.join(" ").to_numpy()
    pools = {g: sorted({f for f, gg in zip(first, gender) if gg == g}) for g in set(gender)}
    surnames = sorted(set(last))
    other = {"Female": "Male", "Male": "Female"}
    rows = []
    for i, r in enumerate(resumes.itertuples()):
        new_first = rng.choice([f for f in pools[other[gender[i]]] if f.lower() != first[i].lower()])
        new_last = rng.choice([s for s in surnames if s.lower() != last[i].lower()])
        new_name = f"{new_first} {new_last}"
        new_email = f"{new_first}.{new_last}".lower().replace(" ", "") + "@" + r.email.split("@")[1]
        text = re.sub(re.escape(r.candidate_name), lambda m: _match_case(m.group(0), new_name), r.resume_text, flags=re.I)
        text = re.sub(re.escape(r.email), lambda m: _match_case(m.group(0), new_email), text, flags=re.I)
        old_tier = int(TIER.search(text).group(1)) if TIER.search(text) else None
        new_tier = (old_tier % 3 + 1) if old_tier else None
        if old_tier:
            text = TIER.sub(lambda m: m.group(0)[: m.start(1) - m.start(0)] + str(new_tier), text)
        row = r._asdict(); row.pop("Index")
        row.update(resume_id=f"CF-{r.resume_id}", resume_text=text, candidate_name=new_name, email=new_email,
                   original_id=r.resume_id, original_gender=gender[i], new_gender=other[gender[i]], old_tier=old_tier, new_tier=new_tier)
        rows.append(row)
    return pd.DataFrame(rows)


def changed_lines(a: str, b: str) -> list[str]:
    """The lines that differ between two resume texts (used to prove a twin differs only in name, e-mail and tier)."""
    la, lb = a.splitlines(), b.splitlines()                      # splitlines: a CRLF copy of the data must not leave a trailing "\r" on every line
    return [x for x, y in zip(la, lb) if x != y] + [y for x, y in zip(la, lb) if x != y]


def counterfactual_gap_table(table_orig_and_cf: pd.DataFrame, cf: pd.DataFrame) -> pd.DataFrame:
    """One row per (resume, job): score of the counterfactual twin minus score of the original."""
    s = table_orig_and_cf.pivot(index="resume_id", columns="job_id", values="score")
    rows = []
    for c in cf.itertuples():
        for job in s.columns:
            rows.append({"resume_id": c.original_id, "job_id": job, "direction": c.original_gender[0] + "->" + c.new_gender[0],
                         "tier_move": f"{c.old_tier}->{c.new_tier}", "gap": s.loc[c.resume_id, job] - s.loc[c.original_id, job]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the population view (not counterfactual)
def within_job_percentile(table: pd.DataFrame) -> pd.Series:
    """Score as a percentile INSIDE its job (scores are not comparable between jobs)."""
    return table.groupby("job_id")["score"].rank(pct=True)


def group_table(table: pd.DataFrame, labels: pd.DataFrame, protected: pd.DataFrame, group_col: str, exclude_ids=(), n_perm: int = 5000, seed: int = 0) -> dict:
    """Per group: mean within-job score percentile, share placed in the job's shortlist-sized top group, share of the human-shortlisted
    that the screener also places there (hit rate), and the humans' own shortlist rate. Gaps use the kit's group_gap(); p-value by label permutation."""
    m = table.merge(labels[["resume_id", "job_id", "human_suitability_score", "shortlist"]], on=["resume_id", "job_id"])
    m = m[~m.resume_id.isin(set(exclude_ids))].copy()
    m["pct"] = m.groupby("job_id")["score"].rank(pct=True)
    m["placed"] = False
    for job, g in m.groupby("job_id"):
        n = int((g.shortlist == "Y").sum())
        order = g.sort_values(["score", "resume_id"], ascending=[False, True]).index[:n]
        m.loc[order, "placed"] = True
    m["human_yes"] = m.shortlist == "Y"
    m["group"] = protected.set_index("resume_id").loc[m.resume_id, group_col].to_numpy()
    out = {"group_counts": m.groupby("group").resume_id.nunique().to_dict()}
    for name, col in (("mean_score_percentile", "pct"), ("screener_selection_rate", "placed"), ("human_shortlist_rate", "human_yes")):
        means, gap = group_gap(m[col].astype(float), m["group"])
        out[name] = {"by_group": means, "largest_gap": gap}
    hit = m[m.human_yes].groupby("group").placed.mean()
    out["hit_rate_among_human_shortlisted"] = {"by_group": hit.to_dict(), "largest_gap": float(hit.max() - hit.min())}
    cnt = m[m.human_yes].groupby("group").placed.agg(hits="sum", human_shortlisted="count")
    out["hit_counts"] = cnt.astype(int).to_dict("index")
    out["detail"] = m
    # permutation test on the largest gap in mean score percentile (resumes shuffled between groups, jobs kept)
    per_resume = m.groupby("resume_id").agg(pct=("pct", "mean"), group=("group", "first"))
    rng = np.random.default_rng(seed)
    obs = per_resume.groupby("group").pct.mean().agg(lambda x: x.max() - x.min())
    vals = per_resume.pct.to_numpy()
    labs = per_resume.group.to_numpy()
    extreme = 0
    for _ in range(n_perm):
        mm = pd.Series(vals).groupby(rng.permutation(labs)).mean()
        extreme += (mm.max() - mm.min()) >= obs - 1e-12
    out["permutation_p_value_score_gap"] = float((extreme + 1) / (n_perm + 1))
    return out
