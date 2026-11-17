"""CortexHR Task 14: explained attrition risk for the 430 active employees, built on model attrition-v2 (Task 13).

    bundle = A.load_bundle("models/attrition-v2/model.joblib")
    rows   = pd.read_csv("03_Data/csv/attrition_scoring_2026.csv", parse_dates=["observation_date"])
    report, detail, pack = build_risk_report(bundle, rows)      # report has exactly the columns of sample_attrition_risk

What this file does
1. Scores the rows with the saved model (calibrated probability) and cuts the risk bands with the kit's risk_bands().
2. Explains every score with SHAP: how far each input pushed this person's *reported* score (the calibrated probability) away from a typical
   current employee. The Shapley values are computed exactly for this model (see exact_shap) and checked against shap.TreeExplainer; the
   contributions add up to the reported score on the log-odds scale (reported score = sigmoid(base + sum of contributions)).
   The 59 model columns are joined into 20 driver groups (17 can be shown as reasons, 3 never are): for example the 10 one-hot department
   columns become "department" and engagement score + its 'no survey answer' flag become "engagement".
3. Shows the 3 largest drivers per person as one plain sentence each, in a lookup (REASON_BUILDERS) that anyone can read and change.
   A sentence must reflect the columns that actually carry the effect: each builder reads every field its driver is made of (flags aside),
   and `columns_1..3` in the detail file lists the model columns behind each reason (tests check both).
   Some drivers are never shown as a reason (SUPPRESSED): they are used by the model but could point HR at age, health or family
   circumstances, or at where a person lives or studied. The next driver is shown instead and the swap is counted.

Rules this file keeps
- The explanation is of the model, not of the person: a reason is "this input moved the score", never "this is why the person will leave".
- The score, the bands and the reasons all come from the same saved model; nothing is retrained here and no label is read.
- Gender, age and college tier are never read here (they live only in 04_Validation_Vault and are used in tests/notebook checks).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "05_Starter")]
import attrition_model as A  # noqa: E402
from cortexhr_helpers import risk_bands  # noqa: E402  (the company rule: High = top 10%, Medium = next 20%, Low = the rest)

VERSION = A.VERSION
TOP_K = 3
BIG_EFFECT, SMALL_EFFECT = 0.30, 0.10   # size of one reason in log-odds OF THE REPORTED SCORE: "a lot" from 0.30, "a little" below 0.10 (docs/task14_risk_report.md)
EDGE_RANKS = 8          # Task 13: random changes to the training set moved about 8 of the 43 High-band people, so ranks within 8 of a cut-off are 'uncertain'
OUTPUT_COLUMNS = ["prediction_id", "employee_id", "department_id", "as_of_date", "risk_score_12m", "risk_band",
                  "top_reason_1", "top_reason_2", "top_reason_3", "model_version", "model_note"]
MODEL_NOTE = (f"{VERSION}: risk_score_12m is the model's estimated chance (0 to 1) of leaving within 12 months, for ranking and discussion, not a promise. "
              "It is a support signal for HR that needs human review before any action, never a decision. "
              "Reasons show what moved this score compared with a typical employee, not certainty or cause. "
              "Bands: High = top 10%, Medium = next 20%.")

# ----------------------------------------------------------------------------- drivers: the 59 model columns joined into readable groups
# group -> (exact column names, name prefixes of one-hot columns)
GROUPS: dict[str, tuple[list[str], list[str]]] = {
    "engagement": (["last_engagement_score", "no_survey_response"], []),
    "manager_changes": (["manager_changes_12m"], []),
    "pay_raise": (["months_since_last_raise", "raise_drought_ratio", "no_raise_yet", "raises_received", "last_raise_pct"], []),
    "promotion": (["months_since_last_promotion", "promotions_received", "never_promoted"], []),
    "pay_level": (["comp_ratio", "annual_fixed_pay"], []),
    "performance": (["last_performance_rating", "not_appraised"], []),
    "tenure": (["tenure_months"], []),
    "department": (["dept_attrition_rate_prior_12m"], ["department_id_"]),
    "work_setup": (["wfh_share_3m"], ["work_mode_"]),
    "commute": (["commute_distance_km"], []),
    "job_level": (["job_level"], []),
    "internal_transfers": (["internal_transfers"], []),
    "training": (["training_hours_12m"], []),
    "punctuality": (["late_arrivals_3m"], []),
    "work_hours": (["avg_overtime_hours_per_month_3m", "avg_hours_worked_3m"], []),
    "employment_type": ([], ["employment_type_"]),
    "previous_employers": (["previous_employers_count"], []),
    # used by the model, never shown as a reason (see SUPPRESSED)
    "experience": (["total_experience_years"], []),
    "absence_and_leave": (["attendance_rate_3m", "unpaid_leave_days_6m", "paid_leave_days_6m"], []),
    "personal_background": ([], ["work_location_", "education_level_"]),
}
SUPPRESSED = {
    "experience": "years of experience track age almost one to one (correlation 0.98 with age among the scored employees whose age is on file)",
    "absence_and_leave": "attendance and leave days can reflect illness, pregnancy or family care, which a number cannot tell apart",
    "personal_background": "where a person works or what they studied is not something HR can act on and can stand in for personal background",
}
GROUP_ORDER = list(GROUPS)
SHOWN_GROUPS = [g for g in GROUP_ORDER if g not in SUPPRESSED]


def column_groups(names) -> dict[str, str]:
    return dict(_column_groups(tuple(names)))


@lru_cache(maxsize=8)
def _column_groups(names: tuple) -> dict[str, str]:
    """model column -> driver group. Every column must land in exactly one group (a test checks this for the saved model)."""
    out: dict[str, str] = {}
    for c in names:
        hits = [g for g, (exact, prefix) in GROUPS.items() if c in exact or any(c.startswith(p) for p in prefix)]
        if len(hits) != 1:
            raise ValueError(f"model column {c!r} belongs to {len(hits)} groups: {hits}")
        out[c] = hits[0]
    return out


ONE_HOT_SOURCES = {"department_id_": "department_id", "work_location_": "work_location", "work_mode_": "work_mode",
                    "employment_type_": "employment_type", "education_level_": "education_level"}
FLAG_FIELDS = {"no_raise_yet", "never_promoted", "not_appraised", "no_survey_response"}   # 'blank' markers: the sentence says it through the blank itself


def source_field(column: str) -> str:
    """The field of the person's own table (display_values) a model column was made from (one-hot columns map back to their field)."""
    for prefix, field in ONE_HOT_SOURCES.items():
        if column.startswith(prefix):
            return field
    return column


def driver_fields(group: str, names) -> set[str]:
    """Fields a sentence for this driver group may read: the source fields of the model columns that belong to it."""
    return {source_field(c) for c, g in column_groups(names).items() if g == group}


def driver_evidence(sv: np.ndarray, names, group: str, i: int, top: int = 3) -> str:
    """The model columns that carry a driver's effect for person i, largest first, with their signed effect: the audit trail of a reason."""
    cols = [k for k, c in enumerate(names) if column_groups(names)[c] == group]
    order = sorted(cols, key=lambda k: -abs(sv[i, k]))[:top]
    return "; ".join(f"{names[k]}={sv[i, k]:+.3f}" for k in order)


# ----------------------------------------------------------------------------- SHAP
def _tree_value(node, get):
    """Output of one LightGBM tree (numeric splits, go left when x <= threshold) for hybrid rows; get(feature) gives that feature's values."""
    if "leaf_value" in node:
        return np.float64(node["leaf_value"])
    left = get(node["split_feature"]) <= node["threshold"]
    return np.where(left, _tree_value(node["left_child"], get), _tree_value(node["right_child"], get))


def _split_features(node, acc):
    if "split_feature" in node:
        acc.add(node["split_feature"])
        _split_features(node["left_child"], acc)
        _split_features(node["right_child"], acc)
    return acc


def exact_shap(booster, X: np.ndarray, background: np.ndarray, chunk: int = 100):
    """Exact interventional Shapley values of the raw (log-odds) score of a LightGBM model, one tree at a time.

    A tree here uses at most 3 distinct inputs, so the Shapley sum over them is tiny and exact: for every subset of a tree's inputs, rows take
    the person's values for the subset and a background person's values for the rest, and the tree's output is averaged over the background.
    Returns (values, base): values + base add up to the model's raw score for every row, to floating-point precision.
    """
    X, B = np.asarray(X, float), np.asarray(background, float)
    trees = [t["tree_structure"] for t in booster.booster_.dump_model()["tree_info"]]
    phi, base = np.zeros_like(X), 0.0
    for tree in trees:
        feats = sorted(_split_features(tree, set()))
        k = len(feats)
        if k == 0:
            base += float(tree["leaf_value"])
            continue
        for lo in range(0, len(X), chunk):
            xs = X[lo:lo + chunk]
            v = {}
            for mask in range(1 << k):
                inside = {feats[j] for j in range(k) if mask >> j & 1}
                get = lambda f, inside=inside: xs[:, f][:, None] if f in inside else B[:, f][None, :]
                v[mask] = np.broadcast_to(_tree_value(tree, get), (len(xs), len(B))).mean(axis=1)
            for j, f in enumerate(feats):
                for mask in range(1 << k):
                    if not mask >> j & 1:
                        s = bin(mask).count("1")
                        phi[lo:lo + chunk, f] += factorial(s) * factorial(k - s - 1) / factorial(k) * (v[mask | 1 << j] - v[mask])
            if lo == 0:
                base += float(v[0][0])
    return phi, base


def calibration_line(bundle: dict) -> tuple[float, float]:
    """The saved sigmoid calibration is a straight line in log-odds: logit(score) = slope * raw_logit + intercept. Returns (slope, intercept)
    and refuses to continue if the line does not fit the saved calibrator to 1e-6 (then SHAP could not be put on the reported scale)."""
    p = np.linspace(0.02, 0.60, 30)
    out = np.asarray(bundle["calibrator"].predict(p), float)
    logit = lambda q: np.log(q / (1 - q))
    slope, intercept = np.polyfit(logit(p), logit(out), 1)
    if np.abs(logit(out) - (slope * logit(p) + intercept)).max() > 1e-6:
        raise ValueError("saved calibrator is not a straight line in log-odds")
    return float(slope), float(intercept)


def explain_scores(bundle: dict, rows: pd.DataFrame, background: pd.DataFrame | None = None) -> dict:
    """Exact SHAP values for `rows`, on the log-odds scale of the REPORTED score (the calibrated probability).

    sv        contribution of each model column to logit(reported score): sv.sum(axis=1) + base == logit(score)
    sv_raw    the same before calibration (log-odds of the raw model score); sv = slope * sv_raw
    The reference ('typical person') is the background rows: by default the rows themselves, so a reason reads "compared with the typical
    current employee". `base` is the log-odds of that reference (the average log-odds, not the average probability).
    """
    Z = bundle["pipeline"].transform(rows)
    bg = Z if background is None else bundle["pipeline"].transform(background)
    sv_raw, base_raw = exact_shap(bundle["booster"], Z, bg)
    slope, intercept = calibration_line(bundle)
    prob = np.asarray(bundle["calibrator"].predict(bundle["booster"].predict_proba(Z)[:, 1]), float)
    sv, base = slope * sv_raw, slope * base_raw + intercept
    score_logodds = np.log(prob / (1 - prob))
    return {"sv": sv, "sv_raw": sv_raw, "base": base, "base_raw": base_raw, "slope": slope, "intercept": intercept, "Z": Z,
            "names": list(bundle["feature_names"]), "raw_logit": bundle["booster"].predict(Z, raw_score=True), "score_logodds": score_logodds,
            "additivity_error": np.abs(sv.sum(axis=1) + base - score_logodds)}


def group_shap(sv: np.ndarray, names) -> pd.DataFrame:
    """Add the SHAP values of the columns of each driver group (SHAP is additive, so the sum is the group's effect)."""
    mapping = column_groups(names)
    cols = {g: [i for i, c in enumerate(names) if mapping[c] == g] for g in GROUP_ORDER}
    return pd.DataFrame({g: sv[:, idx].sum(axis=1) for g, idx in cols.items() if idx})[[g for g in GROUP_ORDER if cols[g]]]


def pick_drivers(gsv: pd.DataFrame, k: int = TOP_K) -> pd.DataFrame:
    """Per person: the k largest drivers (by size of effect, either direction) among the SHOWN groups, plus the suppressed groups that
    would have been among the k largest overall. Ties are broken by the fixed group order, so reruns are identical."""
    shown = [g for g in gsv.columns if g not in SUPPRESSED]
    rows = []
    for i in range(len(gsv)):
        a = gsv.iloc[i].abs()
        overall = sorted(gsv.columns, key=lambda g: (-a[g], GROUP_ORDER.index(g)))[:k]
        order = sorted(shown, key=lambda g: (-a[g], GROUP_ORDER.index(g)))
        chosen = order[:k]
        rows.append({**{f"group_{j + 1}": g for j, g in enumerate(chosen)},
                     **{f"shap_{j + 1}": float(gsv.iloc[i][g]) for j, g in enumerate(chosen)},
                     "gap_to_next": float(a[chosen[-1]] - a[order[k]]) if len(order) > k else np.nan,
                     "suppressed_in_top": ",".join(g for g in overall if g in SUPPRESSED)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- the lookup: driver + direction + this person's value -> one sentence
def _n(v) -> bool:
    return v is not None and not pd.isna(v)


def _plural(n, word, plural=None) -> str:
    n = int(round(float(n)))
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _vs(diff: float, small: float, big: float) -> str:
    """Words for how far a value sits from the typical value."""
    a = abs(diff)
    if a < 0.05 * small:
        return "about the same as"
    return ("well " if a >= big else "a little " if a < small else "") + ("below" if diff < 0 else "above")


def _engagement(v, r):
    s, typ = v["last_engagement_score"], r["last_engagement_score"]
    if not _n(s):
        return "no engagement survey answer on record (a new joiner or a missed survey, not a fault)"
    return f"engagement survey score is {s:.1f} out of 5, {_vs(s - typ, 0.3, 1.0)} the typical {typ:.1f}"


def _manager_changes(v, r):
    n = v["manager_changes_12m"]
    return "no manager change in the last 12 months" if int(n) == 0 else f"{_plural(n, 'manager change')} in the last 12 months"


def _when(months) -> str:
    return "this month" if int(round(float(months))) == 0 else f"{_span(months)} ago"


def _pay_raise(v, r):
    n, m, pct, ratio = v["raises_received"], v["months_since_last_raise"], v["last_raise_pct"], v["raise_drought_ratio"]
    if int(v["no_raise_yet"]) == 1 or int(n) == 0:
        return f"no pay raise since joining ({_when(m)})" if _n(m) else "no pay raise since joining"
    size = f"the last was {pct:.1f}% (typical {r['last_raise_pct']:.1f}%)" if _n(pct) else "the size of the last raise is not on record"
    share = f", which is {ratio:.0%} of the time at the company" if _n(ratio) else ""
    return f"{_plural(n, 'pay raise')} so far; {size}, {_when(m)}{share}" if _n(m) else f"{_plural(n, 'pay raise')} so far; {size}"


def _promotion(v, r):
    n, m = v["promotions_received"], v["months_since_last_promotion"]
    if int(v["never_promoted"]) == 1 or int(n) == 0:
        return "not promoted so far"
    return f"{_plural(n, 'promotion')} so far; the last was {_when(m)}" if _n(m) else f"{_plural(n, 'promotion')} so far"


def _pay_level(v, r):
    ratio, pay = v["comp_ratio"], v["annual_fixed_pay"]
    if _n(ratio):
        pct = (ratio - 1) * 100
        mid = (f"pay is close to the role midpoint ({ratio:.2f}x)" if abs(pct) < 3
               else f"pay is {abs(pct):.0f}% {'below' if pct < 0 else 'above'} the role midpoint ({ratio:.2f}x)")
    else:
        mid = "pay compared with the role midpoint is not on record"
    typ = r["annual_fixed_pay"]
    if not _n(pay) or not _n(typ) or typ <= 0:
        return mid
    return f"{mid}; annual pay is {_vs(pay / typ - 1, 0.25, 0.75)} the typical employee's"


def _performance(v, r):
    s, typ = v["last_performance_rating"], r["last_performance_rating"]
    if int(v["not_appraised"]) == 1 or not _n(s):
        return "no performance rating yet (not appraised so far)"
    return f"last performance rating is {s:.1f} out of 5, {_vs(s - typ, 0.3, 1.0)} the typical {typ:.1f}"


def _span(months) -> str:
    """Months as years and months, easier to read aloud."""
    m = int(round(float(months)))
    if m < 24:
        return _plural(m, "month")
    y, rest = divmod(m, 12)
    return _plural(y, "year") + (f" {_plural(rest, 'month')}" if rest else "")


def _tenure(v, r):
    return f"{_span(v['tenure_months'])} at the company"


def _department(v, r):
    rate, d = v["dept_attrition_rate_prior_12m"], v["department_id"]
    if not _n(rate):
        return f"department {d}: last year's leaving rate is not on record"
    return f"{rate:.0%} of department {d} left last year (typical {r['dept_attrition_rate_prior_12m']:.0%}; a team figure, not about this person)"


def _work_setup(v, r):
    s, mode = v["wfh_share_3m"], v["work_mode"]
    if not _n(s):
        return f"work mode is {mode}"
    return f"works from home on {s:.0%} of days over the last 3 months (typical {r['wfh_share_3m']:.0%}); work mode is {mode}"


def _commute(v, r):
    km = v["commute_distance_km"]
    if not _n(km):
        return "commute distance is not on record"
    return f"commute distance is {km:.0f} km (typical {r['commute_distance_km']:.0f} km)"


def _job_level(v, r):
    return f"job level is {int(v['job_level'])} (on a scale of 1 to 7)"


def _internal_transfers(v, r):
    n = v["internal_transfers"]
    return "no internal transfer so far" if int(n) == 0 else f"{_plural(n, 'internal transfer')} so far"


def _training(v, r):
    return f"{v['training_hours_12m']:.0f} training hours in the last 12 months"


def _punctuality(v, r):
    n = v["late_arrivals_3m"]
    return "no late arrivals in the last 3 months" if int(n) == 0 else f"{_plural(n, 'late arrival')} in the last 3 months"


def _work_hours(v, r):
    h, o = v["avg_hours_worked_3m"], v["avg_overtime_hours_per_month_3m"]
    return (f"works {h:.1f} hours a day with {o:.0f} overtime hours a month "
            f"(typical {r['avg_hours_worked_3m']:.1f} and {r['avg_overtime_hours_per_month_3m']:.1f}), last 3 months")


def _employment_type(v, r):
    t = str(v["employment_type"])
    return "on a fixed-term contract" if "Fixed" in t else "a permanent employee"


def _previous_employers(v, r):
    n = v["previous_employers_count"]
    return "no earlier employer before joining" if int(n) == 0 else f"{_plural(n, 'earlier employer')} before joining"


REASON_BUILDERS = {"engagement": _engagement, "manager_changes": _manager_changes, "pay_raise": _pay_raise, "promotion": _promotion,
                   "pay_level": _pay_level, "performance": _performance, "department": _department, "work_setup": _work_setup,
                   "commute": _commute, "job_level": _job_level, "internal_transfers": _internal_transfers, "training": _training,
                   "punctuality": _punctuality, "work_hours": _work_hours, "employment_type": _employment_type,
                   "previous_employers": _previous_employers}
# tenure gets its own wording: a new joiner must not read as 'risky because new' (think-for-yourself question of Task 14)
TENURE_RAISES = "{fact} (the score links this stage with leaving more often; a pattern across people, not about this person)"
TENURE_LOWERS = "{fact} (the score links this stage with leaving less often; a pattern across people, not about this person)"


def reason_text(group: str, shap_value: float, values: pd.Series, ref: pd.Series) -> str:
    """One sentence for HR: 'Raises risk: ...' or 'Lowers risk: ...' (with 'a lot' or 'a little' when the effect is large or small), then the fact about this person. `ref` holds the typical (middle) value of each input
    (the 'typical employee' the explanation is measured against: the middle value of each input among the scored employees), so a number can be
    read next to the typical value."""
    up = shap_value > 0
    size = abs(shap_value)
    tag = ("Raises risk" if up else "Lowers risk") + (" a lot" if size >= BIG_EFFECT else " a little" if size < SMALL_EFFECT else "")
    if group == "tenure":
        return f"{tag}: " + (TENURE_RAISES if up else TENURE_LOWERS).format(fact=_tenure(values, ref))
    return f"{tag}: {REASON_BUILDERS[group](values, ref)}"


# ----------------------------------------------------------------------------- the report
def display_values(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """The tidy, un-scaled feature table the model was built from (still in the person's own units), one row per employee."""
    fb = bundle["pipeline"].named_steps["features"].named_steps["features"]
    out = fb.transform(rows)
    out["annual_fixed_pay"] = np.expm1(out["annual_fixed_pay"])
    return out


def build_risk_report(bundle: dict, rows: pd.DataFrame, background: pd.DataFrame | None = None):
    """Returns (report, detail, pack). report: exactly the columns of sample_attrition_risk. detail: one row per employee with the evidence
    behind the reasons (group effects, margin to the next driver, suppressed swaps, band-edge flag). pack: raw SHAP output."""
    scored = A.predict_risk(bundle, rows).reset_index(drop=True)
    prob = scored["probability"].to_numpy()
    band = risk_bands(prob)
    pack = explain_scores(bundle, rows, background)
    gsv = group_shap(pack["sv"], pack["names"])
    picks = pick_drivers(gsv)
    vals = display_values(bundle, rows)
    ref = (vals if background is None else display_values(bundle, background)).median(numeric_only=True)
    reasons = {f"top_reason_{j}": [reason_text(picks[f"group_{j}"][i], picks[f"shap_{j}"][i], vals.iloc[i], ref) for i in range(len(rows))]
               for j in range(1, TOP_K + 1)}
    rows = rows.reset_index(drop=True)
    report = pd.DataFrame({
        "prediction_id": [f"AR-{i + 1:04d}" for i in range(len(rows))],
        "employee_id": rows["employee_id"].to_numpy(),
        "department_id": rows["department_id"].to_numpy(),
        "as_of_date": pd.to_datetime(rows["observation_date"]).dt.strftime("%Y-%m-%d"),
        "risk_score_12m": np.round(prob, 3),
        "risk_band": band,
        **reasons,
        "model_version": scored["model_version"].to_numpy(),
        "model_note": MODEL_NOTE,
    })[OUTPUT_COLUMNS]
    rank = pd.Series(prob).rank(ascending=False, method="first").to_numpy().astype(int)
    n_high, n_med = int((band == "High").sum()), int((band == "Medium").sum())
    near_edge = (np.abs(rank - (n_high + 0.5)) <= EDGE_RANKS) | (np.abs(rank - (n_high + n_med + 0.5)) <= EDGE_RANKS)
    shown_cols = [g for g in gsv.columns if g not in SUPPRESSED]
    hidden_cols = [g for g in gsv.columns if g in SUPPRESSED]
    top3 = picks[["shap_1", "shap_2", "shap_3"]].sum(axis=1).to_numpy()
    shown_all = gsv[shown_cols].sum(axis=1).to_numpy()
    detail = pd.concat([
        pd.DataFrame({"prediction_id": report.prediction_id, "employee_id": report.employee_id, "probability": prob, "raw_score": scored["raw_score"],
                      "risk_band": band, "rank_high_to_low": rank, "near_band_edge": near_edge}),
        picks,
        pd.DataFrame({f"columns_{j}": [driver_evidence(pack["sv"], pack["names"], picks[f"group_{j}"][i], i) for i in range(len(rows))] for j in (1, 2, 3)}),
        pd.DataFrame({"base_logodds": pack["base"], "effect_top3": top3, "effect_other_shown": shown_all - top3,
                      "effect_hidden": gsv[hidden_cols].sum(axis=1).to_numpy(), "score_logodds": pack["score_logodds"],
                      "additivity_error": pack["additivity_error"]}),
    ], axis=1)
    return report, detail, {**pack, "group_shap": gsv, "values": vals, "reference": ref}
