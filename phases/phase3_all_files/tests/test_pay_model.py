"""Task 15 checks (fair pay bands). Run:  pytest -v tests/test_pay_model.py

Three groups: the tools (data, inputs, baselines, band), the results the report states (accuracy, band coverage, gaps between groups), and the saved
model and evidence files."""
import ast
import hashlib
import inspect
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "05_Starter")]
import pay_model as P  # noqa: E402
from cortexhr_helpers import group_gap  # noqa: E402

REP, MODEL_DIR, D = ROOT / "reports", ROOT / "models" / "payband-v1", ROOT / "03_Data" / "csv"


@pytest.fixture(scope="module")
def df():
    return P.load_salary()


@pytest.fixture(scope="module")
def prot():
    return P.load_protected()


@pytest.fixture(scope="module")
def folds(df):
    return list(P.salary_folds(df))


@pytest.fixture(scope="module")
def oof(df, folds):
    return {"role": P.cv_predict(P.RoleAverage, df, folds), "role_infl": P.cv_predict(P.RoleIndexAverage, df, folds), "linear": P.cv_predict(P.PayBandModel, df, folds),
            "gb": P.cv_predict(P.lgbm_model, df, folds), "gap": P.cv_predict(lambda: P.PayBandModel(with_career_gap=True), df, folds)}


@pytest.fixture(scope="module")
def bundle():
    return P.load_bundle(MODEL_DIR / "model.joblib")


# ------------------------------------------------------------------ data and inputs
def test_data_facts(df):
    assert len(df) == 2934 and df.hire_id.is_unique and not df.isna().any().any()
    assert df.source.value_counts().to_dict() == {"historical_extension": 2200, "master_hire": 734}
    assert (df[P.TARGET] > 0).all() and 0.95 < df.pay_ratio.mean() < 1.03 and df.career_gap.sum() == 385


def test_training_table_has_no_gender_or_age(df):
    assert not [c for c in df.columns if any(w in c.lower() for w in ("gender", "age_", "sex"))]


def test_inputs_are_job_related_and_exclude_career_gap(df):
    assert P.FEATURES == ["log_band_mid", "log_market_index", "prior_experience_years", "job_level"]
    assert list(P.design(df).columns) == P.FEATURES and "career_gap_months" not in P.design(df).columns
    assert list(P.design(df, with_career_gap=True).columns) == P.FEATURES + ["career_gap_months"]
    assert P.TARGET not in P.design(df).columns and "log_offer" not in P.FEATURES


def test_every_column_of_the_salary_table_is_used_or_excluded_with_a_reason():
    cols = set(pd.read_csv(D / "salary_training.csv").columns)
    used = {"band_mid_2026", "market_index", "prior_experience_years", "job_level", P.TARGET}
    excluded = set()
    for key in P.EXCLUDED:
        excluded |= {k.strip() for k in key.split("/")}
    assert cols <= used | excluded | {"band_min_2026", "band_max_2026"}, sorted(cols - used - excluded)
    assert all(len(v) > 15 for v in P.EXCLUDED.values()) and "career_gap_months" in P.EXCLUDED and "gender" not in " ".join(P.EXCLUDED)


def test_the_model_code_never_touches_protected_data():
    src = inspect.getsource(P.PayBandModel) + inspect.getsource(P.RoleAverage) + inspect.getsource(P.RoleIndexAverage) + inspect.getsource(P.cv_predict)
    assert "gender" not in src and "age_years" not in src and "VAULT" not in src and "load_protected" not in src
    tree = ast.parse(Path(P.__file__).read_text())
    users = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and "VAULT" in ast.unparse(n)]
    assert users == ["load_protected"]


def test_folds_are_the_fixed_five_folds(df, folds):
    assert len(folds) == 5 and sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(len(df)))
    assert all(set(tr).isdisjoint(te) for tr, te in folds)
    again = list(P.salary_folds(df))
    assert all((a[1] == b[1]).all() for a, b in zip(folds, again))


# ------------------------------------------------------------------ baselines and the model, one rule at a time
def _tiny():
    return pd.DataFrame({"role_id": ["A", "A", "B"], "offered_annual_fixed": [100.0, 300.0, 50.0], "market_index": [0.5, 1.0, 1.0]})


def test_role_average_baseline():
    m = P.RoleAverage().fit(_tiny())
    assert list(m.predict(pd.DataFrame({"role_id": ["A", "B", "Z"]}))) == [200.0, 50.0, 150.0]          # unseen role: the overall mean


def test_inflation_corrected_baseline():
    m = P.RoleIndexAverage().fit(_tiny())
    # role A in index-1 money: (200 + 300) / 2 = 250; at index 0.5 that is 125
    assert list(m.predict(pd.DataFrame({"role_id": ["A", "A"], "market_index": [0.5, 1.0]}))) == [125.0, 250.0]


def test_regression_report_known_values():
    r = P.regression_report([100, 200, 300], [110, 190, 300])
    assert abs(r["MAE_inr"] - 20 / 3) < 1e-9 and abs(r["R2"] - (1 - 200 / 20000)) < 1e-9 and r["median_abs_pct_error"] == pytest.approx(0.05)


def test_paired_gain_sign_and_interval():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 10, 500)
    g = P.paired_gain(y, y + rng.normal(0, 8, 500), y + rng.normal(0, 2, 500))
    assert g["mae_a_minus_b"] > 0 and g["ci_low"] > 0 and g["ci_low"] < g["mae_a_minus_b"] < g["ci_high"]


def test_recommendation_is_a_range_in_rounded_rupees(df):
    m = P.PayBandModel().fit(df)
    r = m.recommend(df.head(200))
    assert (r.recommended_low < r.recommended_mid).all() and (r.recommended_mid < r.recommended_high).all()
    assert (r % 1000 == 0).all().all() and list(r.columns) == ["recommended_low", "recommended_mid", "recommended_high"]


def test_recommendation_ignores_career_gap_and_needs_no_gender_or_age(df):
    m = P.PayBandModel().fit(df)
    rows = df.head(50)[["band_mid_2026", "market_index", "prior_experience_years", "job_level"]]
    a = m.recommend(rows)
    b = m.recommend(rows.assign(career_gap_months=36))
    assert a.equals(b)


def test_recommendation_moves_the_right_way(df):
    m = P.PayBandModel().fit(df)
    base = pd.DataFrame({"band_mid_2026": [1_000_000] * 3, "market_index": [1.0] * 3, "prior_experience_years": [1.0, 5.0, 12.0], "job_level": [3] * 3})
    mids = m.recommend(base).recommended_mid.to_numpy()
    assert (np.diff(mids) > 0).all()                                          # more experience, higher mid
    double = m.recommend(base.assign(band_mid_2026=2_000_000)).recommended_mid.to_numpy()
    assert np.allclose(double / mids, 2.0, atol=0.01)                         # a role band twice as high: twice the pay
    cheaper = m.recommend(base.assign(market_index=0.8)).recommended_mid.to_numpy()
    assert np.allclose(cheaper / mids, 0.8, atol=0.01)                        # pay-inflation index respected


# ------------------------------------------------------------------ the results the report states
def test_every_hire_gets_an_out_of_fold_prediction_from_a_model_that_did_not_see_it(oof, df, folds):
    o = oof["linear"]
    assert not o.isna().any().any() and sorted(o.fold.unique()) == [0.0, 1.0, 2.0, 3.0, 4.0]
    for k, (tr, te) in enumerate(folds):
        m = P.PayBandModel().fit(df.iloc[tr])
        assert np.allclose(m.predict(df.iloc[te]), o.mid.iloc[te])


def test_model_beats_the_simple_average_by_role_clearly(oof, df):
    y = df[P.TARGET]
    raw, lin = P.regression_report(y, oof["role"].mid), P.regression_report(y, oof["linear"].mid)
    assert lin["MAE_inr"] < 0.6 * raw["MAE_inr"] and lin["R2"] > raw["R2"] and lin["median_abs_pct_error"] < 0.07
    g = P.paired_gain(y, oof["role"].mid, oof["linear"].mid)
    assert g["ci_low"] > 40_000                                                # the big win is knowing the inflation index, not the model class


def test_against_the_fairer_baseline_the_gain_is_real_but_small(oof, df):
    y = df[P.TARGET]
    g = P.paired_gain(y, oof["role_infl"].mid, oof["linear"].mid)
    assert 0 < g["ci_low"] and g["mae_a_minus_b"] < 5_000                      # real, small: about 3% of the error
    r_lin, r_base = P.regression_report(y, oof["linear"].mid), P.regression_report(y, oof["role_infl"].mid)
    assert r_lin["median_abs_pct_error"] <= r_base["median_abs_pct_error"]


def test_gradient_boosting_is_not_better_so_the_linear_model_is_kept(oof, df):
    g = P.paired_gain(df[P.TARGET], oof["gb"].mid, oof["linear"].mid)
    assert g["ci_low"] > 0                                                     # linear has the smaller error, with the whole interval above zero


def test_out_of_time_linear_beats_both_baselines_and_boosting_cannot_extrapolate(df):
    tr, te = df[df.hire_year < P.OUT_OF_TIME_FROM], df[df.hire_year >= P.OUT_OF_TIME_FROM]
    assert len(tr) == 2342 and len(te) == 592
    mae = {k: P.regression_report(te[P.TARGET], mk().fit(tr).predict(te))["MAE_inr"] for k, mk in
           {"role": P.RoleAverage, "infl": P.RoleIndexAverage, "lin": P.PayBandModel, "gb": P.lgbm_model}.items()}
    assert mae["lin"] < mae["infl"] < mae["role"] and mae["gb"] > 1.3 * mae["lin"]


def test_band_holds_about_eighty_percent_of_offers_out_of_fold_and_out_of_time(oof, df):
    o = oof["linear"]
    inside = ((df[P.TARGET] >= o.low) & (df[P.TARGET] <= o.high)).mean()
    assert 0.77 < inside < 0.83
    tr, te = df[df.hire_year < P.OUT_OF_TIME_FROM], df[df.hire_year >= P.OUT_OF_TIME_FROM]
    m = P.PayBandModel().fit(tr)
    lm = m.predict_log(te)
    assert 0.75 < ((te.log_offer >= lm + m.q_low_) & (te.log_offer <= lm + m.q_high_)).mean() < 0.85
    assert (o.low < o.mid).all() and (o.mid < o.high).all()


def test_recommended_mid_sits_inside_the_company_band(oof, df):
    o = oof["linear"]
    assert ((o.mid >= df.band_min_2026 * df.market_index) & (o.mid <= df.band_max_2026 * df.market_index)).all()


def _gaps(df, o, prot, att):
    return P.group_results(df, o, prot, att)[1]


def test_history_has_a_gender_and_a_career_gap_penalty(df, prot):
    j = df.join(prot, on="hire_id")
    assert j[j.gender == "Male"].pay_ratio.mean() - j[j.gender == "Female"].pay_ratio.mean() > 0.01
    assert j[j.career_gap == 0].pay_ratio.mean() - j[j.career_gap == 1].pay_ratio.mean() > 0.02
    assert j.groupby("gender").career_gap.mean()["Female"] > 3 * j.groupby("gender").career_gap.mean()["Male"]   # the gap stands in for gender


def test_chosen_model_does_not_copy_the_gaps(oof, df, prot):
    for att in ("gender", "career_gap_any", "career_gap_group"):
        assert _gaps(df, oof["linear"], prot, att)["recommended_mid_vs_band_mid"] < 0.005, att


def test_the_variant_that_sees_career_gap_does_copy_it(oof, df, prot):
    copy = _gaps(df, oof["gap"], prot, "career_gap_any")["recommended_mid_vs_band_mid"]
    kept = _gaps(df, oof["linear"], prot, "career_gap_any")["recommended_mid_vs_band_mid"]
    assert copy > 0.015 and copy > 20 * kept
    assert _gaps(df, oof["gap"], prot, "career_gap_group")["recommended_mid_vs_band_mid"] > 0.025


def test_leaving_out_career_gap_costs_little_accuracy(oof, df):
    y = df[P.TARGET]
    a, b = P.regression_report(y, oof["linear"].mid)["MAE_inr"], P.regression_report(y, oof["gap"].mid)["MAE_inr"]
    assert 0 < a - b < 1_500


def test_past_offers_below_the_recommended_low_cluster_in_the_groups_history_paid_less(oof, df, prot):
    g_gender, _ = P.group_results(df, oof["linear"], prot, "gender")
    g_gap, _ = P.group_results(df, oof["linear"], prot, "career_gap_group")
    s = g_gender.set_index("group").share_past_offer_below_low
    t = g_gap.set_index("group").share_past_offer_below_low
    assert s["Female"] > s["Male"] and t["12 months or more"] > 1.5 * t["none"]


def test_group_gap_is_the_kits_helper_and_small_groups_are_left_out(oof, df, prot):
    g, gaps = P.group_results(df, oof["linear"], prot, "gender")
    assert g.set_index("group").n["Other"] == 60                                # shown
    d = df.join(prot, on="hire_id").assign(rec=oof["linear"].mid / (df.band_mid_2026 * df.market_index))
    big = d[d.gender.isin(["Female", "Male"])]
    assert gaps["recommended_mid_vs_band_mid"] == pytest.approx(group_gap(big.rec, big.gender)[1])             # not used for the gap


def test_age_is_not_an_input_but_experience_moves_with_it(oof, df, prot):
    j = df.join(prot, on="hire_id")
    assert j[["prior_experience_years", "age_years"]].corr().iloc[0, 1] > 0.5
    assert _gaps(df, oof["linear"], prot, "age_band")["recommended_mid_vs_band_mid"] > 0.01          # visible, stated in the report


# ------------------------------------------------------------------ saved model
def test_saved_model_matches_what_the_code_builds(bundle, df):
    assert bundle["version"] == "payband-v1" and bundle["features"] == P.FEATURES and "human" not in bundle["note"] and "manager and HR" in bundle["note"]
    fresh = P.PayBandModel().fit(df)
    assert np.allclose(bundle["model"].lin_.coef_, fresh.lin_.coef_) and bundle["model"].q_low_ == pytest.approx(fresh.q_low_)
    assert bundle["model"].recommend(df.head(20)).equals(fresh.recommend(df.head(20)))


def test_metadata_matches_the_model_and_the_data(bundle, df):
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    assert meta["model_version"] == "payband-v1" and meta["inputs"] == P.FEATURES and meta["trained_on"]["rows"] == 2934
    assert meta["trained_on"]["data_sha256"] == hashlib.sha256((D / "salary_training.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    exp = meta["expected_sample_recommendations"]
    r = bundle["model"].recommend(df.head(5))
    assert exp["hire_id"] == df.hire_id.head(5).tolist() and exp["recommended_mid"] == r.recommended_mid.tolist()
    assert "career_gap_months" in meta["left_out"] and all("gender" not in k for k in meta["inputs"])


def test_coefficient_file_matches_the_model(bundle):
    c = pd.read_csv(REP / "task15_final_coefficients.csv").set_index("input").coefficient_on_log_pay
    assert np.allclose(c[P.FEATURES].to_numpy(), bundle["model"].lin_.coef_, atol=1e-9) and abs(c["(intercept)"] - bundle["model"].lin_.intercept_) < 1e-9
    assert abs(c["log_band_mid"] - 1) < 0.02 and abs(c["log_market_index"] - 1) < 0.05                 # pay moves one-for-one with the band and the index


# ------------------------------------------------------------------ evidence files and documentation
def test_frozen_recommendations_file(oof, df):
    rec = pd.read_csv(REP / "task15_oof_recommendations.csv")
    assert (REP / "task15_oof_recommendations.sha256").read_text().strip() == hashlib.sha256((REP / "task15_oof_recommendations.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert len(rec) == 2934 and rec.hire_id.tolist() == df.hire_id.tolist() and not [c for c in rec.columns if any(w in c for w in ("gender", "age_"))]
    assert (rec.recommended_low < rec.recommended_mid).all() and (rec.recommended_mid < rec.recommended_high).all()
    assert np.abs(rec.recommended_mid - np.round(oof["linear"].mid / 1000) * 1000).max() <= 1000                 # same numbers as a rebuild (rounding tolerance across machines)
    assert rec.past_offer_vs_range.value_counts(normalize=True).between(0.07, 0.13).sum() == 2 and rec.model_note.str.contains("manager and HR").all()


def test_example_recommendations_are_ranges_for_today(df):
    ex = pd.read_csv(REP / "task15_example_recommendations.csv")
    assert (ex.market_index == 1.0).all() and (ex.recommended_low < ex.recommended_mid).all() and (ex.recommended_mid < ex.recommended_high).all()
    assert len(ex) % 3 == 0 and ex.groupby(["role_id"]).recommended_mid.apply(lambda s: s.is_monotonic_increasing).all()


def test_evidence_files_exist_with_the_expected_shape():
    assert len(pd.read_csv(REP / "task15_model_comparison.csv")) == 5 and len(pd.read_csv(REP / "task15_paired_gains.csv")) == 3
    assert len(pd.read_csv(REP / "task15_out_of_time.csv")) == 4 and len(pd.read_csv(REP / "task15_band_coverage.csv")) == 7
    assert len(pd.read_csv(REP / "task15_feature_decisions.csv")) == 6 and len(pd.read_csv(REP / "task15_requirement_audit.csv")) == 8
    fg = pd.read_csv(REP / "task15_fairness_groups.csv")
    assert set(fg.model) == {"chosen (no career gap)", "bias-copy variant (sees career gap)"} and set(fg.attribute) == {"gender", "career_gap_any", "career_gap_group", "age_band"}
    assert len(pd.read_csv(REP / "task15_fairness_gaps.csv")) == 8 and len(pd.read_csv(REP / "task15_history_bias_regression.csv")) == 3
    assert (REP / "figures" / "task15_fairness.png").stat().st_size > 20_000


def test_reported_numbers_in_the_files_match_the_tests_above(oof, df):
    comp = pd.read_csv(REP / "task15_model_comparison.csv").set_index("model")
    r = P.regression_report(df[P.TARGET], oof["linear"].mid)
    assert comp.loc["linear (log pay)", "MAE_inr"] == pytest.approx(r["MAE_inr"], rel=1e-6) and comp.loc["linear (log pay)", "R2"] == pytest.approx(r["R2"], abs=1e-6)
    assert comp.loc["average by role", "R2"] < comp.loc["linear (log pay)", "R2"]


DOC = (ROOT / "docs" / "task15_pay_bands_report.md").read_text()


def test_documentation_has_the_required_sections_and_honest_statements():
    for head in ["## Result", "## What the history contains", "## Decisions I made", "## What I did not fix", "## Limits", "## Think for yourself", "## Checklist"]:
        assert head in DOC, head
    for phrase in ["career_gap_months", "group_gap", "not a number to apply", "existing pay", "manager and HR", "inflation"]:
        assert phrase in DOC or phrase.lower() in DOC.lower(), phrase
