"""Task 13 checks (attrition model v2). Run:  pytest -v tests/test_attrition_model.py

Three groups: the tools (folds, tests, calibration, nested tuning), the saved model, and the facts the report states about the data."""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "05_Starter")]
import attrition_model as A  # noqa: E402
import features as F  # noqa: E402

REP, MODEL_DIR, D = ROOT / "reports", ROOT / "models" / "attrition-v2", ROOT / "03_Data" / "csv"
LEAK_WORDS = ("exit", "resign", "fnf", "left_within", "voluntary")


@pytest.fixture(scope="module")
def data():
    X, y, g = F.load_attrition()
    att, pay = F.load_monthly()
    return X, y, g, att, pay


@pytest.fixture(scope="module")
def mats(data):
    X, y, _, att, pay = data
    return A.split_matrices(X, y, list(A.task3_folds(X, y)), lambda: A.make_pipeline(att, pay, False))


@pytest.fixture(scope="module")
def bundle():
    return A.load_bundle(MODEL_DIR / "model.joblib")


@pytest.fixture(scope="module")
def meta():
    return json.loads((MODEL_DIR / "metadata.json").read_text())


# ------------------------------------------------------------------ pipeline and folds
def test_cleaned_data_has_one_row_per_employee_and_the_target_is_not_a_feature(data):
    X, y, g, _, _ = data
    assert len(X) == 2383 and g.is_unique and int(y.sum()) == 349 and F.TARGET not in X.columns


def test_primary_pipeline_drops_exactly_the_12_monthly_columns_and_no_leak_reaches_it(data):
    X, y, _, att, pay = data
    with_m = A.make_pipeline(att, pay, True).fit(X)
    without = A.make_pipeline(att, pay, False).fit(X)
    names_all, names = F.feature_names(with_m), A.model_feature_names(without)
    assert len(names_all) == 71 and len(names) == 59
    assert [n for n in names_all if n not in names] == F.MONTHLY_COLUMNS
    assert not [n for n in names if n.startswith("m_") or any(w in n for w in LEAK_WORDS)]
    assert without.transform(X.iloc[:3]).shape == (3, 59)


def test_folds_are_the_task3_definition_and_cover_every_row_once(data):
    X, y, *_ = data
    mine = [te for _, te in A.task3_folds(X, y)]
    ref = [te for _, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)]
    assert all(np.array_equal(a, b) for a, b in zip(mine, ref))
    assert sorted(np.concatenate(mine)) == list(range(len(X)))
    assert A.SEED == 42 and A.N_SPLITS == 5


def test_saved_fold_assignment_matches_the_folds_and_its_hash(data):
    X, y, g, *_ = data
    f = pd.read_csv(REP / "task13_folds.csv")
    expected = np.empty(len(X), int)
    for i, (_, te) in enumerate(A.task3_folds(X, y)):
        expected[te] = i
    assert (f.fold.to_numpy() == expected).all() and (f.employee_id.to_numpy() == g.to_numpy()).all()
    assert hashlib.sha256((REP / "task13_folds.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == (REP / "task13_folds.sha256").read_text().split()[0]


def test_preprocessing_is_fitted_on_training_rows_only(data, mats):
    X, y, *_ = data
    m = mats[0]
    assert m["Ztr"].shape[0] + m["Zte"].shape[0] == len(X) and set(m["tr"]).isdisjoint(m["te"])
    assert abs(m["Ztr"][:, 0].mean()) < 1e-6 and abs(m["Zte"][:, 0].mean()) > 1e-6        # the first numeric column is centred on the training part, not on the test part


# ------------------------------------------------------------------ frozen results are what the code gives
def test_frozen_cv_results_match_a_fresh_run_on_the_same_folds(mats, data):
    X, y, *_ = data
    f = pd.read_csv(REP / "task13_cv_results_frozen.csv")
    assert (REP / "task13_cv_results_frozen.sha256").read_text().split()[0] == hashlib.sha256((REP / "task13_cv_results_frozen.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for name, factory in (("logistic regression (reproduced)", A.logreg), ("lightgbm a-priori default", lambda: A.lgbm())):
        _, now = A.cv_predict(factory, mats, len(y))
        saved = f[f.model == name].sort_values("fold")
        assert np.allclose(saved.roc_auc.to_numpy(), now.roc_auc.to_numpy(), atol=1e-4) and np.allclose(saved.pr_auc.to_numpy(), now.pr_auc.to_numpy(), atol=1e-4)
    assert set(f.model) == {"logistic regression (reproduced)", "lightgbm a-priori default", "lightgbm tuned inside each fold (nested)"} and (f.groupby("model").fold.count() == 5).all()


def test_lightgbm_is_reproducible(mats, data):
    X, y, *_ = data
    a, _ = A.cv_predict(lambda: A.lgbm(), mats, len(y))
    b, _ = A.cv_predict(lambda: A.lgbm(), mats, len(y))
    assert np.array_equal(a, b)


def test_a_shuffled_label_gives_no_signal(data):
    X, y, _, att, pay = data
    ys = y.sample(frac=1, random_state=0).reset_index(drop=True)
    m = A.split_matrices(X, ys, list(A.task3_folds(X, ys)), lambda: A.make_pipeline(att, pay, False))
    oof, _ = A.cv_predict(lambda: A.lgbm(), m, len(ys))
    assert abs(roc_auc_score(ys, oof) - 0.5) < 0.06


# ------------------------------------------------------------------ the statistics tools
def test_corrected_ttest_is_wider_than_a_plain_t_test_and_matches_the_formula():
    rng = np.random.default_rng(0)
    d = rng.normal(0.02, 0.03, 25)
    r = A.corrected_ttest(d, 1906, 477)
    naive_se = d.std(ddof=1) / np.sqrt(25)
    assert r["se"] > naive_se and r["se"] == pytest.approx(d.std(ddof=1) * np.sqrt(1 / 25 + 477 / 1906))
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(d.mean() / r["se"]), 24))
    assert r["ci_low"] < r["mean_diff"] < r["ci_high"] and r["n_pairs"] == 25


def test_corrected_ttest_sees_a_big_clean_difference_and_not_a_tiny_noisy_one():
    clean = A.corrected_ttest(np.full(25, 0.05) + np.random.default_rng(1).normal(0, 0.002, 25), 1906, 477)
    noisy = A.corrected_ttest(np.random.default_rng(2).normal(0.004, 0.025, 25), 1906, 477)
    assert clean["ci_low"] > 0 and clean["p_value"] < 0.001
    assert noisy["ci_low"] < 0 < noisy["ci_high"]


def test_one_standard_error_rule_picks_the_simplest_good_candidate():
    t = pd.DataFrame({"roc_mean": [0.70, 0.72, 0.715, 0.69], "roc_se": [0.01, 0.01, 0.01, 0.01], "complexity": [50, 400, 20, 10]})
    assert A.one_se_choice(t) == 2                  # 0.715 is within one se of 0.72 and simpler than 0.72; 0.70 is not within one se


def test_search_candidates_start_with_the_default_and_are_unique_and_reproducible():
    c = A.search_candidates(24)
    assert c[0] == A.DEFAULT_PARAMS and len(c) == 24 and len({tuple(sorted(x.items())) for x in c}) == 24
    assert c == A.search_candidates(24) and c != A.search_candidates(24, seed=1)
    assert all(x[k] in A.SPACE[k] for x in c[1:] for k in A.SPACE)


# ------------------------------------------------------------------ calibration tools
def test_calibration_tools_on_known_cases():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.6, 20000)
    y_true = (rng.uniform(size=p.size) < p).astype(int)               # outcomes drawn from the predicted probabilities: calibrated
    s = A.calibration_summary(y_true, p)
    assert s["ece"] < 0.02 and 0.9 < s["slope"] < 1.1 and abs(s["intercept"]) < 0.1
    over = np.clip(p * 2, 0, 0.99)                                    # twice too confident about leaving
    assert A.expected_calibration_error(y_true, over) > 0.15 and A.calibration_summary(y_true, over)["mean_predicted"] > 2 * s["mean_predicted"] * 0.9
    assert A.calibration_summary(np.array([0, 1]), np.array([0.0, 1.0]))["brier"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_score_calibrator_is_monotone_and_fixes_an_over_confident_score(method):
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.02, 0.5, 6000)
    y_true = (rng.uniform(size=true_p.size) < true_p).astype(int)
    raw = np.clip(true_p * 1.8, 0, 0.99)
    cal = A.ScoreCalibrator(method).fit(raw, y_true)
    out = cal.predict(np.sort(raw))
    assert (np.diff(out) >= -1e-12).all()
    assert A.expected_calibration_error(y_true, cal.predict(raw)) < A.expected_calibration_error(y_true, raw)


# ------------------------------------------------------------------ nested tuning cannot see the outer test labels
def test_nested_tuning_uses_only_training_rows_to_choose_and_to_calibrate(data):
    X, y, _, att, pay = data
    sub = np.random.default_rng(0).choice(len(X), 900, replace=False)
    Xs, ys = X.iloc[sub].reset_index(drop=True), y.iloc[sub].reset_index(drop=True)
    cands = A.search_candidates(3)
    folds = list(A.task3_folds(Xs, ys, n_splits=3))
    pf = lambda: A.make_pipeline(att, pay, False)
    raw1, cal1, sel1 = A.nested_tune(Xs, ys, folds, pf, cands, inner_splits=2)
    ys2 = ys.copy()
    ys2.iloc[folds[0][1]] = 1 - ys2.iloc[folds[0][1]]               # flip every label of fold 0's TEST rows
    raw2, cal2, sel2 = A.nested_tune(Xs, ys2, folds, pf, cands, inner_splits=2)
    te0 = folds[0][1]
    assert sel1.selected_cfg[0] == sel2.selected_cfg[0]
    assert np.array_equal(raw1[te0], raw2[te0]) and np.array_equal(cal1["sigmoid"][te0], cal2["sigmoid"][te0])
    assert not np.isnan(raw1).any()


# ------------------------------------------------------------------ the saved model
def test_saved_model_has_the_version_string_and_the_primary_settings(bundle, meta):
    assert bundle["version"] == meta["model_version"] == A.VERSION == "attrition-v2"
    assert bundle["use_monthly"] is False and meta["pipeline"]["monthly_features_used"] is False
    assert len(bundle["feature_names"]) == 59 == meta["pipeline"]["columns"] and not [n for n in bundle["feature_names"] if n.startswith("m_")]
    assert bundle["params"] == meta["params"] and bundle["calibration_method"] == meta["calibration"]["method"] == "sigmoid"


def test_saved_model_gives_the_expected_predictions_and_calibration_keeps_the_order(bundle, meta):
    sc = pd.read_csv(D / "attrition_scoring_2026.csv", parse_dates=["observation_date"])
    out = A.predict_risk(bundle, sc)
    assert len(out) == 430 and out.probability.between(0, 1).all() and (out.model_version == "attrition-v2").all()
    exp = meta["expected_sample_predictions"]
    assert out.employee_id.iloc[:5].tolist() == exp["employee_id"]
    assert np.allclose(out.raw_score.iloc[:5], exp["raw_score"], atol=1e-6) and np.allclose(out.probability.iloc[:5], exp["probability"], atol=1e-6)
    assert stats.spearmanr(out.raw_score, out.probability)[0] > 0.9999


def test_saved_model_was_trained_on_the_pipeline_and_data_files_that_are_here(meta):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert meta["trained_on"]["features_py_sha256"] == sha(ROOT / "features.py")
    assert meta["trained_on"]["data_sha256"] == sha(D / "attrition_dataset.csv")
    assert meta["folds"]["random_state_verified_against_task3"] is False and meta["folds"]["random_state"] == 42


# ------------------------------------------------------------------ decisions are consistent with their own evidence
def test_monthly_features_are_excluded_because_the_ablation_did_not_meet_the_rule(meta):
    a = pd.read_csv(REP / "task13_monthly_ablation.csv")
    lg = a[(a.model.str.startswith("LightGBM")) & (a.metric == "roc_auc")].iloc[0]
    assert not (lg.gain_with_minus_without >= 0.010 and lg.ci95_low > 0)
    assert meta["pipeline"]["monthly_features_used"] is False


def test_the_gain_flag_matches_the_gain_test_and_the_cv_numbers_match_the_frozen_file(meta):
    g = pd.read_csv(REP / "task13_gain_test.csv").query("metric == 'roc_auc'").iloc[0]
    assert meta["gain_over_logistic_regression"]["is_real_by_prestated_rule"] == bool(g.mean_diff >= 0.010 and g.ci_low > 0)
    assert meta["gain_over_logistic_regression"]["default_vs_lr_roc_auc"] == pytest.approx(g.mean_diff)
    f = pd.read_csv(REP / "task13_cv_results_frozen.csv")
    nested = f[f.model.str.contains("nested")]
    assert meta["cv_nested"]["roc_auc_mean"] == pytest.approx(nested.roc_auc.mean(), abs=1e-5)


def test_calibration_choice_follows_the_rule(meta):
    c = pd.read_csv(REP / "task13_calibration.csv", index_col=0)
    raw, sig, iso = (c.loc[k] for k in ("LightGBM v2, raw (nested tuned)", "LightGBM v2 + sigmoid calibration (nested)", "LightGBM v2 + isotonic calibration (nested)"))
    ok = [(n, r.ece) for n, r in (("sigmoid", sig), ("isotonic", iso)) if r.ece < raw.ece and r.brier <= raw.brier]
    assert min(ok, key=lambda t: t[1])[0] == meta["calibration"]["method"]


def test_tuning_log_is_complete_and_the_selected_row_follows_the_rule():
    log = pd.read_csv(REP / "task13_tuning_log.csv")
    assert len(log) == 24 and log.is_a_priori_default.sum() == 1 and log.selected_by_one_se_rule.sum() == 1
    assert A.one_se_choice(log[["roc_mean", "roc_se", "complexity"]]) == int(log.index[log.selected_by_one_se_rule][0])


def test_model_card_and_report_quote_the_saved_numbers(meta):
    card = (MODEL_DIR / "MODEL_CARD.md").read_text()
    report = (ROOT / "docs" / "task13_attrition_v2_report.md").read_text()
    assert "attrition-v2" in card and f"{meta['cv_nested']['roc_auc_mean']:.3f}" in card and f"{meta['cv_nested']['roc_auc_mean']:.3f}" in report
    assert f"{meta['gain_over_logistic_regression']['default_vs_lr_roc_auc']:+.3f}" in card


# ------------------------------------------------------------------ facts about the data that the report states (they document its structure)
def test_the_333_overlap_facts(data):
    X, y, *_ = data
    sc = pd.read_csv(D / "attrition_scoring_2026.csv", parse_dates=["observation_date"])
    ov = X.employee_id.isin(sc.employee_id)
    assert len(sc) == 430 and int(ov.sum()) == 333 and sc.employee_id.is_unique
    assert set(X.observation_date[ov].dt.date.astype(str)) == {"2025-09-30"} and set(sc.observation_date.dt.date.astype(str)) == {"2026-09-30"}
    assert set(X.source[ov]) == {"master_employee_snapshot"} and int(y[ov].sum()) == 0
    master = X.source == "master_employee_snapshot"
    assert int(master.sum()) == 383 and int(y[master & ~ov].sum()) == 50 and int((master & ~ov).sum()) == 50


def test_monthly_data_exists_only_for_the_383_snapshot_rows(data):
    X, y, _, att, pay = data
    fb = A.make_pipeline(att, pay, True).fit(X).named_steps["features"]
    has = fb.transform(X)["m_attendance_rate_mean"].notna()
    assert int(has.sum()) == 383 and set(X.source[has]) == {"master_employee_snapshot"}
