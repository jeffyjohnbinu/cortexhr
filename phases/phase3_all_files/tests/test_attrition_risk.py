"""Task 14 checks (explained attrition risk for the 430 employees). Run:  pytest -v tests/test_attrition_risk.py

Three groups: the pieces (driver groups, SHAP adds up, the sentence lookup), the report (format, bands, reasons are the real top drivers,
sensitive drivers never shown, human-review note) and the saved evidence files."""
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "05_Starter")]
import attrition_model as A  # noqa: E402
import attrition_risk as R  # noqa: E402
import features as F  # noqa: E402
from cortexhr_helpers import risk_bands  # noqa: E402

D, REP, MODEL_DIR = ROOT / "03_Data" / "csv", ROOT / "reports", ROOT / "models" / "attrition-v2"
REASONS = ["top_reason_1", "top_reason_2", "top_reason_3"]


@pytest.fixture(scope="module")
def bundle():
    return A.load_bundle(MODEL_DIR / "model.joblib")


@pytest.fixture(scope="module")
def rows():
    return pd.read_csv(D / "attrition_scoring_2026.csv", parse_dates=["observation_date"])


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(D / "sample_attrition_risk.csv")


@pytest.fixture(scope="module")
def built(bundle, rows):
    return R.build_risk_report(bundle, rows)


@pytest.fixture(scope="module")
def report(built):
    return built[0]


@pytest.fixture(scope="module")
def detail(built):
    return built[1]


@pytest.fixture(scope="module")
def pack(built):
    return built[2]


# ------------------------------------------------------------------ driver groups
def test_every_model_column_is_in_exactly_one_driver_group(bundle):
    mapping = R.column_groups(bundle["feature_names"])
    assert len(mapping) == 59 and set(mapping.values()) <= set(R.GROUPS)


def test_a_column_in_no_group_is_an_error():
    with pytest.raises(ValueError):
        R.column_groups(["a_column_nobody_assigned"])


def test_suppressed_groups_are_real_groups_with_a_written_reason():
    assert set(R.SUPPRESSED) <= set(R.GROUPS) and all(len(v) > 20 for v in R.SUPPRESSED.values())
    assert {"experience", "absence_and_leave", "personal_background"} == set(R.SUPPRESSED)


def test_every_shown_group_has_a_sentence_builder():
    assert set(R.SHOWN_GROUPS) - {"tenure"} <= set(R.REASON_BUILDERS)


# ------------------------------------------------------------------ SHAP
def test_shap_contributions_add_up_exactly_to_the_reported_score(pack, report):
    assert pack["additivity_error"].max() < 1e-9           # contributions + base == logit(reported score), every employee
    assert np.allclose(1 / (1 + np.exp(-(pack["sv"].sum(axis=1) + pack["base"]))), report.risk_score_12m, atol=5e-4)
    assert np.abs(pack["sv_raw"].sum(axis=1) + pack["base_raw"] - pack["raw_logit"]).max() < 1e-9


def test_calibration_is_a_straight_line_in_log_odds_and_shap_is_scaled_by_its_slope(bundle, pack):
    slope, intercept = R.calibration_line(bundle)
    assert abs(slope - 1.28) < 0.01 and np.allclose(pack["sv"], slope * pack["sv_raw"])        # slope 1.28, NOT close to 1: reasons must be on the reported scale
    assert abs(pack["base"] - (slope * pack["base_raw"] + intercept)) < 1e-12


def test_exact_shap_agrees_with_the_shap_library_except_where_the_library_is_off(bundle, pack):
    import shap
    ex = shap.TreeExplainer(bundle["booster"], shap.maskers.Independent(pack["Z"], max_samples=len(pack["Z"])), feature_perturbation="interventional")
    lib = np.asarray(ex.shap_values(pack["Z"], check_additivity=False))
    diff = np.abs(lib - pack["sv_raw"]).max(axis=1)
    assert np.median(diff) < 1e-3 and (diff < 1e-3).mean() > 0.98 and diff.max() < 0.03


def test_exact_shap_adds_up_for_any_background(bundle, rows):
    Z = bundle["pipeline"].transform(rows)
    bg = Z[::7]
    phi, base = R.exact_shap(bundle["booster"], Z[:50], bg)
    assert np.abs(phi.sum(axis=1) + base - bundle["booster"].predict(Z[:50], raw_score=True)).max() < 1e-9
    assert abs(base - bundle["booster"].predict(bg, raw_score=True).mean()) < 1e-9


def test_group_effects_add_up_to_the_same_total(pack):
    assert np.allclose(pack["group_shap"].sum(axis=1), pack["sv"].sum(axis=1))


def test_score_splits_into_base_top3_other_shown_and_hidden(detail):
    total = detail.base_logodds + detail.effect_top3 + detail.effect_other_shown + detail.effect_hidden
    assert np.abs(total - detail.score_logodds).max() < 1e-9 and np.abs(detail.score_logodds - np.log(detail.probability / (1 - detail.probability))).max() < 1e-9


def test_group_counts_are_what_the_documentation_says(bundle):
    assert len(R.GROUPS) == 20 and len(R.SHOWN_GROUPS) == 17 and len(R.SUPPRESSED) == 3
    names = bundle["feature_names"]
    assert sum(c.startswith("department_id_") for c in names) == 10 and len(names) == 59
    doc = (ROOT / "attrition_risk.py").read_text().split('"""')[1]
    assert "20 driver groups" in doc and "17 can be shown" in doc and "10 one-hot department" in doc and "24" not in doc and "six" not in doc.lower()


def test_default_reference_is_the_scored_employees(pack):
    assert abs(pack["base_raw"] - pack["raw_logit"].mean()) < 1e-9


def test_explanations_do_not_change_the_score(bundle, rows, detail):
    again = A.predict_risk(bundle, rows)
    assert np.allclose(again.probability, detail.probability)


# ------------------------------------------------------------------ format
def test_columns_equal_the_sample_file(report, sample):
    assert list(report.columns) == list(sample.columns)


def test_430_rows_same_employees_in_the_same_order(report, rows, sample):
    assert len(report) == 430 and report.employee_id.is_unique
    assert (report.employee_id.to_numpy() == rows.employee_id.to_numpy()).all() and (report.employee_id.to_numpy() == sample.employee_id.to_numpy()).all()


def test_ids_dates_and_departments(report, rows):
    assert report.prediction_id.tolist() == [f"AR-{i:04d}" for i in range(1, 431)]
    assert (report.as_of_date == "2026-09-30").all()
    assert (report.department_id.to_numpy() == rows.department_id.to_numpy()).all()


def test_score_is_the_rounded_calibrated_probability(bundle, rows, report):
    p = A.predict_risk(bundle, rows).probability.to_numpy()
    assert np.allclose(report.risk_score_12m, np.round(p, 3)) and report.risk_score_12m.between(0, 1).all()


def test_saved_model_still_gives_the_first_five_scores_of_the_metadata(report):
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())["expected_sample_predictions"]
    assert report.employee_id.head(5).tolist() == meta["employee_id"]
    assert np.allclose(pd.read_csv(REP / "task14_attrition_risk.csv").risk_score_12m.head(5), np.round(meta["probability"], 3), atol=1e-3)


def test_bands_follow_the_company_rule(report, detail):
    assert (report.risk_band.to_numpy() == risk_bands(detail.probability)).all()
    assert report.risk_band.value_counts().to_dict() == {"Low": 301, "Medium": 86, "High": 43}
    p = detail.probability
    assert p[report.risk_band == "High"].min() >= p[report.risk_band == "Medium"].max()
    assert p[report.risk_band == "Medium"].min() >= p[report.risk_band == "Low"].max()


def test_every_row_says_it_needs_human_review(report):
    assert (report.model_version == "attrition-v2").all()
    assert report.model_note.str.contains("human review").all() and report.model_note.str.contains("never a decision").all()
    assert report.model_note.str.contains("High = top 10%, Medium = next 20%").all()
    assert report.model_note.str.contains("estimated chance (0 to 1) of leaving within 12 months", regex=False).all() and report.model_note.str.contains("not a promise").all()


# ------------------------------------------------------------------ the reasons
def test_three_clean_reasons_per_row(report):
    r = report[REASONS]
    assert not r.isna().any().any() and (r.apply(lambda c: c.str.len()) > 10).all().all()
    assert not r.stack().str.contains(r"\bnan\b|None|NaN", regex=True).any()
    assert r.stack().str.match(r"^(Raises|Lowers) risk( a lot| a little)?: ").all() and r.stack().str.len().max() <= 160


def test_the_three_reasons_are_three_different_drivers(detail):
    assert (detail[["group_1", "group_2", "group_3"]].nunique(axis=1) == 3).all()


def test_reasons_are_the_largest_shown_drivers(detail, pack):
    g = pack["group_shap"]
    shown = [c for c in g.columns if c not in R.SUPPRESSED]
    for i in range(len(detail)):
        order = g.iloc[i][shown].abs().sort_values(ascending=False, kind="mergesort").index[:3].tolist()
        assert sorted(order) == sorted(detail.loc[i, ["group_1", "group_2", "group_3"]].tolist())
    assert (detail.shap_1.abs() >= detail.shap_2.abs() - 1e-12).all() and (detail.shap_2.abs() >= detail.shap_3.abs() - 1e-12).all()


def test_the_words_raises_and_lowers_follow_the_sign_of_the_effect(report, detail):
    for j in (1, 2, 3):
        raises = report[f"top_reason_{j}"].str.startswith("Raises")
        assert (raises.to_numpy() == (detail[f"shap_{j}"] > 0).to_numpy()).all()


def test_effect_size_words_follow_the_size_of_the_effect(report, detail):
    for j in (1, 2, 3):
        a = detail[f"shap_{j}"].abs()
        t = report[f"top_reason_{j}"]
        assert (t.str.contains(" a lot:") == (a >= R.BIG_EFFECT)).all() and (t.str.contains(" a little:") == (a < R.SMALL_EFFECT)).all()


def test_never_shown_drivers_are_never_a_reason(report, detail):
    shown = detail[["group_1", "group_2", "group_3"]].stack()
    assert not shown.isin(list(R.SUPPRESSED)).any()
    text = " ".join(report[REASONS].stack().str.lower())
    for word in ["experience", "attendance", "absen", "paid leave", "unpaid", "college", "education", "gender", "female", "male", "work location"]:
        assert word not in text, word
    assert not re.search(r"\bage\b|\byears old\b", text)


def test_plain_english_no_tool_words(report):
    text = " ".join(report[REASONS].stack().str.lower())
    for w in ["shap", "log-odds", "logit", "feature", "model", "one-hot", "z-score", "standardi", "calibrat", "ensemble", "gradient", "probability"]:
        assert w not in text, w


def test_tenure_is_worded_as_a_pattern_never_as_a_verdict_on_new_joiners(report):
    t = report[REASONS].stack()
    t = t[t.str.contains(r"^(?:Raises|Lowers) risk[ a-z]*: \d+ (?:months?|years?)(?: \d+ months?)? at the company", regex=True)]
    assert len(t) > 0
    assert t.str.contains("a pattern across people, not about this person").all() and not t.str.contains("new joiner", case=False).any()


# ------------------------------------------------------------------ the lookup, one rule at a time
@pytest.fixture(scope="module")
def vals(bundle, rows):
    return R.display_values(bundle, rows.head(3))


def _with(vals, **kw):
    v = vals.iloc[0].copy()
    for k, x in kw.items():
        v[k] = x
    return v


def test_missing_engagement_is_said_not_invented(vals):
    ref = vals.median(numeric_only=True)
    t = R.reason_text("engagement", 0.2, _with(vals, last_engagement_score=np.nan), ref)
    assert "no engagement survey answer on record" in t and "not a fault" in t and "nan" not in t.lower()


def test_new_joiner_without_rating_reads_as_not_appraised_yet(vals):
    ref = vals.median(numeric_only=True)
    t = R.reason_text("performance", 0.2, _with(vals, last_performance_rating=np.nan, not_appraised=1), ref)
    assert "not appraised so far" in t


def test_numbers_come_with_the_typical_value(vals):
    ref = vals.median(numeric_only=True)
    t = R.reason_text("engagement", 0.2, _with(vals, last_engagement_score=2.0), ref)
    assert "2.0 out of 5" in t and "the typical" in t and "average" not in t


def test_engagement_wording_says_how_far_from_typical(vals):
    ref = vals.median(numeric_only=True)
    ref["last_engagement_score"] = 3.6
    say = lambda s: R.reason_text("engagement", 0.2, _with(vals, last_engagement_score=s), ref)
    assert "3.5 out of 5, a little below the typical 3.6" in say(3.5)       # the case that used to read 'average 3.5 raises risk'
    assert "1.4 out of 5, well below the typical 3.6" in say(1.4) and "4.4 out of 5, above the typical 3.6" in say(4.4) and "about the same as the typical 3.6" in say(3.6)
    assert "a little above the typical 3.6" in say(3.8)


def test_typical_value_is_the_middle_not_the_mean(bundle, rows):
    v = R.display_values(bundle, rows)
    _, _, pack_ = R.build_risk_report(bundle, rows)
    assert abs(pack_["reference"]["last_engagement_score"] - v["last_engagement_score"].median()) < 1e-12 and v["last_engagement_score"].median() != v["last_engagement_score"].mean()


def test_no_reason_says_average(report):
    assert not report[REASONS].stack().str.contains("average", case=False).any()


def test_counts_are_singular_or_plural(vals):
    ref = vals.median(numeric_only=True)
    one = R.reason_text("manager_changes", 0.2, _with(vals, manager_changes_12m=1), ref)
    two = R.reason_text("manager_changes", 0.2, _with(vals, manager_changes_12m=2), ref)
    none = R.reason_text("manager_changes", -0.2, _with(vals, manager_changes_12m=0), ref)
    assert "1 manager change in" in one and "2 manager changes in" in two and "no manager change" in none


def test_raises_and_lowers_and_sizes(vals):
    ref = vals.median(numeric_only=True)
    v = _with(vals, manager_changes_12m=1)
    assert R.reason_text("manager_changes", 0.5, v, ref).startswith("Raises risk a lot:")
    assert R.reason_text("manager_changes", 0.2, v, ref).startswith("Raises risk:")
    assert R.reason_text("manager_changes", -0.05, v, ref).startswith("Lowers risk a little:")


def test_tenure_is_written_in_years_and_months_and_both_directions_carry_the_caveat(vals):
    ref = vals.median(numeric_only=True)
    up = R.reason_text("tenure", 0.2, _with(vals, tenure_months=14), ref)
    down = R.reason_text("tenure", -0.2, _with(vals, tenure_months=56), ref)
    assert "14 months at the company" in up and "links this stage with leaving more often" in up and "4 years 8 months at the company" in down and "links this stage with leaving less often" in down
    assert "not about this person" in up and "not about this person" in down


def test_pay_level_wording(vals):
    ref = vals.median(numeric_only=True)
    assert "10% below the role midpoint (0.90x)" in R.reason_text("pay_level", 0.2, _with(vals, comp_ratio=0.9), ref)
    assert "close to the role midpoint" in R.reason_text("pay_level", 0.2, _with(vals, comp_ratio=1.01), ref)


# ------------------------------------------------------------------ every sentence reflects the columns that actually carry the effect
class _Spy:
    """Wraps a row (or the typical values) and records which fields a sentence builder reads."""
    def __init__(self, series):
        self.series, self.read = series, set()

    def __getitem__(self, key):
        self.read.add(key)
        return self.series[key]


def test_each_sentence_reads_every_field_of_its_driver_and_no_other(bundle, pack):
    names = pack["names"]
    vals, ref = pack["values"], pack["reference"]
    for group in R.REASON_BUILDERS:
        allowed = R.driver_fields(group, names)
        reads = set()
        for i in range(0, len(vals), 5):
            for sign in (1, -1):
                v, r = _Spy(vals.iloc[i]), _Spy(ref)
                R.reason_text(group, sign * 0.2, v, r)
                reads |= v.read | r.read
        assert reads <= allowed, (group, sorted(reads - allowed))                 # never mentions something the driver is not made of
        assert allowed - R.FLAG_FIELDS <= reads, (group, sorted(allowed - R.FLAG_FIELDS - reads))   # never leaves out a column that can carry the effect


def test_every_shown_driver_has_a_builder_and_every_builder_a_driver():
    assert set(R.REASON_BUILDERS) | {"tenure"} == set(R.SHOWN_GROUPS)


def test_the_column_carrying_most_of_a_reason_is_listed_first_and_belongs_to_the_reason(detail, pack):
    names, cg = pack["names"], R.column_groups(pack["names"])
    for j in (1, 2, 3):
        for i in range(len(detail)):
            g = detail.loc[i, f"group_{j}"]
            first = detail.loc[i, f"columns_{j}"].split(";")[0].split("=")[0].strip()
            cols = [k for k, c in enumerate(names) if cg[c] == g]
            assert first == names[cols[int(np.argmax(np.abs(pack["sv"][i, cols])))]] and cg[first] == g
            assert R.source_field(first) in R.driver_fields(g, names)


def test_the_effect_of_a_reason_is_the_sum_of_its_columns(detail, pack):
    names, cg = pack["names"], R.column_groups(pack["names"])
    for j in (1, 2, 3):
        for i in range(0, len(detail), 3):
            g = detail.loc[i, f"group_{j}"]
            assert abs(sum(pack["sv"][i, k] for k, c in enumerate(names) if cg[c] == g) - detail.loc[i, f"shap_{j}"]) < 1e-12


def test_numbers_in_a_sentence_are_the_persons_own_values(report, rows, pack):
    vals = pack["values"].reset_index(drop=True)
    patterns = {"engagement survey score is ([0-9.]+) out of 5": ("last_engagement_score", 1), "last performance rating is ([0-9.]+) out of 5": ("last_performance_rating", 1),
                "commute distance is ([0-9]+) km": ("commute_distance_km", 0), "works from home on ([0-9]+)% of days": ("wfh_share_3m", "pct"),
                "works ([0-9.]+) hours a day": ("avg_hours_worked_3m", 1), r"\(([0-9.]+)x\)": ("comp_ratio", 2), "department (D[0-9]+)": ("department_id", "str"),
                "work mode is (\\w+)": ("work_mode", "str")}
    seen = {k: 0 for k in patterns}
    for i in range(len(report)):
        for j in (1, 2, 3):
            text = report.loc[i, f"top_reason_{j}"]
            for pat, (field, kind) in patterns.items():
                m = re.search(pat, text)
                if not m:
                    continue
                seen[pat] += 1
                want = vals.loc[i, field]
                if kind == "str":
                    assert m.group(1) == str(want), (text, want)
                elif kind == "pct":
                    assert int(m.group(1)) == round(want * 100), (text, want)
                else:
                    assert m.group(1) == f"{want:.{kind}f}", (text, want)         # same rounding as the sentence itself
    assert all(v > 0 for k, v in seen.items() if "department" not in k), seen          # department is rarely a top-3 reason; its sentence is covered below


def test_pay_raise_sentence_is_about_what_carries_the_effect(bundle, rows):
    """Regression: the first version read months-since-raise and 'no raise yet' while the effect sat in raise_drought_ratio."""
    _, det, pk = R.build_risk_report(bundle, rows)
    names = pk["names"]
    ratio_col = names.index("raise_drought_ratio")
    cols = [k for k, c in enumerate(names) if R.column_groups(names)[c] == "pay_raise"]
    assert (np.abs(pk["sv"][:, ratio_col]) > 0).any() and R.driver_fields("pay_raise", names) >= {"raise_drought_ratio", "raises_received", "last_raise_pct", "months_since_last_raise"}
    hit = det.index[(det[["group_1", "group_2", "group_3"]] == "pay_raise").any(axis=1)]
    assert len(hit) > 0


def test_pay_raise_and_work_setup_sentences_carry_all_their_facts(vals):
    ref = vals.median(numeric_only=True)
    raised = R.reason_text("pay_raise", 0.2, _with(vals, raises_received=3, no_raise_yet=0, months_since_last_raise=5, last_raise_pct=6.2, raise_drought_ratio=0.12), ref)
    assert "3 pay raises so far" in raised and "the last was 6.2%" in raised and "5 months ago" in raised and "12% of the time at the company" in raised
    assert "no pay raise since joining" in R.reason_text("pay_raise", 0.2, _with(vals, raises_received=0, no_raise_yet=1, months_since_last_raise=6), ref)
    wfh = R.reason_text("work_setup", 0.2, _with(vals, wfh_share_3m=0.06, work_mode="Onsite"), ref)
    assert "works from home on 6% of days" in wfh and "work mode is Onsite" in wfh
    assert "promotions so far" in R.reason_text("promotion", 0.2, _with(vals, promotions_received=2, never_promoted=0, months_since_last_promotion=14), ref)
    assert "annual pay is" in R.reason_text("pay_level", 0.2, _with(vals), ref)
    dep = R.reason_text("department", 0.2, _with(vals, department_id="D08", dept_attrition_rate_prior_12m=0.177), ref)
    assert "18% of department D08 left last year" in dep and "not about this person" in dep


# ------------------------------------------------------------------ band edge, overlap, repeatability
def test_band_edge_flag_marks_ranks_within_eight_of_a_cut_off(detail):
    r = detail.rank_high_to_low
    expect = ((r - 43.5).abs() <= 8) | ((r - 129.5).abs() <= 8)
    assert (detail.near_band_edge == expect).all() and int(detail.near_band_edge.sum()) == 32


def test_333_scored_employees_are_also_in_the_training_data(detail):
    _, _, groups = F.load_attrition()
    assert int(detail.employee_id.isin(set(groups)).sum()) == 333


def test_rebuilding_gives_the_same_report(bundle, rows, report):
    again, _, _ = R.build_risk_report(bundle, rows)
    pd.testing.assert_frame_equal(report, again)


def test_saved_csv_matches_a_rebuild(report):
    saved = pd.read_csv(REP / "task14_attrition_risk.csv")
    for c in ["prediction_id", "employee_id", "department_id", "as_of_date", "risk_band", "model_version", "model_note"]:
        assert (saved[c] == report[c]).all(), c
    assert np.allclose(saved.risk_score_12m, report.risk_score_12m, atol=1e-9)
    same = np.mean([(saved.loc[i, REASONS] == report.loc[i, REASONS]).all() for i in range(len(saved))])
    assert same >= 0.98                                   # near-ties between two drivers may order differently on another machine
    assert (REP / "task14_attrition_risk.sha256").read_text().strip() == hashlib.sha256((REP / "task14_attrition_risk.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------ nothing earlier was touched, no protected data used
def test_earlier_task_files_are_the_ones_the_model_was_built_from():
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())["trained_on"]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()          # same rule as tests/test_attrition_model.py: line endings are not content
    assert sha(ROOT / "features.py") == meta["features_py_sha256"]
    assert sha(D / "attrition_dataset.csv") == meta["data_sha256"]


def test_no_gender_age_or_college_column_in_the_outputs(report, detail):
    for cols in (report.columns, detail.columns):
        assert not [c for c in cols if re.search(r"gender|age_|college", c)]


def test_module_never_reads_the_validation_vault():
    import ast
    tree = ast.parse((ROOT / "attrition_risk.py").read_text())
    tree.body = tree.body[1:]                                # drop the module docstring; comments are not in the tree
    code = ast.unparse(tree)
    assert "read_csv" not in code and "protected_attributes" not in code and "Validation_Vault" not in code


# ------------------------------------------------------------------ evidence files
def test_evidence_files_exist_and_have_the_expected_shape():
    ten = pd.read_csv(REP / "task14_sample_10_rows.csv")
    assert len(ten) == 10 and ten.risk_band.value_counts().to_dict() == {"High": 4, "Medium": 3, "Low": 3}
    assert len(pd.read_csv(REP / "task14_wording_review.csv")) == 7
    assert len(pd.read_csv(REP / "task14_requirement_audit.csv")) == 9
    assert len(pd.read_csv(REP / "task14_reference_sensitivity.csv")) == 2
    imp = pd.read_csv(REP / "task14_driver_importance.csv")
    assert set(imp.loc[imp.shown_as_reason == "no", "driver_group"]) == set(R.SUPPRESSED)
    assert (REP / "figures" / "task14_shap_summary.png").stat().st_size > 20_000
    assert len(pd.read_csv(REP / "task14_risk_detail.csv")) == 430


# ------------------------------------------------------------------ human review and never-shown drivers are documented
DOC = (ROOT / "docs" / "task14_risk_report.md").read_text()


def test_human_review_log_records_the_owner_reported_review_and_invents_nothing():
    log = pd.read_csv(REP / "task14_human_review_log.csv", keep_default_na=False)
    ten = pd.read_csv(REP / "task14_sample_10_rows.csv")
    assert len(log) == 10 and log.prediction_id.tolist() == ten.prediction_id.tolist()
    assert (log.read_aloud_by_a_person == "DONE (reported by the project owner)").all()
    assert (log[["reviewer_name", "review_date", "any_reason_confusing_or_unfair", "wording_change_needed"]] == "").all().all()      # not given to me, so not invented


def test_documentation_has_the_sections_and_the_honest_statements():
    for head in ["## What the score means", "## Human review", "## Drivers the model uses but HR never sees as a reason", "## Limits"]:
        assert head in DOC, head
    assert "done, as reported by the project owner" in DOC and "not given to me and are not recorded" in DOC and "slope 1.28" in DOC and "20 driver groups" in DOC and "10 one-hot department" in DOC
    body = DOC.split("## What changed after the first version")[0]          # that section quotes the old mistakes on purpose
    assert "## What changed after the first version of Task 14" in DOC
    for wrong in ["24 drivers", "six department", "exact tree SHAP", "company average", "close to 1"]:
        assert wrong not in body, wrong


def test_suppressed_features_file_matches_the_code_and_the_data(detail):
    s = pd.read_csv(REP / "task14_suppressed_features.csv")
    assert set(s.driver_group) == set(R.SUPPRESSED) and (s.still_used_by_model == "yes").all()
    for _, r in s.iterrows():
        assert r.why_never_shown == R.SUPPRESSED[r.driver_group] and r.mean_abs_effect > 0 and 0 < r.share_of_total_effect < 0.2
        assert r.people_with_it_in_top3_of_all_groups == detail.suppressed_in_top.fillna("").str.split(",").apply(lambda x: r.driver_group in x).sum()
        assert r.people_with_it_in_top5_of_all_groups >= r.people_with_it_in_top3_of_all_groups
    assert detail.effect_hidden.abs().max() < 0.1


def test_sentence_column_check_file_shows_every_reason_is_fully_covered():
    c = pd.read_csv(REP / "task14_sentence_column_check.csv")
    assert set(c.driver) <= set(R.REASON_BUILDERS) | {"tenure"} and c.reasons.sum() == 1290
    assert (c.mean_share > 0.999).all() and (c.min_share >= 0.99).all()
