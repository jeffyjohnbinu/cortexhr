"""Task 16 checks: the data is sound, events are classified and handled, the forecast never sees the future, ranges are ordered and honest,
the output matches the sample file's format, and the saved files equal what the code produces. Run:  pytest -v tests/test_forecast.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import forecast as F  # noqa: E402

REP = ROOT / "reports"
AS_OF = pd.Timestamp("2026-09-01")


@pytest.fixture(scope="module")
def hist():
    return F.load_history()


@pytest.fixture(scope="module")
def events():
    return F.load_events()


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(F.CSV / "sample_forecast.csv", parse_dates=["forecast_month"])


@pytest.fixture(scope="module")
def errs(hist, events):
    return F.rolling_errors(hist, events, F.origins_between(F.FIRST_ORIGIN, AS_OF - pd.offsets.MonthBegin(1)))


@pytest.fixture(scope="module")
def art(hist, events, errs):
    return F.build_artifact(hist, events, errs, AS_OF)


# ---------------------------------------------------------------- data and events
def test_history_is_complete_and_adds_up(hist):
    assert hist.month.nunique() == 81 and (hist.groupby("department_id").size() == 81).all()
    assert (hist.headcount_start + hist.hires - hist.exits + hist.transfers_in - hist.transfers_out == hist.headcount_end).all()
    parts = hist[hist.department_id != "ALL"].groupby("month")[["headcount_end", "hires", "exits"]].sum()
    whole = hist[hist.department_id == "ALL"].set_index("month")[["headcount_end", "hires", "exits"]]
    assert (parts.values == whole.values).all()


def test_every_event_is_classified(events):
    assert set(events.event_id) <= set(F.EVENT_KIND)
    assert {k for k, v in F.EVENT_KIND.items() if v != "other"} == {"EV-01", "EV-03", "EV-05", "EV-06", "EV-07"}


def test_event_flags_hit_the_right_departments_and_months(events):
    idx = pd.date_range("2020-01-01", "2027-03-01", freq="MS")
    f_any = F.event_flags(idx, "D05", events)                       # the freeze is company-wide
    assert list(idx[f_any.freeze == 1]) == list(pd.date_range("2020-04-01", "2020-06-01", freq="MS"))
    assert f_any.drive.sum() == 0                                     # D05 never had a drive
    d01 = F.event_flags(idx, "D01", events)
    assert list(idx[d01.drive == 1]) == list(pd.date_range("2023-07-01", "2023-08-01", freq="MS"))
    d03 = F.event_flags(idx, "D03", events)
    assert list(idx[d03.drive == 1]) == list(pd.date_range("2025-01-01", "2025-06-01", freq="MS"))
    future = idx[idx > AS_OF]
    assert F.event_flags(future, "D01", events).sum().sum() == 0      # nothing planned in the forecast window


# ---------------------------------------------------------------- baselines
def test_sample_baseline_method_is_reproduced_exactly(hist, sample):
    for s in ["ALL"] + F.DEPTS:
        y = F.series_of(hist, s).headcount_end.astype(float)
        want = sample[(sample.metric == "headcount_end") & (sample.department_id == s)].forecast_value.values
        assert np.allclose(F.sample_baseline(y).round(1).values, want), s
    a = F.series_of(hist, "ALL")
    want = sample[sample.metric == "attrition_rate_monthly_pct"].forecast_value.values
    assert np.allclose(F.attrition_sample_baseline(a.attrition_rate_monthly_pct).round(2).values, want)


def test_seasonal_naive_drift_is_last_year_plus_trend():
    y = pd.Series(np.arange(100, 124, dtype=float), index=pd.date_range("2024-01-01", periods=24, freq="MS"))
    f = F.seasonal_naive_drift(y)
    assert np.allclose(f.values, y.iloc[-1] + (y.iloc[-12 + 1:-12 + 7].values - y.iloc[-12]))


# ---------------------------------------------------------------- the model never sees the future
def test_fit_ignores_everything_after_as_of(hist, events):
    base = F.fit(hist, events, "2025-06")
    changed = hist.copy()
    later = changed.month > "2025-06-01"
    changed.loc[later, ["hires", "exits", "headcount_end", "headcount_start"]] = 999
    assert F.fit(changed, events, "2025-06") == base


def test_event_months_do_not_leak_into_the_levels(hist, events):
    # a drive in D01 (Jul-Aug 2023) must not change D01's hires level, a freeze month must not change the exit rate
    base = F.fit(hist, events, "2024-06")
    h2 = hist.copy()
    m = (h2.department_id == "D01") & h2.month.isin(pd.to_datetime(["2023-07-01", "2023-08-01"]))
    h2.loc[m, "hires"] = 80
    assert F.fit(h2, events, "2024-06")["own_hires_per_month"]["D01"] == base["own_hires_per_month"]["D01"]
    b2 = F.fit(hist, events, "2021-06")
    h3 = hist.copy()
    f = (h3.department_id == "ALL") & h3.month.isin(pd.date_range("2020-04-01", "2020-06-01", freq="MS"))
    h3.loc[f, "exits"] = 50
    assert F.fit(h3, events, "2021-06")["exit_rate"] == b2["exit_rate"]


def test_ordinary_months_do_change_the_levels(hist, events):
    base = F.fit(hist, events, "2026-09")
    h2 = hist.copy()
    m = (h2.department_id == "D01") & (h2.month == "2026-08-01")
    h2.loc[m, "hires"] += 12
    assert F.fit(h2, events, "2026-09")["own_hires_per_month"]["D01"] > base["own_hires_per_month"]["D01"]


# ---------------------------------------------------------------- paths and output
def test_paths_account_for_every_person(hist, events):
    st = F.fit(hist, events, AS_OF)
    p = F.predict_paths(st)
    assert np.allclose(p.headcount_end, p.headcount_start + p.hires - p.exits)
    for d, g in p.groupby("department_id"):
        g = g.sort_values("month")
        assert g.headcount_start.iloc[0] == st["last_headcount"][d]
        assert np.allclose(g.headcount_start.values[1:], g.headcount_end.values[:-1])


def test_company_forecast_is_the_sum_of_its_parts(art):
    fc = F.forecast_table(art["state"], art["ranges"])
    hc = fc[fc.metric == "headcount_end"].pivot(index="forecast_month", columns="department_id", values="forecast_value")
    assert np.allclose(hc[F.DEPTS].sum(axis=1) + art["state"]["fixed_headcount"], hc["ALL"], atol=0.6)   # each part is rounded to 0.1


def test_output_matches_the_sample_file_format(art, sample):
    fc = F.forecast_table(art["state"], art["ranges"])
    assert list(fc.columns) == list(sample.columns)
    assert len(fc) == len(sample) == 72
    assert list(fc.metric) == list(sample.metric) and list(fc.department_id) == list(sample.department_id)
    assert list(fc.forecast_id) == list(sample.forecast_id)
    assert list(pd.to_datetime(fc.forecast_month)) == list(sample.forecast_month)
    assert (fc.trained_through == "2026-09").all() and (fc.model_version == F.MODEL_VERSION).all()
    assert fc[["forecast_value", "lower_80", "upper_80"]].notna().all().all()


def test_ranges_contain_the_point_and_never_narrow_with_distance(art):
    fc = F.forecast_table(art["state"], art["ranges"])
    assert ((fc.lower_80 <= fc.forecast_value) & (fc.forecast_value <= fc.upper_80)).all()
    assert (fc.lower_80 >= 0).all()
    for (m, d), g in fc.groupby(["metric", "department_id"]):
        w = (g.upper_80 - g.lower_80).values
        assert (np.diff(w) >= -0.11).all(), (m, d)                      # rounding to 0.1 or 0.01 only


def test_exits_table(art):
    ex = F.exits_table(art["state"], art["ranges"])
    assert len(ex) == 6 and (ex.lower_80 >= 0).all() and ((ex.lower_80 <= ex.forecast_value) & (ex.forecast_value <= ex.upper_80)).all()


# ---------------------------------------------------------------- honest ranges and backtest
def test_ranges_use_only_errors_known_at_the_time(errs):
    as_of = pd.Timestamp("2025-03-01")
    a = F.interval_quantiles(errs, as_of)
    poisoned = errs.copy()
    poisoned.loc[poisoned.target > as_of, "error"] = 1e6
    assert F.interval_quantiles(poisoned, as_of) == a
    assert max(a["headcount_end|ALL"]["n"]) < max(F.interval_quantiles(errs, AS_OF)["headcount_end|ALL"]["n"])


def test_holdout_does_not_see_the_hidden_months(hist, events, errs):
    origin = pd.Timestamp(F.HOLDOUT_ORIGIN)
    before = errs[errs.target <= origin]
    a = F.holdout(hist, events, before)
    h2 = hist.copy()
    later = h2.month > origin
    h2.loc[later, ["hires", "exits", "headcount_end"]] = 0
    b = F.holdout(h2, events, before)
    m = lambda d: d[d.model == "flow-v1"][["series", "month", "forecast", "lower_80", "upper_80"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(m(a), m(b))
    assert set(a.month) == set(pd.date_range("2026-04-01", "2026-09-01", freq="MS"))


def test_model_beats_the_sample_file_method_in_the_rolling_backtest(errs):
    e = errs[(errs.metric == "headcount_end") & (errs.series == "ALL") & (errs.origin <= F.SELECTION_LAST_ORIGIN)]
    mae = e.assign(a=e.error.abs()).groupby("model").a.mean()
    assert mae["flow-v1"] < mae[["sample_baseline", "naive", "seasonal_naive_drift", "drift12", "ets_damped"]].min()


def test_attrition_forecast_beats_the_same_month_average(errs):
    e = errs[(errs.metric == "attrition_rate_pct") & (errs.origin <= F.SELECTION_LAST_ORIGIN)]
    mae = e.assign(a=e.error.abs()).groupby("model").a.mean()
    assert mae["flow-v1"] < mae["sample_same_month_3y"]


def test_ranges_are_close_to_80_percent_out_of_sample(errs):
    cov = F.nested_coverage(errs, F.origins_between("2024-06-01", AS_OF - pd.offsets.MonthBegin(1))).set_index("group")
    assert set(cov.index) == {"headcount_end|ALL", "headcount_end|dept", "exits|ALL", "attrition_rate_pct|ALL"}
    assert cov.coverage.between(0.70, 0.90).all(), cov


# ---------------------------------------------------------------- events: sizes and what-if
def test_event_effect_sizes(hist, events):
    e = F.estimate_event_effects(hist, events).set_index(["effect_on", "event_kind"])
    assert e.loc[("hires", "freeze")].rate_ratio < 0.5 and e.loc[("hires", "freeze")].ci95_high < 1
    assert e.loc[("hires", "drive")].ci95_low > 1.0
    assert not e.loc[("exits", "freeze")].used_in_scenarios            # exits did not clearly change in the freeze


def test_scenarios_move_the_forecast_the_right_way(art):
    base = F.scenario_from_artifact(art, [])
    freeze = F.scenario_from_artifact(art, [{"kind": "freeze", "start": "2026-10-01", "end": "2026-12-01", "department_id": "ALL"}])
    drive = F.scenario_from_artifact(art, [{"kind": "drive", "start": "2026-10-01", "end": "2026-11-01", "department_id": "D01"}])
    assert (freeze.headcount_end.values[2:] < base.headcount_end.values[2:]).all()
    assert (drive.headcount_end.values[2:] > base.headcount_end.values[2:]).all()
    assert freeze.headcount_end.values[0] < base.headcount_end.values[0]
    official = F.forecast_table(art["state"], art["ranges"])
    assert np.allclose(base.headcount_end.values, official[(official.metric == "headcount_end") & (official.department_id == "ALL")].forecast_value.values, atol=0.06)


# ---------------------------------------------------------------- artifact and saved files
def test_artifact_rebuilds_the_forecast_without_the_history(art, tmp_path):
    p = tmp_path / "model.json"
    F.save_artifact(art, p)
    again = F.load_artifact(p)
    pd.testing.assert_frame_equal(F.forecast_from_artifact(again), F.forecast_table(art["state"], art["ranges"]))
    assert again["data_sha256"] == {k: v for k, v in art["data_sha256"].items()}


def test_saved_model_file_equals_a_fresh_fit(art):
    saved = F.load_artifact(ROOT / "models" / F.MODEL_VERSION / "model.json")
    assert saved["model_version"] == F.MODEL_VERSION and saved["as_of"] == "2026-09"
    assert json.dumps(saved["state"], sort_keys=True) == json.dumps(json.loads(json.dumps(art["state"])), sort_keys=True)
    assert saved["data_sha256"] == art["data_sha256"]


def test_saved_forecast_files_equal_the_code_output(art):
    saved = pd.read_csv(REP / "task16_forecast.csv")
    fresh = F.forecast_table(art["state"], art["ranges"])
    assert list(saved.columns) == list(fresh.columns)
    for c in ("forecast_value", "lower_80", "upper_80"):
        assert np.allclose(saved[c], fresh[c]), c
    assert list(saved.forecast_id) == list(fresh.forecast_id) and (saved.model_version == F.MODEL_VERSION).all()
    ex = pd.read_csv(REP / "task16_forecast_exits.csv")
    assert np.allclose(ex.forecast_value, F.exits_table(art["state"], art["ranges"]).forecast_value)


def test_evidence_files_exist():
    need = ["task16_data_checks", "task16_backtest_rolling", "task16_holdout_summary", "task16_holdout_detail", "task16_interval_coverage", "task16_event_handling",
            "task16_event_effects", "task16_tuning_grid", "task16_forecast", "task16_forecast_exits", "task16_scenarios", "task16_seasonality_tests"]
    for n in need:
        assert (REP / f"{n}.csv").stat().st_size > 0, n
    for n in ("task16_history", "task16_holdout", "task16_forecast", "task16_forecast_departments", "task16_error_by_horizon"):
        assert (REP / "figures" / f"{n}.png").stat().st_size > 5000, n
    assert (ROOT / "docs" / "task16_forecast_report.md").stat().st_size > 3000 and (ROOT / "models" / F.MODEL_VERSION / "MODEL_CARD.md").exists()


def test_tuning_table_has_every_setting_and_one_chosen_row():
    g = pd.read_csv(REP / "task16_tuning_grid.csv")
    assert len(g) == 18 and g.chosen.sum() == 1
    row = g[g.chosen].iloc[0]
    assert (row.event_free_months, row.own_weight, row.seasonal_strength) == (12, 0.5, 0.0)
    assert g.dept_relative_MAE.min() >= row.dept_relative_MAE - 0.02      # chosen row is within noise of the best department score
    assert g.company_MAE.min() == row.company_MAE                          # and has the lowest company error
