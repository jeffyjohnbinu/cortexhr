"""Task 16: headcount and exits forecast with honest ranges, a backtest and event handling.

What is in here (all plain functions, nothing runs on import):
  data      load_history(), load_events(), event_flags()
  model     fit(), predict_paths(), forecast_table()       the "headcount-flow-v1" model (hires minus exits, bottom-up)
  baselines sample_baseline(), seasonal_naive_drift(), drift12(), naive(), ets_damped(), attrition baselines
  backtest  rolling_errors(), interval_quantiles(), nested_coverage(), holdout()
  artifact  build_artifact(), forecast_from_artifact()      everything an API needs, no history required

How the model works, in four lines:
  1. Each department (D01..D10) gets hires per month and exits per month. Exits = one company-wide monthly exit rate x headcount at the
     start of the month. Hires = half the department's own recent average, half a company-wide hires-per-head rate x headcount.
  2. Months inside a workforce event (hiring freeze, hiring drive) are left out when the levels are learned, so a one-off drive is not
     copied into the future. Their size is estimated separately (event_effects) and is used for what-if scenarios.
  3. Company total = sum of departments + the Executive Office (always 1 person), so every number adds up.
  4. The 80% range is not a formula: it is the 10th and 90th percentile of the errors this same method made in the past, for the same
     number of months ahead (only errors that were already known at the time).
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
# statsmodels is imported inside the functions that use it (fitting, event sizes, the ETS comparator), so that serving a saved forecast
# (the live API) does not load it.

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "03_Data" / "csv"
MODEL_VERSION = "headcount-flow-v1"
HORIZON = 6
DEPTS = [f"D{i:02d}" for i in range(1, 11)]
FIXED_DEPT = "D00"                      # Executive Office: one person in every month of the history
OUTPUT_COLUMNS = ["forecast_id", "metric", "department_id", "forecast_month", "forecast_value", "lower_80", "upper_80", "method", "trained_through", "model_version"]
PARAMS = {"event_free_months": 12, "own_weight": 0.5, "exit_window": 36, "seasonal_strength": 0.0}
FIRST_ORIGIN = "2022-12-01"             # first month with 36 months of history behind it
SELECTION_LAST_ORIGIN = "2025-09-01"    # last origin whose 6 months ahead end before the hold-out starts
HOLDOUT_ORIGIN = "2026-03-01"           # hide Apr..Sep 2026 (the last 6 known months)
# what each event is, for the model. Anything not listed here is treated as 'other' (no direct effect on hiring is assumed).
EVENT_KIND = {"EV-01": "freeze", "EV-03": "drive", "EV-05": "drive", "EV-06": "drive", "EV-07": "drive",
              "EV-02": "other", "EV-04": "other", "EV-08": "other", "EV-09": "other"}


# ------------------------------------------------------------------ data
def load_history(folder: Path | str | None = None) -> pd.DataFrame:
    h = pd.read_csv(Path(folder or CSV) / "monthly_headcount_history.csv", parse_dates=["month"])
    return h.sort_values(["department_id", "month"]).reset_index(drop=True)


def load_events(folder: Path | str | None = None) -> pd.DataFrame:
    return pd.read_csv(Path(folder or CSV) / "workforce_events.csv", parse_dates=["start_date", "end_date"])


def _month(x) -> pd.Timestamp:
    return pd.Timestamp(x).to_period("M").to_timestamp()


def future_months(as_of, horizon: int = HORIZON) -> pd.DatetimeIndex:
    return pd.date_range(_month(as_of) + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")


def event_flags(months, dept: str, events: pd.DataFrame) -> pd.DataFrame:
    """One row per month, columns freeze / drive (1.0 if a hiring freeze or hiring drive applies to this department that month).
    An event for department 'ALL' applies to every department."""
    idx = pd.DatetimeIndex(months)
    f = pd.DataFrame(0.0, index=idx, columns=["freeze", "drive"])
    for e in events.itertuples():
        kind = EVENT_KIND.get(e.event_id, "other")
        if kind in f.columns and e.department_id in ("ALL", dept):
            f.loc[(idx >= e.start_date) & (idx <= e.end_date), kind] = 1.0
    return f


def series_of(hist: pd.DataFrame, dept: str, as_of=None) -> pd.DataFrame:
    s = hist[hist.department_id == dept].set_index("month").sort_index()
    return s if as_of is None else s[s.index <= _month(as_of)]


# ------------------------------------------------------------------ the model
def _poisson_rate(counts, exposure) -> tuple[float, float]:
    """Poisson regression of counts on a constant with log(exposure) as offset (statsmodels). Returns rate per head and its standard error."""
    import statsmodels.api as sm
    r = sm.GLM(np.asarray(counts, float), np.ones((len(counts), 1)), family=sm.families.Poisson(), offset=np.log(np.asarray(exposure, float))).fit()
    return float(np.exp(r.params[0])), float(r.bse[0])


def hires_seasonal_index(hist, events, as_of, strength: float = 0.0, start="2021-01-01") -> np.ndarray:
    """Month-of-year index for hires (12 numbers, mean 1) from event-free company months, shrunk towards 1 by (1 - strength).
    With strength 0 (the chosen setting) it is all ones. Kept so that the tuning table can be reproduced."""
    if strength == 0:
        return np.ones(12)
    import statsmodels.api as sm
    a = series_of(hist, "ALL", as_of)
    a = a[a.index >= start]
    ev = event_flags(a.index, "ALL", events)
    # a company-level month with a drive in ANY department is also left out
    for d in DEPTS:
        ev = ev.add(event_flags(a.index, d, events), fill_value=0)
    ok = (ev.sum(axis=1) == 0).values
    X = pd.get_dummies(pd.Categorical(a.index[ok].month, categories=range(1, 13)), drop_first=True).astype(float).values
    X = sm.add_constant(X, has_constant="add")
    m = sm.GLM(a.hires.values[ok], X, family=sm.families.Poisson(), offset=np.log(a.headcount_start.values[ok])).fit()
    fit = np.exp(m.params[0] + np.r_[0.0, m.params[1:]])
    return 1 + strength * (fit / fit.mean() - 1)


def fit(hist: pd.DataFrame, events: pd.DataFrame, as_of, params: dict | None = None) -> dict:
    """Learn the exit rate, the hires levels and the starting headcounts using data up to and including month as_of. Nothing after as_of is read."""
    p = {**PARAMS, **(params or {})}
    as_of = _month(as_of)
    si = hires_seasonal_index(hist, events, as_of, p["seasonal_strength"])
    # exits: one company-wide monthly rate, last exit_window months, hiring-freeze months left out
    a = series_of(hist, "ALL", as_of).iloc[-p["exit_window"]:]
    keep = event_flags(a.index, "ALL", events).freeze.values == 0
    exit_rate, exit_se = _poisson_rate(a.exits.values[keep], a.headcount_start.values[keep])
    # hires: last N event-free months of every department
    rows, own, last = [], {}, {}
    for d in DEPTS:
        s = series_of(hist, d, as_of)
        last[d] = int(s.headcount_end.iloc[-1])
        ef = event_flags(s.index, d, events)
        s = s[(ef.sum(axis=1) == 0).values].iloc[-p["event_free_months"]:]
        w = si[s.index.month - 1]
        own[d] = float((s.hires.values / w).mean())
        rows.append(pd.DataFrame({"hires": s.hires.values / w, "start": s.headcount_start.values}))
    pool = pd.concat(rows)
    pool_rate, pool_se = _poisson_rate(pool.hires.values, pool.start.values)
    return {"as_of": as_of.strftime("%Y-%m"), "params": p, "exit_rate": exit_rate, "exit_rate_se_log": exit_se, "hires_per_head": pool_rate,
            "hires_per_head_se_log": pool_se, "own_hires_per_month": own, "last_headcount": last, "fixed_headcount": int(series_of(hist, FIXED_DEPT, as_of).headcount_end.iloc[-1]),
            "seasonal_index": [float(x) for x in si]}


def estimate_event_effects(hist: pd.DataFrame, events: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """How much did a hiring freeze or a hiring drive change hires (and exits) in the past?
    Hires: a Poisson regression (statsmodels) with department effects and log headcount as offset is fitted on the months WITHOUT a freeze or drive.
    It says how many hires each department-month would normally have; observed / expected in the event months is the rate ratio (0.2 = hires were 80% lower),
    with an exact Poisson interval. (A regression with an event dummy breaks down for the freeze: zero hires in every freeze month.)
    Exits: company exits per head in freeze months against other months (Poisson regression with a freeze dummy).
    Read these as rough sizes: each kind has only a few occurrences. `used_in_scenarios` is True only where the effect is clearly not noise."""
    import statsmodels.api as sm
    from scipy import stats
    h = hist if as_of is None else hist[hist.month <= _month(as_of)]
    d = h[h.department_id.isin(DEPTS)].copy()
    ev = pd.concat([event_flags(g.month, dep, events).set_index(g.index) for dep, g in d.groupby("department_id")]).loc[d.index]
    base = (ev.sum(axis=1) == 0).values
    X = sm.add_constant(pd.get_dummies(d.department_id, drop_first=True).astype(float), has_constant="add")
    m = sm.GLM(d.hires.values[base], X.values[base], family=sm.families.Poisson(), offset=np.log(d.headcount_start.values[base])).fit()
    expected_all = m.predict(X.values, offset=np.log(d.headcount_start.values))
    out = []
    for kind in ("freeze", "drive"):
        sel = ev[kind].values == 1
        obs, exp_ = float(d.hires.values[sel].sum()), float(expected_all[sel].sum())
        lo = stats.chi2.ppf(0.025, 2 * obs) / 2 if obs > 0 else 0.0
        hi = stats.chi2.ppf(0.975, 2 * (obs + 1)) / 2
        p = 2 * min(stats.poisson.cdf(obs, exp_), stats.poisson.sf(obs - 1, exp_))
        out.append({"effect_on": "hires", "event_kind": kind, "rate_ratio": obs / exp_, "ci95_low": lo / exp_, "ci95_high": hi / exp_, "p_value": min(float(p), 1.0),
                    "department_months": int(sel.sum()), "observed": obs, "expected": exp_, "used_in_scenarios": bool(min(p, 1.0) < 0.05)})
    a = series_of(h, "ALL")
    fz = event_flags(a.index, "ALL", events)[["freeze"]]
    me = sm.GLM(a.exits.values, sm.add_constant(fz.values, has_constant="add"), family=sm.families.Poisson(), offset=np.log(a.headcount_start.values)).fit()
    lo, hi = np.exp(me.conf_int()[1])
    out.append({"effect_on": "exits", "event_kind": "freeze", "rate_ratio": float(np.exp(me.params[1])), "ci95_low": float(lo), "ci95_high": float(hi), "p_value": float(me.pvalues[1]),
                "department_months": int(fz.freeze.sum()), "observed": float(a.exits.values[fz.freeze.values == 1].sum()), "expected": float("nan"), "used_in_scenarios": bool(me.pvalues[1] < 0.05)})
    return pd.DataFrame(out)


def predict_paths(state: dict, scenario: list[dict] | None = None, effects: pd.DataFrame | None = None) -> pd.DataFrame:
    """Point forecast for every department and each of the next 6 months: hires, exits, headcount_end.
    scenario (optional) lists what-if events, e.g. [{'kind': 'freeze', 'start': '2026-10-01', 'end': '2026-12-01', 'department_id': 'ALL'}].
    Their size comes from `effects` (estimate_event_effects). Without a scenario no event is assumed, because none is planned."""
    p = state["params"]
    fm = future_months(state["as_of"])
    si = np.array(state["seasonal_index"])
    rows = []
    for d in DEPTS:
        y = float(state["last_headcount"][d])
        lvl = p["own_weight"] * state["own_hires_per_month"][d] + (1 - p["own_weight"]) * state["hires_per_head"] * y
        for t in fm:
            hm, em = 1.0, 1.0
            for sc in scenario or []:
                if sc["department_id"] in ("ALL", d) and _month(sc["start"]) <= t <= _month(sc["end"]):
                    r = effects[(effects.event_kind == sc["kind"]) & effects.used_in_scenarios].set_index("effect_on").rate_ratio
                    hm *= float(r.get("hires", 1.0))
                    em *= float(r.get("exits", 1.0))
            hires, exits = lvl * si[t.month - 1] * hm, state["exit_rate"] * y * em
            rows.append({"department_id": d, "month": t, "headcount_start": y, "hires": hires, "exits": exits, "headcount_end": y + hires - exits})
            y = y + hires - exits
    return pd.DataFrame(rows)


def company_paths(state: dict, paths: pd.DataFrame) -> pd.DataFrame:
    """Company total = departments + Executive Office, so the parts add up exactly. Also gives the monthly exit rate in percent."""
    g = paths.groupby("month")[["headcount_start", "hires", "exits", "headcount_end"]].sum()
    for c in ("headcount_start", "headcount_end"):
        g[c] += state["fixed_headcount"]
    g["attrition_rate_pct"] = 100 * g.exits / g.headcount_start
    return g


# ------------------------------------------------------------------ baselines
def _idx_after(y: pd.Series, H: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")


def naive(y: pd.Series, H: int = HORIZON) -> pd.Series:
    return pd.Series(float(y.iloc[-1]), index=_idx_after(y, H))


def drift12(y: pd.Series, H: int = HORIZON) -> pd.Series:
    d = (y.iloc[-1] - y.iloc[-13]) / 12
    return pd.Series(y.iloc[-1] + d * np.arange(1, H + 1), index=_idx_after(y, H))


def seasonal_naive_drift(y: pd.Series, H: int = HORIZON) -> pd.Series:
    """'Same as last year plus trend': last value plus what happened in the same months one year earlier."""
    path = np.array([y.iloc[-12 + k] - y.iloc[-12] for k in range(1, H + 1)])
    return pd.Series(y.iloc[-1] + path, index=_idx_after(y, H))


def sample_baseline(y: pd.Series, H: int = HORIZON, window: int = 36, strength: float = 0.5) -> pd.Series:
    """The method behind sample_forecast.csv ('linear trend (36m) + half-strength seasonality'). Reproduces its numbers exactly."""
    yy = y.iloc[-window:]
    t = np.arange(window)
    b, c = np.polyfit(t, yy.values, 1)
    seas = pd.Series(yy.values - (c + b * t), index=yy.index).groupby(yy.index.month).mean()
    fi = _idx_after(y, H)
    return pd.Series(c + b * np.arange(window, window + H) + strength * np.array([seas[m] for m in fi.month]), index=fi)


def ets_damped(y: pd.Series, H: int = HORIZON) -> pd.Series:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = ExponentialSmoothing(y.values.astype(float), trend="add", damped_trend=True, initialization_method="estimated").fit().forecast(H)
        except Exception:                                    # a flat or tiny series can break the optimiser: fall back to flat
            f = np.repeat(float(y.iloc[-1]), H)
    return pd.Series(f, index=_idx_after(y, H))


def attrition_sample_baseline(rate: pd.Series, H: int = HORIZON, years: int = 3) -> pd.Series:
    """The method behind the sample file's attrition rows: same calendar month, average of the last 3 years."""
    fi = _idx_after(rate, H)
    return pd.Series([rate[rate.index.month == m].iloc[-years:].mean() for m in fi.month], index=fi)


BASELINES = {"naive": naive, "drift12": drift12, "seasonal_naive_drift": seasonal_naive_drift, "sample_baseline": sample_baseline, "ets_damped": ets_damped}


# ------------------------------------------------------------------ backtest
def origins_between(first, last) -> pd.DatetimeIndex:
    return pd.date_range(_month(first), _month(last), freq="MS")


def rolling_errors(hist: pd.DataFrame, events: pd.DataFrame, origins, params: dict | None = None, with_baselines: bool = True) -> pd.DataFrame:
    """Run the method at every origin month using only data up to that month, and record forecast, actual and scale for each month ahead.
    Rows: model, series (ALL or D01..D10), metric (headcount_end / exits / attrition_rate_pct), origin, h, target, forecast, actual, scale.
    'scale' is headcount at the origin (used to put departments of different size on one scale). Rows without an actual yet are dropped."""
    last_known = hist.month.max()
    ALL = series_of(hist, "ALL")
    all_rate = 100 * ALL.exits / ALL.headcount_start
    out = []

    def add(model, series, metric, o, fc: pd.Series, actual: pd.Series, scale):
        for h, (t, f) in enumerate(fc.items(), start=1):
            if t in actual.index:
                out.append((model, series, metric, o, h, t, float(f), float(actual[t]), float(scale)))

    for o in pd.DatetimeIndex(origins):
        st = fit(hist, events, o, params)
        paths = predict_paths(st)
        comp = company_paths(st, paths)
        for d in DEPTS:
            act = series_of(hist, d).headcount_end
            add("flow-v1", d, "headcount_end", o, paths[paths.department_id == d].set_index("month").headcount_end, act, st["last_headcount"][d])
        n_all = float(ALL.headcount_end[o])
        add("flow-v1", "ALL", "headcount_end", o, comp.headcount_end, ALL.headcount_end, n_all)
        add("flow-v1", "ALL", "exits", o, comp.exits, ALL.exits, n_all)
        add("flow-v1", "ALL", "attrition_rate_pct", o, comp.attrition_rate_pct, all_rate, n_all)
        if not with_baselines:
            continue
        for name, fn in BASELINES.items():
            for d in ["ALL"] + DEPTS:
                s = series_of(hist, d, o).headcount_end.astype(float)
                add(name, d, "headcount_end", o, fn(s, HORIZON), series_of(hist, d).headcount_end, s.iloc[-1])
        r_o = all_rate[all_rate.index <= o]
        add("sample_same_month_3y", "ALL", "attrition_rate_pct", o, attrition_sample_baseline(r_o), all_rate, n_all)
        add("mean12", "ALL", "attrition_rate_pct", o, pd.Series(r_o.iloc[-12:].mean(), index=_idx_after(r_o, HORIZON)), all_rate, n_all)
        e_o = ALL.exits[ALL.index <= o]
        add("mean12", "ALL", "exits", o, pd.Series(e_o.iloc[-12:].mean(), index=_idx_after(e_o, HORIZON)), ALL.exits, n_all)
    e = pd.DataFrame(out, columns=["model", "series", "metric", "origin", "h", "target", "forecast", "actual", "scale"])
    e["error"] = e.actual - e.forecast
    return e[e.target <= last_known].reset_index(drop=True)


def accuracy(errs: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    g = errs.assign(abs_error=errs.error.abs(), sq=errs.error ** 2, pct=100 * errs.error.abs() / errs.actual.replace(0, np.nan)).groupby(list(by))
    return g.agg(MAE=("abs_error", "mean"), RMSE=("sq", lambda s: float(np.sqrt(s.mean()))), bias=("error", "mean"), MAPE_pct=("pct", "mean"), n=("error", "size"))


# ------------------------------------------------------------------ ranges (80%)
def interval_quantiles(errs: pd.DataFrame, as_of, model: str = "flow-v1", lo: float = 0.10, hi: float = 0.90) -> dict:
    """10th and 90th percentile of past errors for each number of months ahead. Only errors whose target month is <= as_of count (no peeking).
    Departments are pooled after dividing by sqrt(headcount at origin) (bigger teams swing more); company rows are kept on their own.
    The range can only widen with more months ahead (running max / min)."""
    as_of = _month(as_of)
    e = errs[(errs.model == model) & (errs.target <= as_of)]
    out = {}
    for key, sel, scaled in ((("headcount_end", "dept"), e[(e.metric == "headcount_end") & (e.series != "ALL")], True),
                             (("headcount_end", "ALL"), e[(e.metric == "headcount_end") & (e.series == "ALL")], False),
                             (("exits", "ALL"), e[e.metric == "exits"], False),
                             (("attrition_rate_pct", "ALL"), e[e.metric == "attrition_rate_pct"], False)):
        q_lo, q_hi, n = [], [], []
        for h in range(1, HORIZON + 1):
            s = sel[sel.h == h]
            v = s.error / np.sqrt(s.scale) if scaled else s.error
            q_lo.append(float(v.quantile(lo)) if len(v) else np.nan)
            q_hi.append(float(v.quantile(hi)) if len(v) else np.nan)
            n.append(int(len(v)))
        out["|".join(key)] = {"lo": [float(x) for x in np.minimum.accumulate(q_lo)], "hi": [float(x) for x in np.maximum.accumulate(q_hi)], "n": n, "scaled": scaled}
    return out


def apply_interval(point: float, h: int, q: dict, scale: float = 1.0) -> tuple[float, float]:
    """Range around a point forecast. The point is always inside its own range."""
    k = np.sqrt(scale) if q["scaled"] else 1.0
    return min(point + q["lo"][h - 1] * k, point), max(point + q["hi"][h - 1] * k, point)


def nested_coverage(errs: pd.DataFrame, origins, min_n: int = 12, model: str = "flow-v1") -> pd.DataFrame:
    """True out-of-sample check of the ranges: at each origin build the ranges from errors known at that time, then see how often the real
    value fell inside. Reported per group. Should be near 80%."""
    rows = []
    for o in pd.DatetimeIndex(origins):
        q = interval_quantiles(errs, o, model)
        now = errs[(errs.model == model) & (errs.origin == o)]
        for r in now.itertuples():
            key = "headcount_end|dept" if (r.metric == "headcount_end" and r.series != "ALL") else f"{r.metric}|ALL"
            if q[key]["n"][r.h - 1] < min_n or np.isnan(q[key]["lo"][r.h - 1]):
                continue
            lo_, hi_ = apply_interval(r.forecast, r.h, q[key], r.scale)
            rows.append({"group": key, "origin": o, "h": r.h, "covered": float(lo_ <= r.actual <= hi_), "width": hi_ - lo_})
    d = pd.DataFrame(rows)
    return d.groupby("group").agg(coverage=("covered", "mean"), mean_width=("width", "mean"), n=("covered", "size")).reset_index() if len(d) else d


def holdout(hist: pd.DataFrame, events: pd.DataFrame, errs_before: pd.DataFrame, origin=HOLDOUT_ORIGIN) -> pd.DataFrame:
    """The required backtest: hide the last 6 known months, forecast them with data up to `origin`, and compare with what happened.
    Ranges use only errors known at the origin. Returns one row per series x month for the model and for the baselines."""
    origin = _month(origin)
    st = fit(hist, events, origin)
    paths = predict_paths(st)
    comp = company_paths(st, paths)
    q = interval_quantiles(errs_before, origin)
    rows = []
    for h, t in enumerate(future_months(origin), start=1):
        for d in ["ALL"] + DEPTS:
            act = float(series_of(hist, d).headcount_end[t])
            y0 = series_of(hist, d, origin).headcount_end.astype(float)
            if d == "ALL":
                f = float(comp.headcount_end[t]); lo_, hi_ = apply_interval(f, h, q["headcount_end|ALL"])
            else:
                f = float(paths[(paths.department_id == d) & (paths.month == t)].headcount_end.iloc[0]); lo_, hi_ = apply_interval(f, h, q["headcount_end|dept"], float(y0.iloc[-1]))
            rows.append({"series": d, "month": t, "h": h, "model": "flow-v1", "forecast": f, "lower_80": lo_, "upper_80": hi_, "actual": act})
            for name, fn in BASELINES.items():
                rows.append({"series": d, "month": t, "h": h, "model": name, "forecast": float(fn(y0, HORIZON)[t]), "lower_80": np.nan, "upper_80": np.nan, "actual": act})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the output file (same columns as sample_forecast)
def forecast_table(state: dict, ranges: dict, sample_order: pd.DataFrame | None = None) -> pd.DataFrame:
    """Official output: headcount_end for ALL and D01..D10, and the monthly attrition rate for ALL, in the columns of sample_forecast.csv."""
    paths = predict_paths(state)
    comp = company_paths(state, paths)
    fm = future_months(state["as_of"])
    rows = []
    desc = "hires minus exits by department (event months left out of the levels), company = sum of departments"
    for d in ["ALL"] + DEPTS:
        for h, t in enumerate(fm, start=1):
            if d == "ALL":
                f = float(comp.headcount_end[t]); lo_, hi_ = apply_interval(f, h, ranges["headcount_end|ALL"])
            else:
                f = float(paths[(paths.department_id == d) & (paths.month == t)].headcount_end.iloc[0])
                lo_, hi_ = apply_interval(f, h, ranges["headcount_end|dept"], state["last_headcount"][d])
            rows.append(("headcount_end", d, t, round(f, 1), round(lo_, 1), round(hi_, 1), desc))
    for h, t in enumerate(fm, start=1):
        f = float(comp.attrition_rate_pct[t]); lo_, hi_ = apply_interval(f, h, ranges["attrition_rate_pct|ALL"])
        rows.append(("attrition_rate_monthly_pct", "ALL", t, round(f, 2), round(max(lo_, 0.0), 2), round(hi_, 2), "flat exit rate (last 36 months, freeze months left out)"))
    out = pd.DataFrame(rows, columns=["metric", "department_id", "forecast_month", "forecast_value", "lower_80", "upper_80", "method"])
    out.insert(0, "forecast_id", [f"FC-{i:04d}" for i in range(1, len(out) + 1)])
    out["trained_through"], out["model_version"] = state["as_of"], MODEL_VERSION
    return out[OUTPUT_COLUMNS]


def exits_table(state: dict, ranges: dict) -> pd.DataFrame:
    """Extra file: expected number of exits per month for the company, with the same kind of range (the task asks for headcount AND exits)."""
    comp = company_paths(state, predict_paths(state))
    rows = []
    for h, t in enumerate(future_months(state["as_of"]), start=1):
        f = float(comp.exits[t]); lo_, hi_ = apply_interval(f, h, ranges["exits|ALL"])
        rows.append((t, round(f, 1), round(max(lo_, 0.0), 1), round(hi_, 1)))
    out = pd.DataFrame(rows, columns=["forecast_month", "forecast_value", "lower_80", "upper_80"])
    out.insert(0, "metric", "exits")
    out.insert(1, "department_id", "ALL")
    out["trained_through"], out["model_version"] = state["as_of"], MODEL_VERSION
    return out


# ------------------------------------------------------------------ artifact for the API (Task 17)
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


ARTIFACT_DIGITS = 10


def _stable(obj, digits: int = ARTIFACT_DIGITS):
    """Round every float in a saved-artifact structure to `digits` significant digits.
    The Poisson fits (statsmodels) and the rolling-error quantiles can differ in the last 1-2 bits between machines (BLAS/LAPACK build, OS),
    so a saved file and a fresh fit would otherwise differ at ~1e-16. Ten digits is far finer than anything the forecast shows (it rounds to 0.1 / 0.01)."""
    if isinstance(obj, dict):
        return {k: _stable(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_stable(v, digits) for v in obj]
    if isinstance(obj, float) and math.isfinite(obj):
        return float(f"{obj:.{digits}g}")
    return obj


def build_artifact(hist: pd.DataFrame, events: pd.DataFrame, errs: pd.DataFrame, as_of=None, folder: Path | str | None = None) -> dict:
    as_of = _month(as_of or hist.month.max())
    st = fit(hist, events, as_of)
    folder = Path(folder or CSV)
    return {"model_version": MODEL_VERSION, "as_of": st["as_of"], "state": _stable(st), "ranges": _stable(interval_quantiles(errs, as_of)),
            "event_effects": _stable(estimate_event_effects(hist, events, as_of).to_dict("records")),
            "data_sha256": {"monthly_headcount_history.csv": _sha(folder / "monthly_headcount_history.csv"), "workforce_events.csv": _sha(folder / "workforce_events.csv")},
            "library_versions": {"pandas": pd.__version__, "numpy": np.__version__, "statsmodels": __import__("statsmodels").__version__}}


def forecast_from_artifact(art: dict) -> pd.DataFrame:
    """Same table as forecast_table, built from the saved artifact only (no history file needed)."""
    return forecast_table(art["state"], art["ranges"])


def scenario_from_artifact(art: dict, scenario: list[dict]) -> pd.DataFrame:
    """What-if view (company headcount and exits only) with the effect sizes saved in the artifact. Not the official forecast:
    the ranges are those of the no-event forecast and say nothing about how sure the event size is."""
    paths = predict_paths(art["state"], scenario, pd.DataFrame(art["event_effects"]))
    return _table_from_paths(art["state"], paths, art["ranges"])


def _table_from_paths(state, paths, ranges):
    """Company and department headcount only (what-if view); ranges are those of the no-event forecast."""
    comp = company_paths(state, paths)
    rows = []
    for h, t in enumerate(future_months(state["as_of"]), start=1):
        f = float(comp.headcount_end[t]); lo_, hi_ = apply_interval(f, h, ranges["headcount_end|ALL"])
        rows.append({"forecast_month": t, "headcount_end": round(f, 1), "lower_80": round(lo_, 1), "upper_80": round(hi_, 1), "exits": round(float(comp.exits[t]), 1)})
    return pd.DataFrame(rows)


def save_artifact(art: dict, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(art, indent=2, default=str), encoding="utf-8")


def load_artifact(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
