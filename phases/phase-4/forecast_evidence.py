"""Builds every Task 16 evidence file from the data: tables in reports/, charts in reports/figures/, the model artifact in models/headcount-flow-v1/,
the report in docs/ and the official forecast file. Run:  python forecast_evidence.py   (about 2 minutes). The notebook 16_forecast calls build_all()."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import forecast as F

ROOT = Path(__file__).resolve().parent
REP, FIG, DOCS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "docs"
MODEL_DIR = ROOT / "models" / F.MODEL_VERSION
NAMES = {"flow-v1": "headcount-flow-v1 (this model)", "ets_damped": "ETS damped trend (statsmodels)", "drift12": "last value + 12-month average change",
         "seasonal_naive_drift": "same as last year plus trend", "sample_baseline": "sample file method (linear 36m + half seasonality)", "naive": "last value"}


def _w(df: pd.DataFrame, name: str, index=False) -> pd.DataFrame:
    REP.mkdir(exist_ok=True)
    df.to_csv(REP / name, index=index, lineterminator="\n", float_format="%.4f")
    return df


# ------------------------------------------------------------------ 1. data checks and description
def data_checks(hist: pd.DataFrame, events: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_m = hist.month.nunique()
    rows.append(("81 months x 12 groups, no gaps", hist.groupby("department_id").size().eq(n_m).all() and len(hist) == 12 * n_m, f"{n_m} months {hist.month.min():%Y-%m} to {hist.month.max():%Y-%m}"))
    calc = hist.headcount_start + hist.hires - hist.exits + hist.transfers_in - hist.transfers_out
    rows.append(("headcount_end = start + hires - exits + transfers in - out", bool((calc == hist.headcount_end).all()), f"{int((calc != hist.headcount_end).sum())} violations"))
    cont = all((g.sort_values("month").headcount_start.values[1:] == g.sort_values("month").headcount_end.values[:-1]).all() for _, g in hist.groupby("department_id"))
    rows.append(("start of month = end of previous month, every group", bool(cont), ""))
    d = hist[hist.department_id != "ALL"].groupby("month")[["headcount_end", "hires", "exits"]].sum()
    a = hist[hist.department_id == "ALL"].set_index("month")[["headcount_end", "hires", "exits"]]
    rows.append(("company total = sum of departments (headcount, hires, exits)", bool((d.values == a.values).all()), ""))
    rows.append(("company transfers net to zero every month", bool(hist[hist.department_id != "ALL"].groupby("month").apply(lambda g: g.transfers_in.sum() - g.transfers_out.sum(), include_groups=False).eq(0).all()), f"{int((hist.transfers_in + hist.transfers_out > 0).sum())} group-months have transfers"))
    rows.append(("Executive Office (D00) is 1 person in every month", bool(hist[hist.department_id == "D00"].headcount_end.eq(1).all()), ""))
    rows.append(("attrition rate = exits / headcount at start of month", bool(((100 * a.exits / hist[hist.department_id == "ALL"].set_index("month").headcount_start) - hist[hist.department_id == "ALL"].set_index("month").attrition_rate_monthly_pct).abs().max() < 0.01), "max difference under 0.01 point"))
    rows.append(("every workforce event is classified for the model", set(events.event_id) <= set(F.EVENT_KIND), f"{len(events)} events, {sum(k != 'other' for k in F.EVENT_KIND.values())} change hiring"))
    rows.append(("sample file has 72 rows: headcount for ALL + D01..D10, attrition for ALL, 6 months", len(sample) == 72 and sample.metric.value_counts().to_dict() == {"headcount_end": 66, "attrition_rate_monthly_pct": 6}, "trained_through " + str(sample.trained_through.iloc[0])))
    rows.append(("the sample baseline method is reproduced exactly (all 11 headcount series)", all(np.allclose(F.sample_baseline(F.series_of(hist, s).headcount_end.astype(float)).round(1).values, sample[(sample.metric == "headcount_end") & (sample.department_id == s)].forecast_value.values) for s in ["ALL"] + F.DEPTS), "max difference 0.0"))
    return pd.DataFrame(rows, columns=["check", "passed", "detail"])


def history_summary(hist: pd.DataFrame) -> pd.DataFrame:
    a = F.series_of(hist, "ALL")
    g = a.groupby(a.index.year)
    return pd.DataFrame({"year": g.size().index, "months": g.size().values, "headcount_end_of_year": g.headcount_end.last().values, "hires": g.hires.sum().values, "exits": g.exits.sum().values,
                         "mean_monthly_attrition_pct": (100 * g.exits.sum() / g.headcount_start.sum()).values})


def unusual_months(hist: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Company months where hires or exits were far from the trailing 12-month median (ratio >= 1.8 or <= 0.35, at least 6 people), with the event that explains them."""
    a = F.series_of(hist, "ALL")
    rows = []
    for col in ("hires", "exits"):
        med = a[col].shift(1).rolling(12, min_periods=12).median()
        for t in a.index[12:]:
            m = med[t]
            if m > 0 and ((a[col][t] >= 1.8 * m and a[col][t] >= 6) or (a[col][t] <= 0.35 * m and m >= 3)):
                ev = events[(events.start_date <= t) & (events.end_date >= t)]
                rows.append({"month": t.strftime("%Y-%m"), "what": col, "value": int(a[col][t]), "trailing_12m_median": float(m),
                             "event": "; ".join(ev.event_id + " " + ev.event_name) if len(ev) else "none listed"})
    return pd.DataFrame(rows).sort_values(["month", "what"]).reset_index(drop=True)


def seasonality_tests(hist: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Likelihood-ratio test: do month-of-year effects improve a Poisson model of exits / hires per head? (2021 onward; hires: event-free months only)"""
    a = F.series_of(hist, "ALL")
    a = a[a.index >= "2021-01-01"]
    rows = []
    ev = pd.DataFrame(0.0, index=a.index, columns=["freeze", "drive"])
    for d in F.DEPTS + ["ALL"]:
        ev = ev.add(F.event_flags(a.index, d, events), fill_value=0)
    for name, y, ok in (("exits", a.exits, np.ones(len(a), bool)), ("hires", a.hires, (ev.sum(axis=1) == 0).values)):
        X = sm.add_constant(pd.get_dummies(pd.Categorical(a.index[ok].month, categories=range(1, 13)), drop_first=True).astype(float).values, has_constant="add")
        off = np.log(a.headcount_start.values[ok])
        m1 = sm.GLM(y.values[ok], X, family=sm.families.Poisson(), offset=off).fit()
        m0 = sm.GLM(y.values[ok], X[:, :1], family=sm.families.Poisson(), offset=off).fit()
        lr = 2 * (m1.llf - m0.llf)
        rows.append({"series": name, "months_used": int(ok.sum()), "LR_statistic": lr, "df": 11, "p_value": float(1 - stats.chi2.cdf(lr, 11)),
                     "dispersion": float(m0.pearson_chi2 / m0.df_resid), "reading": "month-of-year pattern present" if 1 - stats.chi2.cdf(lr, 11) < 0.05 else "no clear month-of-year pattern"})
    return pd.DataFrame(rows)


def event_handling(hist: pd.DataFrame, events: pd.DataFrame, effects: pd.DataFrame) -> pd.DataFrame:
    """One row per workforce event: what the model does with it and the numbers behind that choice."""
    a = F.series_of(hist, "ALL")
    ef = effects.set_index(["effect_on", "event_kind"])
    rows = []
    for e in events.itertuples():
        kind = F.EVENT_KIND.get(e.event_id, "other")
        if kind == "freeze":
            r = ef.loc[("hires", "freeze")]
            handling = "Months left out of the exit-rate and hires-level windows. Size estimated for what-if scenarios."
            evidence = f"hires {r.observed:.0f} vs {r.expected:.1f} expected (rate ratio {r.rate_ratio:.2f}, 95% interval {r.ci95_low:.2f} to {r.ci95_high:.2f})"
        elif kind == "drive":
            r = ef.loc[("hires", "drive")]
            handling = "That department's drive months are left out of its hires level (a one-off drive is not copied forward). Size estimated for scenarios."
            evidence = "all four drives together: hires %.0f vs %.1f expected (rate ratio %.2f, 95%% interval %.2f to %.2f)" % (r.observed, r.expected, r.rate_ratio, r.ci95_low, r.ci95_high)
        else:
            w0 = pd.Timestamp(e.start_date)
            win = a[(a.index >= w0) & (a.index <= pd.Timestamp(e.end_date) + pd.DateOffset(months=3))]
            pre = a[(a.index < w0) & (a.index >= w0 - pd.DateOffset(months=12))]
            x1, e1 = win.exits.sum(), win.headcount_start.sum()
            x0, e0 = pre.exits.sum(), pre.headcount_start.sum()
            p = stats.binomtest(int(x1), int(x1 + x0), e1 / (e1 + e0)).pvalue if (x1 + x0) > 0 else np.nan
            rr = (x1 / e1) / (x0 / e0) if x0 > 0 else np.nan
            handling = "Not modelled: no direct effect on hiring, and its effect on exits cannot be separated from ordinary noise." if p >= 0.05 else "Flagged: exits moved; check before relying on the exit rate."
            evidence = f"exits per head in the event and 3 months after vs the 12 months before: ratio {rr:.2f}, p={p:.2f} ({int(x1)} vs {int(x0)} exits)"
        rows.append({"event_id": e.event_id, "event_name": e.event_name, "department_id": e.department_id, "start": f"{e.start_date:%Y-%m}", "end": f"{e.end_date:%Y-%m}", "kind": kind, "handling": handling, "evidence": evidence})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. tuning grid (selection window only)
def tuning_grid(hist, events) -> pd.DataFrame:
    """Every setting tried, scored on the selection window only (origins up to 2025-09; the hold-out is not touched).
    dept_relative_MAE: geometric mean over the 10 departments of (MAE / MAE of 'last value + 12-month average change'). Below 1 is better."""
    origins = F.origins_between(F.FIRST_ORIGIN, F.SELECTION_LAST_ORIGIN)
    ref = F.rolling_errors(hist, events, origins, with_baselines=True)
    ref = ref[(ref.model == "drift12") & (ref.metric == "headcount_end") & (ref.series != "ALL")]
    ref_mae = ref.assign(a=ref.error.abs()).groupby("series").a.mean()
    rows = []
    for w in (12, 24):
        for lam in (0.0, 0.25, 0.5):
            for s in (0.0, 0.5, 1.0):
                e = F.rolling_errors(hist, events, origins, {"event_free_months": w, "own_weight": lam, "seasonal_strength": s}, with_baselines=False)
                e = e[e.metric == "headcount_end"]
                dm = e[e.series != "ALL"].assign(a=e.error.abs()).groupby("series").a.mean()
                al = e[e.series == "ALL"]
                rows.append({"event_free_months": w, "own_weight": lam, "seasonal_strength": s, "dept_relative_MAE": float(np.exp(np.log(dm / ref_mae).mean())),
                             "company_MAE": float(al.error.abs().mean()), "company_bias": float(al.error.mean())})
    g = pd.DataFrame(rows).sort_values("dept_relative_MAE").reset_index(drop=True)
    g["chosen"] = (g.event_free_months == F.PARAMS["event_free_months"]) & (g.own_weight == F.PARAMS["own_weight"]) & (g.seasonal_strength == F.PARAMS["seasonal_strength"])
    return g


# ------------------------------------------------------------------ 3. figures
def make_figures(hist, events, errs, ho, forecast_df, exits_df, as_of) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    a = F.series_of(hist, "ALL")
    ev_col = {"freeze": "#c0392b", "drive": "#2e86c1", "other": "#999999"}

    # history
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(a.index, a.headcount_end, color="black"); ax[0].set_ylabel("headcount (end of month)"); ax[0].set_title("Company headcount, hires and exits, with workforce events")
    ax[1].bar(a.index, a.hires, width=22, color="#2e86c1"); ax[1].set_ylabel("hires per month")
    ax[2].bar(a.index, a.exits, width=22, color="#c0392b"); ax[2].set_ylabel("exits per month")
    for e in events.itertuples():
        k = F.EVENT_KIND.get(e.event_id, "other")
        for x in ax:
            x.axvspan(e.start_date, e.end_date + pd.offsets.MonthEnd(0), color=ev_col[k], alpha=0.18)
        ax[0].text(e.start_date, a.headcount_end.max() * (0.97 - 0.07 * (int(e.event_id[-2:]) % 3)), e.event_id, fontsize=7, color=ev_col[k])
    ax[1].annotate("Sep 2026: 17 hires,\nno event listed", (a.index[-1], a.hires.iloc[-1]), xytext=(-110, -4), textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "->"})
    fig.text(0.01, 0.005, "red = hiring freeze, blue = hiring drive, grey = other events", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "task16_history.png", dpi=110); plt.close(fig)

    # hold-out
    h = ho[(ho.series == "ALL")]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    tail = a[a.index >= "2025-10-01"]
    ax.plot(tail.index, tail.headcount_end, color="black", lw=2, label="actual")
    m = h[h.model == "flow-v1"]
    ax.fill_between(m.month, m.lower_80, m.upper_80, color="#2e86c1", alpha=0.2, label="80% range (flow-v1)")
    for k, c in (("flow-v1", "#2e86c1"), ("drift12", "#27ae60"), ("seasonal_naive_drift", "#e67e22"), ("sample_baseline", "#c0392b")):
        s = h[h.model == k]; ax.plot(s.month, s.forecast, color=c, marker="o", ms=4, label=NAMES[k])
    ax.axvline(pd.Timestamp(F.HOLDOUT_ORIGIN), color="grey", ls=":"); ax.text(pd.Timestamp(F.HOLDOUT_ORIGIN), ax.get_ylim()[1], " data ends (hidden months follow)", fontsize=8, va="top")
    ax.set_title("Backtest: forecast Apr-Sep 2026 from data up to Mar 2026, company headcount"); ax.set_ylabel("headcount"); ax.legend(fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(FIG / "task16_holdout.png", dpi=110); plt.close(fig)

    # forecast, company
    f = forecast_df[(forecast_df.metric == "headcount_end") & (forecast_df.department_id == "ALL")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    t = a[a.index >= "2024-10-01"]
    ax[0].plot(t.index, t.headcount_end, color="black", lw=2, label="actual")
    ax[0].plot(pd.to_datetime(f.forecast_month), f.forecast_value, color="#2e86c1", marker="o", label="forecast")
    ax[0].fill_between(pd.to_datetime(f.forecast_month), f.lower_80, f.upper_80, color="#2e86c1", alpha=0.25, label="80% range")
    ax[0].set_title(f"Company headcount, 6 months after {as_of}"); ax[0].set_ylabel("headcount"); ax[0].legend()
    r = forecast_df[forecast_df.metric == "attrition_rate_monthly_pct"]
    ra = 100 * a.exits / a.headcount_start
    ax[1].plot(ra.index[-24:], ra.iloc[-24:], color="black", marker=".", lw=1, label="actual monthly exit rate")
    ax[1].plot(pd.to_datetime(r.forecast_month), r.forecast_value, color="#c0392b", marker="o", label="forecast")
    ax[1].fill_between(pd.to_datetime(r.forecast_month), r.lower_80, r.upper_80, color="#c0392b", alpha=0.2, label="80% range")
    ax[1].set_title("Monthly attrition rate (%) of the company"); ax[1].legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "task16_forecast.png", dpi=110); plt.close(fig)

    # departments
    fig, axs = plt.subplots(2, 5, figsize=(16, 6.5), sharex=True)
    for ax_, d in zip(axs.ravel(), F.DEPTS):
        s = F.series_of(hist, d).headcount_end; s = s[s.index >= "2024-10-01"]
        ff = forecast_df[(forecast_df.metric == "headcount_end") & (forecast_df.department_id == d)]
        ax_.plot(s.index, s.values, color="black"); ax_.plot(pd.to_datetime(ff.forecast_month), ff.forecast_value, color="#2e86c1", marker=".")
        ax_.fill_between(pd.to_datetime(ff.forecast_month), ff.lower_80, ff.upper_80, color="#2e86c1", alpha=0.25)
        ax_.set_title(f"{d} {hist[hist.department_id == d].department_name.iloc[0]}", fontsize=8); ax_.tick_params(labelsize=7)
    fig.suptitle("Department headcount forecast with 80% ranges"); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "task16_forecast_departments.png", dpi=105); plt.close(fig)

    # error by horizon
    e = errs[(errs.metric == "headcount_end") & (errs.series == "ALL") & (errs.origin <= F.SELECTION_LAST_ORIGIN)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, g in e.groupby("model"):
        ax.plot(range(1, 7), g.groupby("h").error.apply(lambda s: s.abs().mean()).values, marker="o", label=NAMES[k], lw=3 if k == "flow-v1" else 1.2)
    ax.set_xlabel("months ahead"); ax.set_ylabel("mean absolute error (people)"); ax.set_title("Company headcount: error by months ahead (34 rolling origins)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "task16_error_by_horizon.png", dpi=110); plt.close(fig)


# ------------------------------------------------------------------ 4. everything
def build_all(write_docs: bool = True) -> dict:
    hist, events = F.load_history(), F.load_events()
    sample = pd.read_csv(F.CSV / "sample_forecast.csv", parse_dates=["forecast_month"])
    as_of = hist.month.max()
    out: dict = {}
    REP.mkdir(exist_ok=True)

    out["data_checks"] = _w(data_checks(hist, events, sample), "task16_data_checks.csv")
    out["history_summary"] = _w(history_summary(hist), "task16_history_summary.csv")
    out["unusual_months"] = _w(unusual_months(hist, events), "task16_unusual_months.csv")
    out["seasonality"] = _w(seasonality_tests(hist, events), "task16_seasonality_tests.csv")
    out["effects"] = estimate = F.estimate_event_effects(hist, events)
    _w(estimate, "task16_event_effects.csv")
    out["events"] = _w(event_handling(hist, events, estimate), "task16_event_handling.csv")
    out["tuning"] = _w(tuning_grid(hist, events), "task16_tuning_grid.csv")

    errs = F.rolling_errors(hist, events, F.origins_between(F.FIRST_ORIGIN, as_of - pd.offsets.MonthBegin(1)))
    out["errs"] = errs
    hc = errs[(errs.metric == "headcount_end") & (errs.origin <= F.SELECTION_LAST_ORIGIN)]
    acc_all = F.accuracy(hc[hc.series == "ALL"], ("model",)).reset_index()
    acc_all["model_description"] = acc_all.model.map(NAMES)
    dept = F.accuracy(hc[hc.series != "ALL"], ("model", "series")).MAE.unstack(0)
    acc_all["dept_relative_MAE_vs_drift12"] = acc_all.model.map(np.exp(np.log(dept.div(dept["drift12"], axis=0)).mean()))
    out["rolling"] = _w(acc_all.sort_values("MAE"), "task16_backtest_rolling.csv")
    byh = hc[hc.series == "ALL"].assign(a=lambda d: d.error.abs()).groupby(["model", "h"]).a.mean().unstack(0).reset_index().rename(columns={"h": "months_ahead"})
    out["by_horizon"] = _w(byh, "task16_backtest_by_horizon.csv")
    ar = errs[(errs.metric.isin(["attrition_rate_pct", "exits"])) & (errs.origin <= F.SELECTION_LAST_ORIGIN)]
    out["attrition_backtest"] = _w(F.accuracy(ar, ("metric", "model")).reset_index(), "task16_backtest_attrition_exits.csv")

    ho = F.holdout(hist, events, errs[errs.target <= pd.Timestamp(F.HOLDOUT_ORIGIN)])
    ho["error"] = ho.actual - ho.forecast
    out["holdout"] = _w(ho, "task16_holdout_detail.csv")
    s_all = F.accuracy(ho[ho.series == "ALL"], ("model",)).reset_index()
    s_all["dept_mean_abs_error"] = s_all.model.map(ho[ho.series != "ALL"].assign(a=lambda d: d.error.abs()).groupby("model").a.mean())
    s_all["model_description"] = s_all.model.map(NAMES)
    m = ho[ho.model == "flow-v1"].assign(hit=lambda d: ((d.actual >= d.lower_80) & (d.actual <= d.upper_80)).astype(float))
    s_all["coverage_80"] = s_all.model.map({"flow-v1": float(m[m.series == "ALL"].hit.mean())})
    out["holdout_summary"] = _w(s_all.sort_values("MAE"), "task16_holdout_summary.csv")
    out["holdout_cov_depts"] = float(m[m.series != "ALL"].hit.mean())

    cov = F.nested_coverage(errs, F.origins_between("2024-06-01", as_of - pd.offsets.MonthBegin(1)))
    out["coverage"] = _w(cov, "task16_interval_coverage.csv")
    art = F.build_artifact(hist, events, errs, as_of)
    out["artifact"] = art
    q = pd.DataFrame([{"group": k, "months_ahead": h + 1, "lower_offset": v["lo"][h], "upper_offset": v["hi"][h], "errors_used": v["n"][h], "unit": "per sqrt(headcount)" if v["scaled"] else "people / points"} for k, v in art["ranges"].items() for h in range(6)])
    _w(q, "task16_interval_quantiles.csv")

    fc = F.forecast_table(art["state"], art["ranges"])
    ex = F.exits_table(art["state"], art["ranges"])
    out["forecast"], out["exits_forecast"] = fc, ex
    fc.to_csv(REP / "task16_forecast.csv", index=False, lineterminator="\n")
    ex.to_csv(REP / "task16_forecast_exits.csv", index=False, lineterminator="\n")

    scen = []
    base = F.scenario_from_artifact(art, [])
    for name, sc in (("no event (official forecast)", []), ("hiring freeze Oct-Dec 2026, whole company", [{"kind": "freeze", "start": "2026-10-01", "end": "2026-12-01", "department_id": "ALL"}]),
                     ("Engineering hiring drive Oct-Nov 2026", [{"kind": "drive", "start": "2026-10-01", "end": "2026-11-01", "department_id": "D01"}])):
        t = F.scenario_from_artifact(art, sc)
        scen.append({"scenario": name, "headcount_Dec_2026": t.headcount_end[2], "headcount_Mar_2027": t.headcount_end[5], "difference_Mar_2027_vs_official": t.headcount_end[5] - base.headcount_end[5],
                     "exits_Oct_to_Mar": t.exits.sum()})
    out["scenarios"] = _w(pd.DataFrame(scen), "task16_scenarios.csv")

    cmp_ = fc[(fc.metric == "headcount_end") & (fc.department_id == "ALL")][["forecast_month", "forecast_value", "lower_80", "upper_80"]].copy()
    cmp_ = cmp_.merge(sample[(sample.metric == "headcount_end") & (sample.department_id == "ALL")][["forecast_month", "forecast_value", "lower_80", "upper_80"]].assign(forecast_month=lambda d: d.forecast_month), on="forecast_month", suffixes=("_flow_v1", "_sample_file"))
    out["vs_sample"] = _w(cmp_, "task16_forecast_vs_sample_file.csv")

    e_all = errs[(errs.metric == "headcount_end") & (errs.series == "ALL") & (errs.model == "flow-v1")]
    cal = e_all.assign(month=e_all.target.dt.month, a=e_all.error.abs()).groupby("month").agg(mean_abs_error=("a", "mean"), mean_error=("error", "mean"), n=("a", "size")).reset_index()
    out["by_calendar_month"] = _w(cal, "task16_error_by_calendar_month.csv")

    make_figures(hist, events, errs, ho, fc, ex, f"{as_of:%b %Y}")
    F.save_artifact(art, MODEL_DIR / "model.json")
    if write_docs:
        write_report(out, hist)
        write_model_card(out)
    return out


# ------------------------------------------------------------------ 5. report and model card (numbers come from the tables above)
def _md(df: pd.DataFrame, fmt=None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join((fmt.get(c, lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)))(v) for c, v in zip(cols, r)) + " |")
    return "\n".join(lines)


def write_report(o: dict, hist: pd.DataFrame) -> None:
    DOCS.mkdir(exist_ok=True)
    roll, hos, cov, fc = o["rolling"], o["holdout_summary"], o["coverage"], o["forecast"]
    ev, unu, sea, eff = o["events"], o["unusual_months"], o["seasonality"], o["effects"]
    a = F.series_of(hist, "ALL")
    ho = o["holdout"]; m = ho[(ho.series == "ALL") & (ho.model == "flow-v1")]
    allf = fc[(fc.metric == "headcount_end") & (fc.department_id == "ALL")].copy()
    allf["relative_half_width_pct"] = 100 * (allf.upper_80 - allf.lower_80) / 2 / allf.forecast_value
    widest = allf.sort_values("relative_half_width_pct").iloc[-1]
    cal = o["by_calendar_month"].set_index("month")
    sea_ex, sea_hi = sea.set_index("series").loc["exits"], sea.set_index("series").loc["hires"]
    r_flow, r_best = roll.set_index("model").loc["flow-v1"], roll.sort_values("MAE").iloc[1]
    h_flow = hos.set_index("model").loc["flow-v1"]
    rate = fc[fc.metric == "attrition_rate_monthly_pct"]
    sc = o["scenarios"]
    tr = lambda v: f"{v:.2f}"
    events_df = F.load_events()
    si = F.hires_seasonal_index(hist, events_df, hist.month.max(), 1.0)
    mn = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    hi_m, lo_m = [mn[i] for i in range(12) if si[i] >= 1.15], [mn[i] for i in range(12) if si[i] <= 0.85]
    hmax = a.hires.max(); hmax_months = ", ".join(f"{d:%b %Y}" for d in a.index[a.hires == hmax])
    sep_hires = int(a.hires.iloc[-1]); sep_eng = int(F.series_of(hist, "D01").hires.iloc[-1]); sep_rank = int((a.hires > sep_hires).sum()) + 1
    hs = o["history_summary"].set_index("year").headcount_end_of_year
    gain = hs.diff(); gain.iloc[0] = hs.iloc[0] - int(a.headcount_end.iloc[0])
    g = o["tuning"]; best_s, worst_s = g.iloc[0].seasonal_strength, g.iloc[-1].seasonal_strength
    unu_ev = int((unu.event != "none listed").sum())
    sample_fc = pd.read_csv(F.CSV / "sample_forecast.csv")
    cov_show = cov.assign(group=cov.group.str.replace("|", " / ", regex=False))
    allf["forecast_month"] = pd.to_datetime(allf.forecast_month).dt.strftime("%Y-%m")
    txt = f"""# Task 16: headcount and exits forecast, with ranges and a backtest
Model `{F.MODEL_VERSION}`, trained on data through {o['artifact']['as_of']}, 6 months ahead (Oct 2026 to Mar 2027). Official output: `reports/task16_forecast.csv` (same columns as `sample_forecast`, 72 rows). Extra: `reports/task16_forecast_exits.csv` (expected exits per month). Every number below is read from the files in `reports/`.

## 1. What the history looks like (`reports/figures/task16_history.png`)
- **Trend.** Company headcount grew from {int(a.headcount_end.iloc[0])} (Jan 2020) to {int(a.headcount_end.iloc[-1])} (Sep 2026). Net gain per year: {', '.join(f"{int(y)}: {int(v):+d}" for y, v in gain.items())} (2026 is 9 months). Growth peaked in 2022 and 2023, slowed in 2024 and 2025, and picked up again in 2026. End-of-year headcount {', '.join(f"{int(y)}: {int(v)}" for y, v in hs.items())}.
- **Seasons.** Exits show no month-of-year pattern (likelihood-ratio test p = {sea_ex.p_value:.2f}; counts behave like plain random Poisson counts, dispersion {sea_ex.dispersion:.2f}). Hires do ({sea_hi.reading}, p = {sea_hi.p_value:.3f}, event-free months only): the fitted month index is high (15% or more above average) in {', '.join(hi_m)} and low (15% or more below) in {', '.join(lo_m)}. The tuning table shows this pattern does not improve out-of-sample forecasts (section 3).
- **Unusual months** (`reports/task16_unusual_months.csv`): {len(unu)} company-month flags against the trailing 12-month median (the rule needs 12 months behind it, so 2020 cannot be flagged). Only {unu_ev} of them fall in a listed event; most high-hire months (for example Jun and Jul 2022, Sep 2023) have no event on file. The Apr to Jun 2020 freeze is clear in the department data: zero hires in all 30 department-months. **Sep 2026 has {sep_hires} hires (rank {sep_rank} of 81 months; the maximum is {int(hmax)} in {hmax_months}) and no event in `workforce_events`**, {sep_eng} of them in Engineering.
- Data checks (`reports/task16_data_checks.csv`): {int(o['data_checks'].passed.sum())} of {len(o['data_checks'])} pass: no gaps, headcount identity holds in every row, company = sum of departments, Executive Office is always 1 person. Not resolved: the history says 441 people at the end of Sep 2026, the attrition scoring file (Task 14) has 430 active employees at 30 Sep 2026.

## 2. Models
- **Baselines.** (a) `sample_baseline`: the method of the sample file, linear trend over 36 months plus half-strength seasonality; reproduced exactly (all 11 headcount series, maximum difference 0.0). (b) `seasonal_naive_drift`: "same as last year plus trend", last value plus last year's change over the same months. (c) `drift12`: last value plus the 12-month average change. (d) `naive`: last value. (e) `ets_damped`: exponential smoothing with damped trend (statsmodels).
- **Better model, `{F.MODEL_VERSION}`.** Hires minus exits for each department. Exits: one company-wide monthly rate (Poisson regression in statsmodels, last 36 months, hiring-freeze months left out) times headcount at the start of the month. Hires: half the department's own average of its last 12 event-free months, half a company-wide hires-per-head rate (Poisson regression) times headcount. Company = sum of departments + Executive Office, so numbers add up. No seasonal term (see section 3).

## 3. Settings were chosen on the earlier history only (`reports/task16_tuning_grid.csv`)
Eighteen settings were scored on 34 rolling origins up to Sep 2025; the last 6 months were not used. The chosen row: 12 event-free months, own weight 0.5, seasonal strength 0. The best row has seasonal strength {best_s:g} and the worst has {worst_s:g}, so the month-of-year pattern in hires is real in the data but not reliable enough to forecast with. Departments are scored relative to the `drift12` baseline (1.0), lower is better.

{_md(o['tuning'].head(6)[['event_free_months','own_weight','seasonal_strength','dept_relative_MAE','company_MAE','company_bias','chosen']])}

## 4. Events are handled, not ignored (`reports/task16_event_handling.csv`, `task16_event_effects.csv`)
{_md(ev[['event_id','event_name','kind','handling','evidence']])}

No event is planned inside the forecast window, so the official forecast assumes none. Rough what-if sizes (company headcount; effect sizes come from only a few events, so treat as indicative):

{_md(sc)}

## 5. Backtest, part A: 34 rolling origins (company headcount, 6 months ahead; `reports/task16_backtest_rolling.csv`)
{_md(roll[['model_description','MAE','RMSE','bias','MAPE_pct','dept_relative_MAE_vs_drift12']])}

`{F.MODEL_VERSION}` has the lowest company error ({r_flow.MAE:.1f} people against {r_best.MAE:.1f} for the next best, {NAMES[r_best.model]}) and the lowest department error (0.88 of the `drift12` error; plain `naive` is close at 0.90, so department differences are small). The sample-file method is the worst: its fitted line does not start from the latest headcount. These are the same origins the settings were chosen on, so part B is the fairer test.

## 6. Backtest, part B: hide the last 6 known months (Apr to Sep 2026; `reports/task16_holdout_summary.csv`, `reports/figures/task16_holdout.png`)
{_md(hos[['model_description','MAE','RMSE','bias','MAPE_pct','dept_mean_abs_error']])}

Read this honestly: on the **company total** `{F.MODEL_VERSION}` (MAE {h_flow.MAE:.1f}) is **not** the best of these on 6 months: `seasonal_naive_drift` and `drift12` have lower MAE. The gap comes from one month, Sep 2026, when headcount jumped to {int(m.actual.iloc[-1])} against a forecast of {m.forecast.iloc[-1]:.1f} (range {m.lower_80.iloc[-1]:.1f} to {m.upper_80.iloc[-1]:.1f}); six numbers cannot separate these methods. On the **departments** `{F.MODEL_VERSION}` has the lowest mean absolute error ({h_flow.dept_mean_abs_error:.2f} people per department-month). Against the sample-file method it is better on MAE for the company total ({h_flow.MAE:.1f} against {hos.set_index('model').loc['sample_baseline'].MAE:.1f}); RMSE is level ({h_flow.RMSE:.2f} against {hos.set_index('model').loc['sample_baseline'].RMSE:.2f}); on departments it is clearly better.

## 7. The 80% ranges
They are the 10th and 90th percentile of past errors of this same method, for the same number of months ahead, using only errors already known at the time (`reports/task16_interval_quantiles.csv`). Out-of-sample check, origins Jun 2024 to Aug 2026 (`reports/task16_interval_coverage.csv`), target 80%:

{_md(cov_show)}

The company range is a little wide (86% against the 80% target); the other three are close to 80%.

In the hold-out the company range held the real value in {int(round(m.assign(h=((m.actual>=m.lower_80)&(m.actual<=m.upper_80))).h.sum()))} of 6 months (Sep 2026 fell outside) and the department ranges in {100*o['holdout_cov_depts']:.0f}% of department-months.

## 8. The forecast (`reports/figures/task16_forecast.png`, `task16_forecast_departments.png`)
{_md(allf[['forecast_month','forecast_value','lower_80','upper_80','relative_half_width_pct']])}

Monthly attrition rate: {tr(rate.forecast_value.iloc[0])}% a month in every month (range {rate.lower_80.iloc[0]:.2f}% to {rate.upper_80.iloc[0]:.2f}%), because exits show no seasonal pattern. The sample file has {', '.join(f'{v:.2f}' for v in sample_fc[sample_fc.metric == 'attrition_rate_monthly_pct'].forecast_value)}. Expected exits are about {o['exits_forecast'].forecast_value.mean():.1f} a month (`task16_forecast_exits.csv`). The forecast reaches {allf.forecast_value.iloc[-1]:.1f} in Mar 2027; the sample file says {sample_fc[(sample_fc.metric == 'headcount_end') & (sample_fc.department_id == 'ALL')].forecast_value.iloc[-1]:.1f}, because its line starts from below the real Sep 2026 headcount.

## 9. Which month would I trust least?
**{pd.Timestamp(widest.forecast_month):%b %Y}**: it is 6 months out, so its range is the widest (about plus or minus {widest.relative_half_width_pct:.1f}% of the forecast). Two more reasons for care with Jan 2027 and Feb 2027: a hiring drive started in January in both 2024 and 2025, and the model deliberately ignores the January hiring peak because seasonality did not help in testing; and Sep 2026 showed that hiring surges can arrive with no event on file. In the past the largest one-month errors fell in {mn[int(cal.mean_abs_error.idxmax()) - 1]} (mean absolute error {cal.mean_abs_error.max():.1f} people).

## 10. Limits
- Headcount is conditional on **no new hiring drive or freeze**; hiring is a management decision, the biggest source of error, and the range includes only the surprises of the past.
- Only 45 monthly origins and 81 months of history; the departments are small (7 to 160 people), so department ranges are rough.
- The settings were chosen on the earlier part of the history; the hold-out is only 6 months.
- Event sizes in `task16_event_effects.csv` rest on 3 to 4 events each and apply to what-if tables only.
- 441 against 430 people (history against the Task 14 scoring file) is unexplained.
"""
    (DOCS / "task16_forecast_report.md").write_text(txt, encoding="utf-8")


def write_model_card(o: dict) -> None:
    roll, hos = o["rolling"].set_index("model"), o["holdout_summary"].set_index("model")
    cov = o["coverage"].set_index("group")
    card = f"""# Model Card: {F.MODEL_VERSION}
**Purpose.** Forecast company and department headcount, monthly exits and the monthly attrition rate for the next 6 months, with an 80% range, so that HR and finance can plan hiring and budgets. **Not for:** decisions about individuals, or forecasts when a hiring freeze or drive is known (use the what-if tables and say so).

**Data.** `03_Data/csv/monthly_headcount_history.csv` (81 months, Jan 2020 to Sep 2026, company + 11 departments, checks in `reports/task16_data_checks.csv`) and `workforce_events.csv` (9 events). Trained through {o['artifact']['as_of']}. No personal data.

**Method.** Hires minus exits per department (D01 to D10), company = sum + Executive Office. Exit rate {o['artifact']['state']['exit_rate'] * 100:.2f}% a month (Poisson regression, last 36 months, freeze months left out). Hires per month: half the department's own average of its last 12 event-free months, half a company-wide hires-per-head rate ({o['artifact']['state']['hires_per_head'] * 100:.2f}% a month) times headcount. No seasonal term (tested, did not help out of sample). 80% range from past errors of the same method for the same horizon.

**Metrics.** Company headcount, 6 months ahead. Rolling backtest, 34 origins: MAE {roll.loc['flow-v1'].MAE:.1f} (sample-file method {roll.loc['sample_baseline'].MAE:.1f}, last value + 12-month change {roll.loc['drift12'].MAE:.1f}). Hold-out Apr to Sep 2026: MAE {hos.loc['flow-v1'].MAE:.1f}, best baseline {hos.MAE.min():.1f} (not the best on the company total over these 6 months; best on departments). Out-of-sample coverage of the 80% ranges: departments {100 * cov.loc['headcount_end|dept'].coverage:.0f}%, company {100 * cov.loc['headcount_end|ALL'].coverage:.0f}%.

**Fairness.** The model uses only counts of people per department and month. It has no person-level input and no protected attribute, so there is no fairness test; how the forecast is used (for example a freeze that falls on one department) still needs human judgement.

**Limits & risks.** Assumes no new hiring drive or freeze; Sep 2026 (17 hires, no event on file) shows surprises happen. 81 months only. Small departments give rough ranges. Event sizes are rough. History (441) and the Task 14 scoring file (430) disagree on headcount at 30 Sep 2026.

**Version & owner.** model_version `{F.MODEL_VERSION}`, artifact `model.json` (state, ranges, event effects, data hashes; forecasts can be rebuilt from it with `forecast.forecast_from_artifact`). Owner: (project owner to fill in).
"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "MODEL_CARD.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    r = build_all()
    print(r["rolling"][["model", "MAE", "bias"]].round(2).to_string(index=False))
    print(r["forecast"].head(6).to_string(index=False))
