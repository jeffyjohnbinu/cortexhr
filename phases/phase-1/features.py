"""CortexHR Task 2: reusable feature pipeline for the attrition model.

Usage
-----
    from features import load_attrition, load_monthly, build_pipeline
    X, y, groups = load_attrition()
    att, pay = load_monthly()
    pipe = build_pipeline(att, pay)
    pipe.fit(X.iloc[train_idx])                  # target is never passed in
    Z = pipe.transform(X.iloc[test_idx])         # model-ready numbers

Rules this file enforces
------------------------
1. Leakage columns (known only after the person leaves) are dropped.  See LEAKAGE_COLUMNS.
2. The target never enters X or the pipeline output.
3. Monthly attendance / payroll rows are used ONLY if the month is on or before the observation
   month.  The monthly sheets run to Sep 2026, a year past the observation date of the real
   snapshot, so using "the last 3 rows" would quietly read the future (see the notebook).
4. Everything that learns a number from data (median, mean, scale, one-hot categories) lives
   inside the sklearn Pipeline and is fitted on training rows only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "03_Data" / "csv"

TARGET = "left_within_12m"

# Known only AFTER the outcome. Each one alone predicts the target with ROC-AUC 0.96 to 1.00.
LEAKAGE_COLUMNS = [
    "exit_date",
    "resignation_date",
    "exit_reason",
    "exit_interview_done",
    "fnf_settlement_amount",
    "voluntary_left_within_12m",  # a second label: same outcome split by type
]
# Never model inputs: row id, person id, text id with 48 values, dataset-origin label.
DROPPED_OTHER = ["row_id", "employee_id", "observation_date", "role_id", "source"]

LOCATION_MAP = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "chennai": "Chennai", "madras": "Chennai",
    "delhi ncr": "Delhi NCR", "delhi-ncr": "Delhi NCR",
}

BASE_NUMERIC = [
    "job_level", "tenure_months", "total_experience_years", "previous_employers_count",
    "commute_distance_km", "annual_fixed_pay", "comp_ratio", "raises_received", "last_raise_pct",
    "months_since_last_raise", "promotions_received", "months_since_last_promotion",
    "internal_transfers", "last_performance_rating", "last_engagement_score",
    "manager_changes_12m", "training_hours_12m", "attendance_rate_3m", "late_arrivals_3m",
    "avg_overtime_hours_per_month_3m", "avg_hours_worked_3m", "wfh_share_3m",
    "unpaid_leave_days_6m", "paid_leave_days_6m", "dept_attrition_rate_prior_12m",
]
# Blank means something here, so the blank itself becomes a 0/1 column.
FLAG_COLUMNS = ["no_raise_yet", "never_promoted", "not_appraised", "no_survey_response"]
# New feature an HR manager would find sensible: how long has this person waited for a raise
# compared with how long they have been here?
NEW_COLUMNS = ["raise_drought_ratio"]
MONTHLY_COLUMNS = [
    "m_attendance_rate_mean", "m_attendance_rate_min", "m_attendance_trend",
    "m_late_arrivals_sum", "m_unpaid_absence_days_sum", "m_longest_unpaid_streak_max",
    "m_overtime_hours_mean", "m_avg_hours_mean",
    "m_lop_days_sum", "m_variable_pay_share", "m_net_to_gross", "m_overtime_pay_mean",
]
NUMERIC_COLUMNS = BASE_NUMERIC + FLAG_COLUMNS + NEW_COLUMNS + MONTHLY_COLUMNS
CATEGORICAL_COLUMNS = ["department_id", "work_location", "work_mode", "employment_type", "education_level"]


# ----------------------------------------------------------------------------- loading
def load_attrition(path: str | Path | None = None):
    """Read the attrition table and apply dataset-level cleaning that uses NO target information.

    Returns X (raw feature rows, leakage columns still present on purpose so build_pipeline can
    prove it drops them), y (target) and groups (employee_id, for group-aware splits).
    """
    path = Path(path) if path else DATA_DIR / "attrition_dataset.csv"
    df = pd.read_csv(path, parse_dates=["observation_date", "exit_date", "resignation_date"])
    # 1) exact duplicate snapshots (ignoring row_id)
    df = df.loc[~df.drop(columns="row_id").duplicated(keep="first")].copy()
    # 2) pay typed 10x too high: implied role mid-point (pay / comp_ratio) far from the role median
    mid = df["annual_fixed_pay"] / df["comp_ratio"]
    ratio = mid / mid.groupby(df["role_id"]).transform("median")
    df.loc[ratio > 2, "annual_fixed_pay"] = np.nan
    df = df.reset_index(drop=True)
    y = df[TARGET].copy()
    groups = df["employee_id"].copy()
    X = df.drop(columns=[TARGET])
    return X, y, groups


def load_monthly(att_path: str | Path | None = None, pay_path: str | Path | None = None):
    """Read the two monthly tables (one row per employee and month)."""
    att = pd.read_csv(att_path or DATA_DIR / "attendance_monthly_features.csv", parse_dates=["month"])
    pay = pd.read_csv(pay_path or DATA_DIR / "payroll_monthly_features.csv", parse_dates=["month"])
    return att, pay


# ----------------------------------------------------------------------------- helpers
def _month_index(s: pd.Series) -> pd.Series:
    return s.dt.year * 12 + s.dt.month


def _education_level(s: pd.Series) -> pd.Series:
    def level(v):
        if pd.isna(v):
            return np.nan
        v = str(v)
        if v in {"CA", "CMA", "CS"}:
            return "Professional"
        if v.startswith("Diploma"):
            return "Diploma"
        if v.startswith(("M.", "MBA", "MCA", "LLM")):
            return "Master"
        return "Bachelor"
    return s.map(level).astype(object)


# ----------------------------------------------------------------------------- transformer
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw attrition rows in, tidy feature table out.

    Row-wise cleaning, structural-missing flags, the new feature and the monthly window join.
    It learns nothing from the rows it sees, so it cannot leak between train and test.
    """

    def __init__(self, attendance=None, payroll=None, window_months: int = 3):
        self.attendance = attendance
        self.payroll = payroll
        self.window_months = window_months

    # -- monthly tables -> one tidy table, built once at fit time (lookup table, no target)
    def _prepare_monthly(self) -> pd.DataFrame | None:
        if self.attendance is None and self.payroll is None:
            return None
        frames = []
        if self.attendance is not None:
            a = self.attendance.copy()
            a["attendance_rate"] = a["attendance_rate"].clip(0, 1)
            a = a.drop_duplicates(["employee_id", "month"])
            frames.append(a[["employee_id", "month", "attendance_rate", "late_arrivals", "unpaid_absence_days",
                             "longest_unpaid_streak_days", "overtime_hours", "avg_hours_worked"]])
        if self.payroll is not None:
            p = self.payroll.copy()
            keep = [c for c in p.columns if c != "payroll_item_id"]
            p = p.drop_duplicates(subset=keep)                      # exact duplicate payroll lines
            p = p.groupby(["employee_id", "month"], as_index=False).first()
            p["net_pay"] = p["net_pay"].clip(lower=0)               # negative net pay is a data fault
            frames.append(p[["employee_id", "month", "lop_days", "variable_pay", "gross_pay", "net_pay", "overtime_pay"]])
        out = frames[0]
        for f in frames[1:]:
            out = out.merge(f, on=["employee_id", "month"], how="outer")
        out["_mi"] = _month_index(out["month"])
        return out

    def fit(self, X, y=None):
        self.monthly_ = self._prepare_monthly()
        return self

    def _monthly_features(self, X: pd.DataFrame) -> pd.DataFrame:
        n = len(X)
        empty = pd.DataFrame(np.nan, index=range(n), columns=MONTHLY_COLUMNS)
        if self.monthly_ is None:
            return empty
        keys = pd.DataFrame({
            "_rid": np.arange(n),
            "employee_id": X["employee_id"].to_numpy(),
            "_oi": _month_index(pd.to_datetime(X["observation_date"])).to_numpy(),
        })
        m = keys.merge(self.monthly_, on="employee_id", how="inner")
        # THE LEAK GUARD: month on or before the observation month, and inside the window.
        gap = m["_oi"] - m["_mi"]
        m = m.loc[(gap >= 0) & (gap < self.window_months)].sort_values(["_rid", "month"])
        if m.empty:
            return empty
        g = m.groupby("_rid")
        out = pd.DataFrame(index=range(n))
        has = lambda c: c in m.columns
        if has("attendance_rate"):
            out["m_attendance_rate_mean"] = g["attendance_rate"].mean()
            out["m_attendance_rate_min"] = g["attendance_rate"].min()
            out["m_attendance_trend"] = g["attendance_rate"].last() - g["attendance_rate"].first()
            out["m_late_arrivals_sum"] = g["late_arrivals"].sum(min_count=1)
            out["m_unpaid_absence_days_sum"] = g["unpaid_absence_days"].sum(min_count=1)
            out["m_longest_unpaid_streak_max"] = g["longest_unpaid_streak_days"].max()
            out["m_overtime_hours_mean"] = g["overtime_hours"].mean()
            out["m_avg_hours_mean"] = g["avg_hours_worked"].mean()
        if has("gross_pay"):
            gross = g["gross_pay"].sum(min_count=1)
            out["m_lop_days_sum"] = g["lop_days"].sum(min_count=1)
            out["m_variable_pay_share"] = g["variable_pay"].sum(min_count=1) / gross
            out["m_net_to_gross"] = g["net_pay"].sum(min_count=1) / gross
            out["m_overtime_pay_mean"] = g["overtime_pay"].mean()
        return out.reindex(index=range(n), columns=MONTHLY_COLUMNS)

    def transform(self, X):
        if not hasattr(self, "monthly_"):
            raise RuntimeError("FeatureBuilder is not fitted yet. Call fit() first.")
        X = X.reset_index(drop=True).copy()
        # defence in depth: the target and the leakage columns can never get through
        X = X.drop(columns=[c for c in [TARGET, *LEAKAGE_COLUMNS] if c in X.columns])

        # ---- row-wise cleaning from the Task 1 audit (no statistics learned from data)
        if "work_location" in X:
            low = X["work_location"].astype(object).str.strip().str.lower()
            X["work_location"] = low.map(LOCATION_MAP).fillna(X["work_location"].astype(object))
        X["tenure_months"] = X["tenure_months"].where(X["tenure_months"] >= 0)
        exp = X["total_experience_years"].where(X["total_experience_years"] >= 0)
        X["total_experience_years"] = np.maximum(exp, X["tenure_months"] / 12)  # experience cannot be below tenure
        X["attendance_rate_3m"] = X["attendance_rate_3m"].clip(0, 1)
        X["wfh_share_3m"] = X["wfh_share_3m"].clip(0, 1)
        X["education_level"] = _education_level(X["highest_education"])

        # ---- flags: a blank here means something (see Task 1 audit)
        X["no_raise_yet"] = (X["raises_received"] == 0).astype(int)
        X["never_promoted"] = (X["promotions_received"] == 0).astype(int)
        X["not_appraised"] = X["last_performance_rating"].isna().astype(int)
        X["no_survey_response"] = X["last_engagement_score"].isna().astype(int)

        # ---- the new feature: raise wait compared with time at the company
        X["raise_drought_ratio"] = X["months_since_last_raise"] / X["tenure_months"].clip(lower=1)

        # ---- monthly attendance + payroll, strictly on or before the observation month
        monthly = self._monthly_features(X)
        for c in MONTHLY_COLUMNS:
            X[c] = monthly[c].to_numpy()

        out = X[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
        out["annual_fixed_pay"] = np.log1p(out["annual_fixed_pay"])           # pay is very right-skewed
        for c in CATEGORICAL_COLUMNS:
            out[c] = out[c].astype(object)
        out[CATEGORICAL_COLUMNS] = out[CATEGORICAL_COLUMNS].where(out[CATEGORICAL_COLUMNS].notna(), np.nan)
        return out


# ----------------------------------------------------------------------------- the pipeline
def build_pipeline(attendance=None, payroll=None, window_months: int = 3) -> Pipeline:
    """Raw attrition rows -> model-ready numbers. Fit on training rows only."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    encode = ColumnTransformer(
        [("num", numeric, NUMERIC_COLUMNS), ("cat", categorical, CATEGORICAL_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FeatureBuilder(attendance=attendance, payroll=payroll, window_months=window_months)),
        ("encode", encode),
    ])


def feature_names(pipe: Pipeline) -> list[str]:
    """Names of the columns build_pipeline() produces, in order."""
    return list(pipe.named_steps["encode"].get_feature_names_out())


if __name__ == "__main__":
    X, y, groups = load_attrition()
    att, pay = load_monthly()
    pipe = build_pipeline(att, pay).fit(X)
    Z = pipe.transform(X)
    print("rows in:", len(X), "| model-ready shape:", Z.shape, "| any NaN:", bool(np.isnan(Z).any()))
