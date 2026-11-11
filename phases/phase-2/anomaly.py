"""CortexHR Task 5: unsupervised attendance anomaly detector.

Labels are for MEASURING only. Nothing in this file reads, accepts or learns from a label.
    det = AttendanceDetector().fit(monthly_rows)     # no labels argument exists
    flags = det.flag(monthly_rows)                   # ranked table of flagged employee-months
    catch_rate(flags, labels)                        # measurement, run AFTER the flags are frozen
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

KEY = "attendance_feature_id"
LABEL_COLUMNS = {"anomaly_type", "injection_note", "is_anomaly"}

# Ratio features: they stay comparable for a part-month (a new joiner with 3 scheduled days).
MODEL_FEATURES = [
    "attendance_rate", "present_share", "unpaid_share", "paid_leave_share", "half_days_unpaid",
    "longest_unpaid_streak_days", "late_rate", "avg_hours_worked", "overtime_hours",
    "wfh_share", "accounting_gap",
]
RULE_NAMES = {
    "R1_zero_attendance_month": "no day at work in a scheduled month and approved paid leave does not explain it",
    "R2_impossible_record": "days do not add up: more WFH days than days present, or 1 or more scheduled days unaccounted for",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model features from one month of attendance per employee. Pure row-wise maths."""
    bad = LABEL_COLUMNS & set(df.columns)
    if bad:
        raise ValueError(f"label columns must not be passed to the detector: {sorted(bad)}")
    s = df["scheduled_days"].replace(0, np.nan)
    p = df["present_days"]
    out = pd.DataFrame(index=df.index)
    out["attendance_rate"] = df["attendance_rate"].clip(0, 1)
    out["present_share"] = p / s
    out["unpaid_share"] = df["unpaid_absence_days"] / s
    out["paid_leave_share"] = df["paid_leave_days"] / s
    out["half_days_unpaid"] = df["half_days_unpaid"]
    out["longest_unpaid_streak_days"] = df["longest_unpaid_streak_days"]
    out["late_rate"] = df["late_arrivals"] / p.replace(0, np.nan)
    out["avg_hours_worked"] = df["avg_hours_worked"]
    out["overtime_hours"] = df["overtime_hours"]
    out["wfh_share"] = df["wfh_days"] / p.replace(0, np.nan)
    accounted = p + df["paid_leave_days"] + df["unpaid_absence_days"] + 0.5 * df["half_days_unpaid"]
    out["accounting_gap"] = df["scheduled_days"] - accounted
    return out


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Two plain rules an HR officer can read. True = rule fired."""
    p, s = df["present_days"], df["scheduled_days"]
    r1 = (p == 0) & (s >= 15) & (df["paid_leave_days"] < 0.8 * s)
    gap = s - (p + df["paid_leave_days"] + df["unpaid_absence_days"] + 0.5 * df["half_days_unpaid"])
    r2 = (df["wfh_days"] > p) | (gap.abs() >= 1)
    return pd.DataFrame({"R1_zero_attendance_month": r1, "R2_impossible_record": r2}, index=df.index)


class AttendanceDetector:
    """IsolationForest on ratio features, plus two rules. Unsupervised: fit() takes no labels."""

    def __init__(self, contamination: float = 0.03, n_estimators: int = 300, random_state: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, df: pd.DataFrame):
        X = build_features(df)
        self.fill_ = X.median()                      # learned from the unlabeled rows only
        self.mad_ = (X - self.fill_).abs().median().replace(0, np.nan)
        self.model_ = IsolationForest(n_estimators=self.n_estimators, contamination=self.contamination,
                                      random_state=self.random_state).fit(X.fillna(self.fill_))
        return self

    def _reasons(self, X: pd.DataFrame, k: int = 2) -> pd.Series:
        z = ((X.fillna(self.fill_) - self.fill_) / (1.4826 * self.mad_)).abs().fillna(0)
        top = z.apply(lambda r: ", ".join(f"{c} ({X.at[r.name, c]:.2g})" for c in r.nlargest(k).index), axis=1)
        return top

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        X = build_features(df)
        odd = -self.model_.decision_function(X.fillna(self.fill_))     # higher = odder
        res = pd.DataFrame({KEY: df[KEY].values, "employee_id": df["employee_id"].values,
                            "month": df["month"].values, "model_score": odd,
                            "model_flag": self.model_.predict(X.fillna(self.fill_)) == -1}, index=df.index)
        rules = apply_rules(df)
        res = pd.concat([res, rules], axis=1)
        res["rule_flag"] = rules.any(axis=1)
        res["flagged"] = res["model_flag"] | res["rule_flag"]
        res["why_odd"] = self._reasons(X)
        return res

    def flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flagged rows only, ranked: rule hits first, then by how odd the model finds them."""
        r = self.score(df)
        r = r[r["flagged"]].copy()
        r["rank_key"] = r["rule_flag"].astype(int) * 1000 + r["model_score"]
        r = r.sort_values("rank_key", ascending=False).drop(columns="rank_key")
        r.insert(0, "priority", np.arange(1, len(r) + 1))
        return r


def catch_rate(flagged_keys, labels: pd.DataFrame, key: str = KEY) -> dict:
    """Measure only. precision = flagged rows that are real injected anomalies, recall = injected anomalies found."""
    flagged = set(flagged_keys)
    truth = set(labels[key])
    hit = flagged & truth
    return {"flagged": len(flagged), "injected": len(truth), "caught": len(hit),
            "precision": round(len(hit) / len(flagged), 3) if flagged else 0.0,
            "recall": round(len(hit) / len(truth), 3) if truth else 0.0}


def recall_by_type(flagged_keys, labels: pd.DataFrame, key: str = KEY, type_col: str = "anomaly_type") -> pd.DataFrame:
    flagged = set(flagged_keys)
    t = labels.assign(caught=labels[key].isin(flagged))
    g = t.groupby(type_col)["caught"].agg(injected="size", caught="sum")
    g["recall"] = (g["caught"] / g["injected"]).round(3)
    return g.sort_values("recall")


def precision_at_k(ranked_keys, labels: pd.DataFrame, ks=(25, 50, 100, 200), key: str = KEY) -> pd.DataFrame:
    truth = set(labels[key])
    keys = list(ranked_keys)
    rows = []
    for k in ks:
        top = keys[:k]
        hit = sum(x in truth for x in top)
        rows.append({"review_top_k": k, "caught": hit, "precision": round(hit / len(top), 3),
                     "share_of_all_injected": round(hit / len(truth), 3)})
    return pd.DataFrame(rows)


def apply_extra_rules(df: pd.DataFrame) -> pd.DataFrame:
    """POST-HOC rules (added only after the first measurement, see the notebook). Not part of the frozen v1 result."""
    return pd.DataFrame({
        "R3_long_days_all_month": df["avg_hours_worked"] > 12,
        "R4_many_late_arrivals": df["late_arrivals"] >= 8,
    }, index=df.index)


def _attendance_signals(self, df: pd.DataFrame) -> pd.DataFrame:
    """The one ratio that makes each month look most odd: name, its value, and the usual (median) value."""
    X = build_features(df)
    z = ((X.fillna(self.fill_) - self.fill_) / (1.4826 * self.mad_)).abs().fillna(0)
    top = z.idxmax(axis=1)
    return pd.DataFrame({"top_feature": top, "top_value": [X.at[i, c] for i, c in top.items()],
                         "usual_value": [self.fill_[c] for c in top]}, index=X.index)


AttendanceDetector.signals = _attendance_signals
