"""CortexHR Task 6: unsupervised payroll outlier detector.

Labels are for MEASURING only. Nothing in this file reads, accepts or learns from a label.
    det = PayrollDetector().fit(payroll_rows)        # no labels argument exists
    flags = det.flag(payroll_rows)                   # ranked table of flagged payslips
    catch_rate(flags.payroll_item_id, labels)        # measurement, run AFTER the flags are frozen

Ideas
-----
1. A payslip must obey its own arithmetic (gross = earned fixed pay + overtime + variable,
   total deductions = sum of parts, net = gross - deductions). Rules check this. A finance
   clerk can read every rule.
2. Ratios make odd rows stand out whatever the salary size (gross vs fixed gross, deduction
   ratio, net ratio, overtime rate, tax ratio, pay vs the person's own usual fixed pay).
3. IsolationForest looks at the ratios together and catches odd combinations no rule names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

KEY = "payroll_item_id"
LABEL_COLUMNS = {"anomaly_type", "field_changed", "original_value", "injection_note", "is_anomaly"}

MODEL_FEATURES = [
    "gross_vs_fixed",       # gross pay / full-month fixed gross
    "gross_gap",            # (gross - expected gross) / fixed gross: does gross match its parts?
    "ded_ratio",            # total deductions / gross
    "ded_gap",              # (total deductions - sum of parts) / gross
    "net_ratio",            # net / gross
    "net_gap",              # (net - (gross - deductions)) / gross
    "tds_ratio",            # tax / gross
    "overtime_hours_paid",
    "overtime_rate",        # paid overtime per hour / (2 x normal hourly rate)
    "variable_share",       # variable pay / fixed gross
    "fixed_vs_own_median",  # fixed gross / this person's usual fixed gross
    "payable_share",        # payable days / days in month
]
RULE_NAMES = {
    "R1_duplicate_payment": "same person and month paid more than once (same amounts on a second payslip)",
    "R2_net_pay_not_positive": "take-home pay is zero or negative",
    "R3_gross_does_not_add_up": "gross pay differs from earned fixed pay + overtime + variable pay",
    "R4_deductions_do_not_add_up": "total deductions differ from the sum of PF, ESI, tax, TDS and other deductions",
    "R5_net_does_not_add_up": "net pay differs from gross pay minus total deductions",
    "R6_overtime_breaks_policy": "overtime above the 50-hour cap, or paid to a role that is not overtime eligible",
}


def _days_in_month(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["month"]).dt.days_in_month


def _safe_div(a, b) -> pd.Series:
    return (a / b.where(b.abs() > 1e-9)).astype(float)


def _expected_gross(df: pd.DataFrame) -> pd.Series:
    earned = df["monthly_fixed_gross"] * df["payable_days"] / _days_in_month(df)
    return earned + df["overtime_pay"] + df["variable_pay"]


def build_features(df: pd.DataFrame, own_median_fixed: pd.Series | None = None) -> pd.DataFrame:
    """Ratio features for one payslip per row. Row-wise maths (the person's usual pay is passed in)."""
    bad = LABEL_COLUMNS & set(df.columns)
    if bad:
        raise ValueError(f"label columns must not be passed to the detector: {sorted(bad)}")
    dim = _days_in_month(df)
    fixed, gross = df["monthly_fixed_gross"], df["gross_pay"]
    parts = df["pf_employee"] + df["esi_employee"] + df["professional_tax"] + df["tds"] + df["other_deductions"]
    out = pd.DataFrame(index=df.index)
    out["gross_vs_fixed"] = _safe_div(gross, fixed)
    out["gross_gap"] = _safe_div(gross - _expected_gross(df), fixed)
    out["ded_ratio"] = _safe_div(df["total_deductions"], gross)
    out["ded_gap"] = _safe_div(df["total_deductions"] - parts, gross)
    out["net_ratio"] = _safe_div(df["net_pay"], gross)
    out["net_gap"] = _safe_div(df["net_pay"] - (gross - df["total_deductions"]), gross)
    out["tds_ratio"] = _safe_div(df["tds"], gross)
    out["overtime_hours_paid"] = df["overtime_hours_paid"]
    hourly = fixed / (dim * 8)
    out["overtime_rate"] = _safe_div(df["overtime_pay"], df["overtime_hours_paid"] * hourly).where(df["overtime_hours_paid"] > 0, 0.0)
    out["variable_share"] = _safe_div(df["variable_pay"], fixed)
    med = own_median_fixed if own_median_fixed is not None else fixed
    out["fixed_vs_own_median"] = _safe_div(fixed, med)
    out["payable_share"] = df["payable_days"] / dim
    return out


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Six plain rules a finance clerk can read. True = rule fired."""
    dim = _days_in_month(df)
    parts = df["pf_employee"] + df["esi_employee"] + df["professional_tax"] + df["tds"] + df["other_deductions"]
    cols = [c for c in df.columns if c != KEY]
    # the second and later copies of an identical employee-month payslip are the duplicates
    r1 = df.duplicated(subset=["employee_id", "month"], keep="first")
    r2 = df["net_pay"] <= 0
    r3 = (df["gross_pay"] - _expected_gross(df)).abs() > 1
    r4 = (df["total_deductions"] - parts).abs() > 1
    r5 = (df["net_pay"] - (df["gross_pay"] - df["total_deductions"])).abs() > 1
    r6 = (df["overtime_hours_paid"] > 50) | ((df["overtime_eligible"] == "N") & ((df["overtime_hours_paid"] > 0) | (df["overtime_pay"] > 0)))
    return pd.DataFrame({
        "R1_duplicate_payment": r1, "R2_net_pay_not_positive": r2, "R3_gross_does_not_add_up": r3,
        "R4_deductions_do_not_add_up": r4, "R5_net_does_not_add_up": r5, "R6_overtime_breaks_policy": r6,
    }, index=df.index)


class PayrollDetector:
    """IsolationForest on payroll ratios, plus six rules. Unsupervised: fit() takes no labels."""

    def __init__(self, contamination: float = 0.025, n_estimators: int = 300, random_state: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, df: pd.DataFrame):
        self.own_median_ = df.groupby("employee_id")["monthly_fixed_gross"].median()
        X = self._features(df)
        self.fill_ = X.median()                      # learned from the unlabeled rows only
        self.mad_ = (X - self.fill_).abs().median().replace(0, np.nan)
        self.model_ = IsolationForest(n_estimators=self.n_estimators, contamination=self.contamination,
                                      random_state=self.random_state).fit(self._prep(X))
        return self

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        med = df["employee_id"].map(self.own_median_)
        return build_features(df, own_median_fixed=med)[MODEL_FEATURES]

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.replace([np.inf, -np.inf], np.nan).fillna(self.fill_)

    def _why(self, X: pd.DataFrame, k: int = 2) -> pd.Series:
        z = ((self._prep(X) - self.fill_) / (1.4826 * self.mad_)).abs().fillna(0)
        return z.apply(lambda r: ", ".join(f"{c} ({X.at[r.name, c]:.3g})" for c in r.nlargest(k).index), axis=1)

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._features(df)
        P = self._prep(X)
        odd = -self.model_.decision_function(P)        # higher = odder
        res = pd.DataFrame({KEY: df[KEY].values, "employee_id": df["employee_id"].values,
                            "month": df["month"].values, "model_score": odd,
                            "model_flag": self.model_.predict(P) == -1}, index=df.index)
        rules = apply_rules(df)
        res = pd.concat([res, rules], axis=1)
        res["rules_fired"] = rules.apply(lambda r: ", ".join(c for c in rules.columns if r[c]), axis=1)
        res["rule_flag"] = rules.any(axis=1)
        res["flagged"] = res["model_flag"] | res["rule_flag"]
        res["why_odd"] = self._why(X)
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
    """Measure only. precision = flagged rows that are real injected errors, recall = injected errors found."""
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


def precision_by_type(flags: pd.DataFrame, labels: pd.DataFrame, key: str = KEY, type_col: str = "anomaly_type") -> pd.DataFrame:
    """Of all flagged rows, how many are real, and of which error type? Unmatched flags = false alarms."""
    t = flags[[key]].merge(labels[[key, type_col]], on=key, how="left")
    t[type_col] = t[type_col].fillna("FALSE_ALARM")
    return t.groupby(type_col).size().rename("flagged_rows").sort_values(ascending=False).to_frame()


def precision_at_k(ranked_keys, labels: pd.DataFrame, ks=(25, 50, 100, 150, 230), key: str = KEY) -> pd.DataFrame:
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
    """POST-HOC rules (added only after the first measurement, see the notebook). Not part of the frozen v1 result.

    R7: overtime pay must be 2 x hourly rate x hours, hourly rate = monthly fixed gross / (26 days x 8 hours).
    R8: provident fund missing this month although the same person is normally charged PF.
    """
    hrs = df["overtime_hours_paid"]
    rate = df["overtime_pay"] / (hrs * df["monthly_fixed_gross"] / (26 * 8)).where(hrs > 0)
    usual_pf = df.groupby("employee_id")["pf_employee"].transform("median")
    return pd.DataFrame({
        "R7_overtime_rate_not_2x": (hrs > 0) & ((rate - 2).abs() > 0.05),
        "R8_pf_missing_vs_own_history": (df["pf_employee"] == 0) & (df["gross_pay"] > 0) & (usual_pf > 0),
    }, index=df.index)


expected_gross = _expected_gross   # public name: what gross pay should be from days, overtime and bonus


def _top_signal(det, X: pd.DataFrame) -> pd.DataFrame:
    z = ((det._prep(X) - det.fill_) / (1.4826 * det.mad_)).abs().fillna(0)
    top = z.idxmax(axis=1)
    return pd.DataFrame({"top_feature": top,
                         "top_value": [X.at[i, c] for i, c in top.items()],
                         "usual_value": [det.fill_[c] for c in top]}, index=X.index)


def _payroll_signals(self, df: pd.DataFrame) -> pd.DataFrame:
    """The one ratio that makes each payslip look most odd: name, its value, and the usual (median) value."""
    return _top_signal(self, self._features(df))


PayrollDetector.signals = _payroll_signals
