"""CortexHR Task 15: recommend a fair pay band (low / mid / high) for a role, and test the recommendation for gaps between groups.

    df      = load_salary()                                    # 2,934 hires, offered pay in INR at hire; no gender or age in this table
    folds   = list(salary_folds(df))                           # KFold(5, shuffle=True, random_state=42): the same folds for every model
    oof     = cv_predict(lambda: PayBandModel(), df, folds)    # out-of-fold low / mid / high for every hire (honest scores)
    model   = PayBandModel().fit(df);  model.recommend(role_rows)

Rules this file keeps
1. The model only sees job-related inputs: the role's pay band (2026), the pay-inflation index at the time of the offer, years of prior experience
   and job level. Gender and age are not in the training table at all; they live only in 04_Validation_Vault and are read by tests and the notebook.
2. `career_gap_months` is NOT an input. The data dictionary says it is linked to a planted pay bias, and a career break says nothing about what a
   role is worth. Leaving it out is measured, not assumed (see `bias_copy_variant`: with it the model copies the penalty).
3. Everything the model learns (coefficients, residual quantiles for the band) is learned on the training rows of a fold only.
4. A recommendation is a RANGE and is advice for a manager. The final offer stays with a manager and HR.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "05_Starter"))
from cortexhr_helpers import group_gap  # noqa: E402  (the kit's helper: mean score per group and the largest gap)

VERSION = "payband-v1"
SEED = 42
N_SPLITS = 5
BAND_QUANTILES = (0.10, 0.90)          # recommended low / high = the 10th and 90th percentile of what past offers did around the mid
OUT_OF_TIME_FROM = 2025                # out-of-time test: train on hires before 2025, test on 2025 to 2026
DATA = ROOT / "03_Data" / "csv" / "salary_training.csv"
VAULT = ROOT / "04_Validation_Vault" / "protected_attributes.csv"
TARGET = "offered_annual_fixed"
FEATURES = ["log_band_mid", "log_market_index", "prior_experience_years", "job_level"]
NOTE = (f"{VERSION}: a recommended range for a manager to read, not an offer. The final decision stays with a manager and HR. "
        "Low and high are the 10th and 90th percentile of past offers around the mid, not company policy.")
# columns of the salary table that are NOT inputs, and why (a test checks that none of them is a feature)
EXCLUDED = {
    "career_gap_months": "linked to a planted pay bias in the data and unrelated to what a role is worth; a strong stand-in for gender (24% of women against 5% of men have a gap)",
    "skills_count": "described in the data dictionary as a noise variable; no effect found (p = 0.21)",
    "work_location": "no effect on pay once the role band is known (joint p = 0.74) and a place can stand in for personal background",
    "department_id": "no effect once the role band is known (joint p = 0.58); the role band already carries it",
    "highest_education": "no clear effect once the role band is known (joint p = 0.10); 27 free-text qualifications, and education can stand in for background",
    "hire_year": "already carried by the pay-inflation index",
    "band_min_2026 / band_max_2026": "always 0.8 and 1.3 times the mid-point; add nothing",
    "role_id": "carried by the role's band mid-point (34 distinct bands for 47 roles)",
    "source / hire_id / hire_date": "bookkeeping, not related to pay",
}


# ----------------------------------------------------------------------------- data
def load_salary(path: Path | str = DATA) -> pd.DataFrame:
    """The salary table plus the model-ready columns. Never contains gender or age."""
    df = pd.read_csv(path)
    df["log_band_mid"] = np.log(df["band_mid_2026"])
    df["log_market_index"] = np.log(df["market_index"])
    df["log_offer"] = np.log(df[TARGET])
    df["pay_ratio"] = df[TARGET] / (df["band_mid_2026"] * df["market_index"])      # offer against the role's mid-point at the time of the offer
    df["career_gap"] = (df["career_gap_months"] > 0).astype(int)
    return df


def load_protected(path: Path | str = VAULT) -> pd.DataFrame:
    """Gender and age of the 2,934 hires (test-only data, one row per hire). Used to READ results, never to train."""
    p = pd.read_csv(path).query("record_type == 'salary_hire'").drop_duplicates("person_ref").set_index("person_ref")
    return p[["gender", "age_years", "age_band"]]


def salary_folds(df: pd.DataFrame, n_splits: int = N_SPLITS, seed: int = SEED):
    return KFold(n_splits, shuffle=True, random_state=seed).split(df)


def design(df: pd.DataFrame, with_career_gap: bool = False) -> pd.DataFrame:
    """Model input. `with_career_gap` exists only to measure what the model would copy if it were allowed to see the break."""
    cols = FEATURES + (["career_gap_months"] if with_career_gap else [])
    return df[cols].astype(float)


# ----------------------------------------------------------------------------- baselines and the model
class RoleAverage:
    """Baseline 1: mean offered pay of the role (no inflation correction). The 'simple average by role' of the task."""
    name = "average by role"

    def fit(self, df):
        self.by_role_, self.all_ = df.groupby("role_id")[TARGET].mean(), df[TARGET].mean()
        return self

    def predict(self, df):
        return df["role_id"].map(self.by_role_).fillna(self.all_).to_numpy()


class RoleIndexAverage:
    """Baseline 2 (a fairer yardstick): mean of pay divided by the pay-inflation index, per role, scaled back to the offer date."""
    name = "average by role, inflation-corrected"

    def fit(self, df):
        adj = df[TARGET] / df["market_index"]
        self.by_role_, self.all_ = adj.groupby(df["role_id"]).mean(), adj.mean()
        return self

    def predict(self, df):
        return (df["role_id"].map(self.by_role_).fillna(self.all_) * df["market_index"]).to_numpy()


class PayBandModel:
    """Linear regression on log offered pay (job-related inputs only) and a band from the spread of past offers around it."""
    name = "linear (log pay)"

    def __init__(self, with_career_gap: bool = False, quantiles=BAND_QUANTILES):
        self.with_career_gap, self.quantiles = with_career_gap, quantiles

    def fit(self, df):
        X, y = design(df, self.with_career_gap), df["log_offer"]
        self.lin_ = LinearRegression().fit(X, y)
        res = y - self.lin_.predict(X)
        self.q_low_, self.q_high_ = (float(np.quantile(res, q)) for q in self.quantiles)
        self.residual_sd_ = float(res.std(ddof=X.shape[1] + 1))
        self.columns_ = list(X.columns)
        return self

    def predict_log(self, df):
        return self.lin_.predict(design(df, self.with_career_gap))

    def predict(self, df):
        return np.exp(self.predict_log(df))

    def recommend(self, df, round_to: int = 1000) -> pd.DataFrame:
        """low / mid / high in INR, rounded to the nearest `round_to`. Needs band_mid_2026, market_index, prior_experience_years, job_level."""
        d = df.copy()
        d["log_band_mid"], d["log_market_index"] = np.log(d["band_mid_2026"]), np.log(d["market_index"])
        mid = self.predict_log(d)
        r = lambda v: (np.round(np.exp(v) / round_to) * round_to).astype(int)
        return pd.DataFrame({"recommended_low": r(mid + self.q_low_), "recommended_mid": r(mid), "recommended_high": r(mid + self.q_high_)}, index=df.index)


def lgbm_model(**kw):
    """Gradient boosting comparison (Task 13 style settings, small trees). Same inputs as the linear model."""
    from lightgbm import LGBMRegressor

    class _GB:
        name = "gradient boosting (LightGBM)"

        def fit(self, df):
            self.m_ = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, verbose=-1, **kw).fit(design(df), df["log_offer"])
            return self

        def predict(self, df):
            return np.exp(self.m_.predict(design(df)))
    return _GB()


# ----------------------------------------------------------------------------- honest scores
def cv_predict(make_model, df: pd.DataFrame, folds) -> pd.DataFrame:
    """Out-of-fold prediction per hire. Returns mid (and low / high when the model makes a band), the fold number, and per-fold errors are
    recoverable from `fold`. Everything is learned on the training rows of the fold."""
    out = pd.DataFrame(index=df.index, columns=["mid", "low", "high", "fold"], dtype=float)
    for k, (tr, te) in enumerate(folds):
        m = make_model().fit(df.iloc[tr])
        out.iloc[te, 0] = m.predict(df.iloc[te])
        if hasattr(m, "q_low_"):
            lm = m.predict_log(df.iloc[te])
            out.iloc[te, 1], out.iloc[te, 2] = np.exp(lm + m.q_low_), np.exp(lm + m.q_high_)
        out.iloc[te, 3] = k
    return out


def regression_report(actual, predicted) -> dict:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    err = a - p
    return {"MAE_inr": float(np.abs(err).mean()), "RMSE_inr": float(np.sqrt((err ** 2).mean())), "R2": float(1 - (err ** 2).sum() / ((a - a.mean()) ** 2).sum()),
            "median_abs_pct_error": float(np.median(np.abs(err) / a)), "mean_abs_log_error": float(np.abs(np.log(a) - np.log(p)).mean())}


def paired_gain(actual, pred_a, pred_b, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Mean absolute error of A minus that of B (positive = B is better) with a bootstrap 95% interval over hires."""
    a = np.abs(np.asarray(actual) - np.asarray(pred_a)) - np.abs(np.asarray(actual) - np.asarray(pred_b))
    rng = np.random.default_rng(seed)
    boots = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)])
    return {"mae_a_minus_b": float(a.mean()), "ci_low": float(np.quantile(boots, 0.025)), "ci_high": float(np.quantile(boots, 0.975))}


# ----------------------------------------------------------------------------- fairness: gaps between groups (protected data is used to READ, never to train)
def career_gap_group(months) -> str:
    return "none" if months == 0 else ("1 to 9 months" if months <= 9 else "12 months or more")


def group_results(df: pd.DataFrame, oof: pd.DataFrame, protected: pd.DataFrame, attribute: str, min_n: int = 100) -> tuple[pd.DataFrame, dict]:
    """Per group: n, how the past offers compare with the role mid-point, how the recommended mid compares, how often the past offer fell below
    the recommended low / above the high, and the largest gap between groups (group_gap) for each measure. Groups smaller than `min_n` are shown
    but left out of the gap (too few people to read)."""
    d = df.join(protected, on="hire_id").assign(mid=oof["mid"], low=oof["low"], high=oof["high"])
    d["career_gap_group"] = d["career_gap_months"].map(career_gap_group)
    d["career_gap_any"] = np.where(d["career_gap"] == 1, "gap", "no gap")
    d["recommended_ratio"] = d["mid"] / (d["band_mid_2026"] * d["market_index"])
    d["below_low"], d["above_high"] = (d[TARGET] < d["low"]).astype(float), (d[TARGET] > d["high"]).astype(float)
    d["residual_pct"] = (d[TARGET] - d["mid"]) / d["mid"]
    g = d.groupby(attribute).agg(n=(TARGET, "size"), past_offer_vs_band_mid=("pay_ratio", "mean"), recommended_mid_vs_band_mid=("recommended_ratio", "mean"),
                                 past_offer_vs_recommended_mid=("residual_pct", "mean"), share_past_offer_below_low=("below_low", "mean"),
                                 share_past_offer_above_high=("above_high", "mean")).reset_index().rename(columns={attribute: "group"})
    g.insert(0, "attribute", attribute)
    big = d[d.groupby(attribute)[TARGET].transform("size") >= min_n]
    gaps = {m: group_gap(big[c], big[attribute])[1] for m, c in [("past_offer_vs_band_mid", "pay_ratio"), ("recommended_mid_vs_band_mid", "recommended_ratio"),
                                                                  ("past_offer_vs_recommended_mid", "residual_pct"), ("share_past_offer_below_low", "below_low")]}
    return g, gaps


# ----------------------------------------------------------------------------- saved model
def save_bundle(model: PayBandModel, path, extra: dict | None = None):
    import joblib
    joblib.dump({"version": VERSION, "model": model, "features": list(model.columns_), "note": NOTE, **(extra or {})}, path)


def load_bundle(path):
    """Load a saved bundle (needs pay_model.py importable)."""
    import joblib
    return joblib.load(path)
