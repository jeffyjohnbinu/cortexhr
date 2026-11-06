"""CortexHR Task 13: attrition model v2 (gradient boosting), built on the Task 2 pipeline in features.py.

    X, y, groups = features.load_attrition();  att, pay = features.load_monthly()
    pipe  = make_pipeline(att, pay, use_monthly=False)         # features.build_pipeline() minus the 12 monthly columns
    folds = list(task3_folds(X, y))                            # StratifiedKFold(5, shuffle=True, random_state=42): the same folds for every model
    oof, per_fold = cv_predict(lambda: lgbm(**DEFAULT_PARAMS), X, y, folds, lambda: make_pipeline(att, pay, False))

Rules this file keeps
1. The preprocessing pipeline is refitted on the training rows of every fold; the target never enters it (features.py rule 2 and 4).
2. Every model is scored on the SAME folds, so differences between models are paired differences (no luck of the split).
3. Anything chosen from the data (hyper-parameters, calibration) is chosen inside the training rows of a fold when an honest score is reported (nested CV).
4. The monthly attendance and payroll columns are NOT used in the primary model (see notebooks/13_attrition_v2.ipynb, section 2, for the ablation that decided it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import features as F

VERSION = "attrition-v2"
SEED = 42                       # Task 3 folds: the kit's StratifiedKFold(5, shuffle=True, random_state=42) (provisional until checked against the Task 3 notebook)
N_SPLITS = 5

DEFAULT_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=30,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0)
SPACE = dict(learning_rate=[0.02, 0.03, 0.05], n_estimators=[100, 200, 300, 400], num_leaves=[4, 8, 16], min_child_samples=[20, 40, 80],
             subsample=[0.7, 0.9], colsample_bytree=[0.5, 0.8], reg_lambda=[1.0, 5.0, 20.0])


# --------------------------------------------------------------------------- pipeline and folds
def task3_folds(X, y, n_splits: int = N_SPLITS, seed: int = SEED):
    """The folds of Task 3: stratified, shuffled, fixed seed."""
    return StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)


class DropColumns(BaseEstimator, TransformerMixin):
    """Remove columns by position from the model-ready array (used to drop the 12 monthly columns)."""

    def __init__(self, indices=()):
        self.indices = indices

    def fit(self, X, y=None):
        self.keep_ = np.array([i for i in range(np.asarray(X).shape[1]) if i not in set(self.indices)])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


# features.build_pipeline() puts the numeric block first, in NUMERIC_COLUMNS order, so these positions are fixed
MONTHLY_IDX = [F.NUMERIC_COLUMNS.index(c) for c in F.MONTHLY_COLUMNS]


def make_pipeline(attendance=None, payroll=None, use_monthly: bool = False) -> Pipeline:
    """The Task 2 pipeline. With use_monthly=False the 12 monthly columns are removed from its output (the attendance and
    payroll tables are then not even read)."""
    if use_monthly:
        return F.build_pipeline(attendance, payroll)
    return Pipeline([("features", F.build_pipeline(None, None)), ("drop_monthly", DropColumns(MONTHLY_IDX))])


def model_feature_names(pipe: Pipeline, use_monthly: bool = False) -> list[str]:
    inner = pipe if use_monthly else pipe.named_steps["features"]
    names = F.feature_names(inner)
    return names if use_monthly else [n for i, n in enumerate(names) if i not in set(MONTHLY_IDX)]


# --------------------------------------------------------------------------- models
def lgbm(**params):
    import lightgbm as lgb
    kw = dict(DEFAULT_PARAMS)
    kw.update(params)
    return lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1, deterministic=True, force_row_wise=True, **kw)


def logreg():
    return LogisticRegression(max_iter=2000, class_weight="balanced")


def search_candidates(n: int = 24, seed: int = SEED) -> list[dict]:
    """The a-priori default first, then n-1 random combinations of SPACE (seeded, no duplicates)."""
    rng = np.random.default_rng(seed)
    out, seen = [dict(DEFAULT_PARAMS)], {tuple(sorted(DEFAULT_PARAMS.items()))}
    while len(out) < n:
        c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        c["subsample_freq"] = 1
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key), out.append(c)
    return out


def complexity(p: dict) -> float:
    """A simple measure of how much a boosting model can fit: trees x leaves x learning rate."""
    return p["n_estimators"] * p["num_leaves"] * p["learning_rate"]


def one_se_choice(results: pd.DataFrame) -> int:
    """Index of the SIMPLEST candidate whose mean ROC-AUC is within one standard error of the best (guards against picking luck).
    results needs columns: roc_mean, roc_se, complexity."""
    best = results.roc_mean.idxmax()
    ok = results[results.roc_mean >= results.loc[best, "roc_mean"] - results.loc[best, "roc_se"]]
    return int(ok.sort_values(["complexity", "roc_mean"], ascending=[True, False]).index[0])


# --------------------------------------------------------------------------- cross-validation on the Task 3 folds
def split_matrices(X: pd.DataFrame, y: pd.Series, folds, pipe_factory):
    """Fit the preprocessing pipeline on each training part (target not passed), transform both parts. Cached so several models share it."""
    out = []
    for tr, te in folds:
        pipe = pipe_factory().fit(X.iloc[tr])
        out.append(dict(tr=tr, te=te, Ztr=pipe.transform(X.iloc[tr]), Zte=pipe.transform(X.iloc[te]), ytr=y.iloc[tr].to_numpy(), yte=y.iloc[te].to_numpy()))
    return out


def fold_metrics(y, s) -> dict:
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}


def cv_predict(model_factory, mats: list[dict], n: int):
    """Out-of-fold scores and per-fold metrics for one model on prepared fold matrices."""
    oof = np.full(n, np.nan)
    rows = []
    for i, m in enumerate(mats):
        mod = model_factory().fit(m["Ztr"], m["ytr"])
        s = mod.predict_proba(m["Zte"])[:, 1]
        oof[m["te"]] = s
        rows.append({"fold": i, **fold_metrics(m["yte"], s)})
    return oof, pd.DataFrame(rows)


def top_fraction_report(y, s, fraction: float = 0.10) -> dict:
    """Precision and recall when the top `fraction` of scores is flagged (the High band), and the lift over the base rate."""
    y, s = np.asarray(y), np.asarray(s)
    k = max(1, int(len(y) * fraction))
    flag = np.zeros(len(y), bool)
    flag[np.argsort(-s, kind="mergesort")[:k]] = True
    prec = y[flag].mean()
    return {"precision_top10": float(prec), "recall_top10": float(y[flag].sum() / y.sum()), "lift_top10": float(prec / y.mean())}


def corrected_ttest(diffs, n_train: int, n_test: int, alpha: float = 0.05) -> dict:
    """Nadeau and Bengio's corrected resampled t-test on paired per-fold differences from (repeated) k-fold CV.
    Plain t-tests on CV folds are too optimistic because the folds share training rows; the correction inflates the variance."""
    d = np.asarray(diffs, float)
    j = len(d)
    var = d.var(ddof=1) * (1.0 / j + n_test / n_train)
    se = float(np.sqrt(var))
    t = float(d.mean() / se) if se > 0 else float("inf")
    crit = stats.t.ppf(1 - alpha / 2, j - 1)
    return {"mean_diff": float(d.mean()), "se": se, "t": t, "p_value": float(2 * stats.t.sf(abs(t), j - 1)),
            "ci_low": float(d.mean() - crit * se), "ci_high": float(d.mean() + crit * se), "n_pairs": j,
            "folds_where_first_wins": int((d > 0).sum())}


def repeated_cv_scores(model_factory, X, y, pipe_factory, repeats: int = 5, seed: int = SEED, mats_cache: dict | None = None) -> pd.DataFrame:
    """Per-fold ROC-AUC / PR-AUC over `repeats` different shuffles of the 5 folds (seeds seed, seed+1, ...)."""
    rows = []
    for r in range(repeats):
        key = (r, seed)
        if mats_cache is not None and key in mats_cache:
            mats = mats_cache[key]
        else:
            mats = split_matrices(X, y, task3_folds(X, y, seed=seed + r), pipe_factory)
            if mats_cache is not None:
                mats_cache[key] = mats
        _, df = cv_predict(model_factory, mats, len(y))
        df.insert(0, "repeat", r)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- calibration
def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of the predicted probability: mean predicted against share that really left."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index()


def expected_calibration_error(y, p, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t.n * (t.mean_predicted - t.observed_rate).abs()).sum() / t.n.sum())


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Logistic regression of the outcome on logit(prediction): slope 1 and intercept 0 mean calibrated; slope below 1 means over-confident."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), np.asarray(y))
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def calibration_summary(y, p) -> dict:
    slope, intercept = calibration_slope_intercept(y, p)
    return {"brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p), "slope": slope, "intercept": intercept,
            "mean_predicted": float(np.mean(p)), "base_rate": float(np.mean(y))}


class ScoreCalibrator:
    """Monotone map from a raw model score to a probability, learned on out-of-fold scores. method: 'sigmoid' (Platt) or 'isotonic'."""

    def __init__(self, method: str = "sigmoid"):
        self.method = method

    def fit(self, scores, y):
        if self.method == "sigmoid":
            self.m_ = LogisticRegression(C=1e6, max_iter=1000).fit(logit(scores).reshape(-1, 1), np.asarray(y))
        elif self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.m_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(np.asarray(scores), np.asarray(y))
        else:
            raise ValueError(self.method)
        return self

    def predict(self, scores):
        if self.method == "sigmoid":
            return self.m_.predict_proba(logit(scores).reshape(-1, 1))[:, 1]
        return self.m_.predict(np.asarray(scores))


# --------------------------------------------------------------------------- tuning that does not fool itself
def evaluate_candidates(mats: list[dict], candidates: list[dict], n: int):
    """Score every candidate on prepared fold matrices. Returns the table and each candidate's out-of-fold scores."""
    rows, oofs = [], []
    k = len(mats)
    for i, p in enumerate(candidates):
        oof, df = cv_predict(lambda p=p: lgbm(**p), mats, n)
        rows.append({"cfg": i, **p, "roc_mean": df.roc_auc.mean(), "roc_sd": df.roc_auc.std(ddof=1), "roc_se": df.roc_auc.std(ddof=1) / np.sqrt(k),
                     "pr_mean": df.pr_auc.mean(), "complexity": complexity(p)})
        oofs.append(oof)
    return pd.DataFrame(rows), oofs


def nested_tune(X, y, outer_folds, pipe_factory, candidates, inner_splits: int = 3, seed_base: int = 100, methods=("sigmoid", "isotonic")):
    """Nested cross-validation. For each outer fold (the Task 3 folds): choose the hyper-parameters by an inner CV on the outer TRAINING rows
    only (one-standard-error rule), fit on those rows, score the outer test rows. Calibrators are learned on the inner out-of-fold scores.
    Returns the outer out-of-fold raw scores, the calibrated versions, and a table of what each outer fold chose."""
    n = len(y)
    raw = np.full(n, np.nan)
    cal = {m: np.full(n, np.nan) for m in methods}
    rows = []
    for i, (tr, te) in enumerate(outer_folds):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        inner = split_matrices(Xtr, ytr, StratifiedKFold(inner_splits, shuffle=True, random_state=seed_base + i).split(Xtr, ytr), pipe_factory)
        table, oofs = evaluate_candidates(inner, candidates, len(tr))
        k = one_se_choice(table)
        pipe = pipe_factory().fit(Xtr)
        model = lgbm(**candidates[k]).fit(pipe.transform(Xtr), ytr.to_numpy())
        s = model.predict_proba(pipe.transform(X.iloc[te]))[:, 1]
        raw[te] = s
        for m in methods:
            cal[m][te] = ScoreCalibrator(m).fit(oofs[k], ytr.to_numpy()).predict(s)
        rows.append({"outer_fold": i, "selected_cfg": k, **{p: candidates[k][p] for p in SPACE}, "inner_best_roc": table.roc_mean.max(), "inner_selected_roc": table.roc_mean[k],
                     **{f"outer_{a}": b for a, b in fold_metrics(y.iloc[te].to_numpy(), s).items()}})
    return raw, cal, pd.DataFrame(rows)


# --------------------------------------------------------------------------- using the saved model
def load_bundle(path):
    """Load a saved model bundle (a dict: pipeline, booster, calibrator, feature_names, params, version). Needs features.py and this file importable."""
    import joblib
    return joblib.load(path)


def predict_risk(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Raw attrition rows in; per row the raw model score and the calibrated probability of leaving within 12 months out.
    A score is advice for a person to read, never a decision."""
    Z = bundle["pipeline"].transform(rows)
    raw = bundle["booster"].predict_proba(Z)[:, 1]
    cal = bundle["calibrator"]
    prob = cal.predict(raw) if cal is not None else raw
    return pd.DataFrame({"employee_id": rows["employee_id"].to_numpy(), "raw_score": raw, "probability": prob, "model_version": bundle["version"]})
