"""CortexHR Task 4: honest metrics and risk bands for the attrition score.

binary_report()  one table of numbers for a score vector
risk_bands()     High = top 10% by score, Medium = next 20%, Low = the rest
band_table()     counts and real leavers per band
lift_table()     leavers per decile versus picking people at random
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)

BAND_ORDER = ["High", "Medium", "Low"]


def risk_bands(scores, high: float = 0.10, medium: float = 0.20) -> pd.Series:
    """Rank everybody by score. Top `high` share = High, next `medium` share = Medium, rest = Low.

    Ranking (not a fixed cut-off like 0.5) gives HR a list of a fixed, workable size no matter how
    the model's probabilities are scaled. Ties are broken by row order so the counts are exact.
    """
    s = np.asarray(scores, dtype=float)
    n = len(s)
    order = np.argsort(-s, kind="stable")
    n_high, n_med = int(round(high * n)), int(round(medium * n))
    band = np.empty(n, dtype=object)
    band[order[:n_high]] = "High"
    band[order[n_high:n_high + n_med]] = "Medium"
    band[order[n_high + n_med:]] = "Low"
    return pd.Series(pd.Categorical(band, categories=BAND_ORDER, ordered=True),
                     index=getattr(scores, "index", None), name="risk_band")


def binary_report(y_true, scores, threshold: float = 0.5, top_frac: float = 0.10) -> dict:
    """Numbers that matter for a rare outcome. Scores are probabilities between 0 and 1."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    yhat = (s > threshold).astype(int)
    k = int(round(top_frac * len(s)))
    top = np.argsort(-s, kind="stable")[:k]
    base = y.mean()
    return {
        "rows": len(y), "leavers": int(y.sum()), "base_rate": round(base, 4),
        "roc_auc": round(roc_auc_score(y, s), 4),
        "pr_auc": round(average_precision_score(y, s), 4),
        "brier": round(brier_score_loss(y, s), 4),
        f"flagged_at_{threshold}": int(yhat.sum()),
        "precision": round(precision_score(y, yhat, zero_division=0), 4),
        "recall": round(recall_score(y, yhat), 4),
        "f1": round(f1_score(y, yhat, zero_division=0), 4),
        "accuracy": round(accuracy_score(y, yhat), 4),
        f"precision_top{int(top_frac*100)}pct": round(y[top].mean(), 4),
        f"recall_top{int(top_frac*100)}pct": round(y[top].sum() / y.sum(), 4),
        f"lift_top{int(top_frac*100)}pct": round(y[top].mean() / base, 2),
    }


def band_table(y_true, bands) -> pd.DataFrame:
    y = pd.Series(np.asarray(y_true).astype(int))
    b = pd.Series(np.asarray(bands), name="risk_band").astype(pd.CategoricalDtype(BAND_ORDER, ordered=True))
    t = y.groupby(b, observed=False).agg(people="size", leavers="sum")
    t["leaver_rate"] = (t.leavers / t.people).round(3)
    t["share_of_all_leavers"] = (t.leavers / t.leavers.sum()).round(3)
    t["lift_vs_average"] = (t.leaver_rate / y.mean()).round(2)
    return t


def lift_table(y_true, scores, groups: int = 10) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    chunks = np.array_split(order, groups)
    rows, cum = [], 0
    for i, ix in enumerate(chunks, 1):
        cum += y[ix].sum()
        rows.append({"decile": i, "people": len(ix), "leavers": int(y[ix].sum()),
                     "leaver_rate": round(y[ix].mean(), 3),
                     "lift_vs_random": round(y[ix].mean() / y.mean(), 2),
                     "cumulative_share_of_leavers": round(cum / y.sum(), 3),
                     "random_pick_share": round(i / groups, 3)})
    return pd.DataFrame(rows)
