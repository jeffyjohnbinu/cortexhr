"""Task 4 checks. Run:  pytest -v tests/"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluation as E  # noqa: E402


def test_bands_have_exact_10_20_70_split_even_with_ties():
    scores = np.r_[np.full(500, 0.3), np.linspace(0, 1, 500)]
    b = E.risk_bands(scores)
    assert (b == "High").sum() == 100 and (b == "Medium").sum() == 200 and (b == "Low").sum() == 700


def test_high_band_holds_the_highest_scores():
    s = np.random.default_rng(0).random(1000)
    b = E.risk_bands(s)
    assert s[b == "High"].min() >= s[b == "Medium"].max() >= s[b == "Medium"].min() >= s[b == "Low"].max()


def test_perfect_score_gives_perfect_report():
    y = np.r_[np.ones(10), np.zeros(90)]
    r = E.binary_report(y, y.astype(float))
    assert r["roc_auc"] == 1 and r["pr_auc"] == 1 and r["recall_top10pct"] == 1 and r["lift_top10pct"] == 10


def test_dummy_score_is_a_coin_flip_and_looks_85_percent_accurate():
    y = np.r_[np.ones(15), np.zeros(85)]
    r = E.binary_report(y, np.full(100, 0.15))
    assert r["roc_auc"] == 0.5 and r["recall"] == 0 and r["accuracy"] == 0.85 and r["pr_auc"] == pytest.approx(0.15)


def test_band_table_counts_add_up():
    y = np.r_[np.ones(20), np.zeros(180)]
    s = np.r_[np.linspace(1, 0.5, 20), np.linspace(0.6, 0, 180)]
    t = E.band_table(y, E.risk_bands(s))
    assert t.people.sum() == 200 and t.leavers.sum() == 20 and t.loc["High", "people"] == 20
