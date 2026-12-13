"""Metric correctness against hand-computed reference values.

OFFICIAL section: once the Round 1 metric is published, add the worked
examples from the official specification here and assert our implementation
reproduces them exactly.
"""
import numpy as np
import pytest

from src.evaluation.metrics import METRICS, get_metric


def test_rmse_hand():
    # errors 0,0,2 -> sqrt(4/3)
    assert get_metric("rmse")([1, 2, 3], [1, 2, 5]) == pytest.approx(np.sqrt(4 / 3))


def test_mae_mse_hand():
    assert get_metric("mae")([0, 0], [1, -3]) == pytest.approx(2.0)
    assert get_metric("mse")([0, 0], [1, -3]) == pytest.approx(5.0)


def test_rmsle_hand():
    y, p = np.array([0.0, np.e - 1]), np.array([0.0, 0.0])  # log1p diffs: 0, 1
    assert get_metric("rmsle")(y, p) == pytest.approx(np.sqrt(0.5))
    with pytest.raises(ValueError):
        get_metric("rmsle")([1.0], [-1.0])


def test_auc_hand():
    # pairs (pos,neg): (0.8,0.1)>,(0.8,0.4)>,(0.35,0.1)>,(0.35,0.4)< -> 3/4
    assert get_metric("roc_auc")([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_logloss_hand_and_clipping():
    ll = get_metric("logloss")([1, 0], [0.8, 0.4])
    assert ll == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)
    assert np.isfinite(get_metric("logloss")([1], [0.0]))  # clipped, not inf


def test_label_metrics_hand():
    y, p = [1, 1, 0, 0], [1, 0, 0, 0]
    assert get_metric("accuracy")(y, p) == pytest.approx(0.75)
    assert get_metric("f1")(y, p) == pytest.approx(2 * 1 * 0.5 / 1.5)  # P=1, R=.5


def test_directions():
    assert METRICS["roc_auc"].greater_is_better and not METRICS["rmse"].greater_is_better
    assert METRICS["rmse"].better(0.1, 0.2) and METRICS["roc_auc"].better(0.9, 0.8)


def test_unknown_metric_raises():
    with pytest.raises(KeyError):
        get_metric("made_up_metric")


# ---------------------------------------------------------------- OFFICIAL
# TODO(round1): paste the official metric's worked example(s) here.


# Round 1 (Factory Doctor): "Macro-averaged F1 score over the 5 labels: F1 is computed for
# each label and the 5 values are averaged with equal weight" (PROBLEM_STATEMENT.md s.5).
def test_round1_macro_f1_hand():
    y = ["a", "a", "b", "b", "c"]
    p = ["a", "b", "b", "b", "c"]
    # F1_a: P=1,R=1/2 -> 2/3 ; F1_b: P=2/3,R=1 -> 4/5 ; F1_c: 1  -> mean = (2/3+4/5+1)/3
    assert get_metric("f1_macro")(y, p) == pytest.approx((2 / 3 + 0.8 + 1) / 3)


def test_round1_all_healthy_scores_near_zero():
    # statement: "predicting healthy for everything scores close to zero"
    labels = ["healthy"] * 291 + ["imbalance"] * 197 + ["bearing_fault"] * 184 + ["misalignment"] * 178 + ["looseness"] * 150
    s = get_metric("f1_macro")(labels, ["healthy"] * len(labels))
    f1_h = 2 * 0.291 / (1 + 0.291)
    assert s == pytest.approx(f1_h / 5, abs=1e-3) and s < 0.1
