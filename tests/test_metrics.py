import numpy as np
import pytest

from src.metrics import compute_metrics, fit_damping


def test_scores_nan_targets_are_dropped():
    y_true = [1, np.nan, 3]
    y_pred = [1, 100, 3]

    metrics = compute_metrics(y_true, y_pred)
    assert metrics["n"] == 2
    assert metrics["mae"] == pytest.approx(0)
    assert metrics["r2"] == pytest.approx(1)
    assert metrics["rmse"] == pytest.approx(0)


def test_scores_weights_are_used():
    y_true_w = [1, 2, 3]
    y_pred_w = [1, 2, 4]
    weights = [1, 1, 2]
    metrics_weighted = compute_metrics(y_true_w, y_pred_w, weight = weights)

    y_true_u = [1, 2, 3, 3]
    y_pred_u = [1, 2, 4, 4]
    metrics_unweighted = compute_metrics(y_true_u, y_pred_u)

    for key in metrics_weighted.keys():
        if key != "n":
            assert metrics_weighted[key] == pytest.approx(metrics_unweighted[key]), f"Weights are not propperly applied for {key} metric"






def test_fit_damping_raises_when_slope_undefined():
    with pytest.raises(ValueError):
        fit_damping(np.zeros(5), np.ones(5))


