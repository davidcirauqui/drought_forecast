import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import shap

from src.explain import GROUPS, feature_group, grouped_importance, grouped_values


def _all_feature_names():
    static = ["lc_class", "month_sin", "month_cos", "elevation", "slope",
              "northness", "eastness", "irrigated"]
    lagged = ["ndmi_anomaly_filled", "tp", "t2m", "pev", "e", "swvl1", "swvl2",
              "spi3", "spi6", "spi12", "valid_mask"]
    lags = [f"{var}_lag{k}" for var in lagged for k in range(12)]
    leads = [f"{var}_lead{k}" for var in ["tp", "t2m", "pev", "e"] for k in [1, 2, 3]]
    return static + lags + leads


def test_feature_group_covers_all_features_and_raises_on_unknown():
    groups = {feature_group(name) for name in _all_feature_names()}
    assert groups == set(GROUPS)
    assert feature_group("ndmi_anomaly_filled_lag0") == "ndmi_lag0"
    assert feature_group("ndmi_anomaly_filled_lag1") == "ndmi_lags"

    for name in ["ndvi_lag0", "swvl1_lead1", "spi3", "foo"]:
        with pytest.raises(ValueError):
            feature_group(name)


def test_grouped_values_keep_additivity():
    rng = np.random.default_rng(0)
    names = ["ndmi_anomaly_filled_lag0", "ndmi_anomaly_filled_lag1",
             "swvl1_lag0", "tp_lead1", "elevation"]
    X = pd.DataFrame(rng.normal(size = (500, len(names))), columns = names)
    y = 0.5 * X.iloc[:, 0] + 0.2 * X.iloc[:, 2] + rng.normal(scale = 0.1, size = 500)

    model = lgb.LGBMRegressor(n_estimators = 50, verbose = -1).fit(X, y)
    expl = shap.TreeExplainer(model)(X)

    reconstructed = grouped_values(expl).sum(axis = 1) + expl.base_values
    np.testing.assert_allclose(reconstructed, model.predict(X), atol = 1e-6)


def test_grouped_importance_sums_before_abs_and_uses_weights():
    expl = shap.Explanation(
        values = np.array([[0.2, -0.2, 0.1],
                           [0.0,  0.0, 0.4]]),
        feature_names = ["tp_lag3", "tp_lag4", "swvl1_lag0"],
    )

    importance = grouped_importance(expl, weight = [3, 1])

    # lags 3 and 4 cancel: net effect 0, not 0.4 (abs-then-sum)
    assert importance["past_weather"] == pytest.approx(0)
    # weighted mean of |0.1| and |0.4| with weights 3, 1
    assert importance["soil_moisture"] == pytest.approx((3 * 0.1 + 1 * 0.4) / 4)
