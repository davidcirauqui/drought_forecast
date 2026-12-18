import re

import numpy as np
import pandas as pd


# Display order of the groups (also the column order of grouped_values)
GROUPS = [
    "ndmi_lag0",
    "ndmi_lags",
    "soil_moisture",
    "spi",
    "past_weather",
    "future_weather",
    "calendar",
    "static",
    "quality",
]

_STATIC = {"lc_class", "elevation", "slope", "northness", "eastness", "irrigated"}
_CALENDAR = {"month_sin", "month_cos"}
_WEATHER = {"tp", "t2m", "pev", "e"}
_LAGGED_GROUP = {
    "ndmi_anomaly_filled": "ndmi_lags",
    "swvl1": "soil_moisture",
    "swvl2": "soil_moisture",
    "spi3": "spi",
    "spi6": "spi",
    "spi12": "spi",
    "valid_mask": "quality",
    **{var: "past_weather" for var in _WEATHER},
}
_SUFFIX = re.compile(r"^(?P<var>.+)_(?P<kind>lag|lead)(?P<k>\d+)$")


def feature_group(name):
    """
    Map a feature column to its group

    Parameters
    ----------
    name : str
        Feature column name, as returned by feature_columns

    Returns
    -------
    group : str
        One of GROUPS

    Raises
    ------
    ValueError
        If the name does not belong to any known group
    """
    if name in _STATIC:
        return "static"
    if name in _CALENDAR:
        return "calendar"

    match = _SUFFIX.match(name)
    if match is None:
        raise ValueError(f"Unknown feature: {name}")
    var, kind, k = match["var"], match["kind"], int(match["k"])

    if kind == "lead":
        if var in _WEATHER:
            return "future_weather"
        raise ValueError(f"Unknown feature: {name}")

    if var == "ndmi_anomaly_filled" and k == 0:
        return "ndmi_lag0"
    if var in _LAGGED_GROUP:
        return _LAGGED_GROUP[var]
    raise ValueError(f"Unknown feature: {name}")


def grouped_values(expl):
    """
    Sum the signed SHAP values of the features in each group, row by row

    Parameters
    ----------
    expl : shap.Explanation
        Explanation with values of shape (n_rows, n_features) and feature_names

    Returns
    -------
    values : pd.DataFrame
        Shape (n_rows, n_groups), columns in GROUPS order (only groups present).
        Each row still adds up to prediction - base value
    """
    groups = np.array([feature_group(name) for name in expl.feature_names])
    values = np.asarray(expl.values)

    present = [g for g in GROUPS if g in groups]
    return pd.DataFrame(
        {g: values[:, groups == g].sum(axis = 1) for g in present}
    )


def grouped_importance(expl, weight = None):
    """
    Mean absolute SHAP value per group (sum within the group first, then abs)

    Parameters
    ----------
    expl : shap.Explanation
        Explanation with values of shape (n_rows, n_features) and feature_names
    weight : array or None
        Number of real pixels each row accounts for. None means unweighted

    Returns
    -------
    importance : pd.Series
        Importance per group, sorted in descending order
    """
    values = grouped_values(expl)
    importance = np.average(np.abs(values), axis = 0, weights = weight)
    return pd.Series(importance, index = values.columns).sort_values(ascending = False)
