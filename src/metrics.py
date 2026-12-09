from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import numpy as np


def compute_metrics(y_true, y_pred, weight = None):
    """
    Compute the metrics of a given prediction against the true values, taking into
    account the weights of each pixel

    Parameters
    ----------
    y_true : array
        True values
    y_pred : array
        Predicted values
    weight : array or None
        Number of real pixels each sample accounts for. None means unweighted

    Returns
    -------
    metrics : dict
        Dictionary with the metrics of the prediction


    Notes
    -----
    - rows with NaN values in y_true are dropped
    """

    y_true = np.asarray(y_true, dtype = float)
    y_pred = np.asarray(y_pred, dtype = float)
    valid  = ~np.isnan(y_true)

    y_true= y_true[valid]
    y_pred = y_pred[valid]
    if weight is not None:
        weight = np.asarray(weight, dtype = float)[valid]


    metrics = {}
    metrics["mae"]  = mean_absolute_error(y_true, y_pred, sample_weight = weight)
    metrics["r2"]   = r2_score(y_true, y_pred, sample_weight = weight)
    metrics["rmse"] = root_mean_squared_error(y_true, y_pred, sample_weight = weight)
    metrics["n"]    = int(valid.sum())

    return metrics


def skill(score, reference):
    """
    Compute the skill of a given prediction against its reference forecast

    Parameters
    ----------
    score : float, or array of floats
        Error metric of the forecast being evaluated
    reference : float
        Same error metric for the reference (climatology or persistance) forecast

    Returns
    -------
    skill : float, or array of floats
        1 = perfect forecast, 0 = as good as the reference, < 0 = worse than the reference

    Notes
    -----
    - Only valid for errors where lower means better (R2 is thus excluded)

    """

    s = np.asarray(score)
    r = np.asarray(reference)

    if len(s) != len(r):
        raise ValueError("score and reference must be of the same length")

    return 1 - np.asarray(s) / np.asarray(r)


def fit_damping(ndmi_lag0, y_h, weight = None):

    """
    Fit the parameters for the damped persistance baseline

    Parameters
    ----------
    ndmi_lag0: array
        independent variable x. Filled ndmi anomaly at lag0 
    y_h: array
        dependent variable y. Unfilled ndmi anomaly at lead h
    weight : array or None
        Number of real pixels each sample accounts for. None means unweighted

    Returns
    -------
    a_h: float
        slope minimising sum w(y - a_h x)^2

    Raises
    ------
    ValueError
        if there are no rows with both finite x and y
    ValueError
        if all rows have either x=0 or w=0 such that slope is undefined, to avoid division by 0

    Notes
    -----
    - only pixels with valid data are taken into account. Setting them to zero instead 
      would bias the fitting towards the climatology baseline
    - if no weight is provided, all pixels count as 1
    
    """

    x = np.asarray(ndmi_lag0, dtype = float)
    y = np.asarray(y_h, dtype = float)
    if weight is None:
        w = np.ones_like(x)
    else: 
        w = np.asarray(weight, dtype = float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    if not valid.any():
        raise ValueError("fit_damping: there are no rows with both finite x and y")

    # mask the valid values
    x = x[valid]
    y = y[valid]
    w = w[valid]

    # compute a
    denom = np.sum(w * x * x)
    if denom == 0:
        raise ValueError("fit_damping: slope is undefined, dividing by 0")

    a = np.sum(w * x * y) / denom

    return a
