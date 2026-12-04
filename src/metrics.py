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
    score : float
        Error metric of the forecast being evaluated
    reference : float
        Same error metric for the reference (climatology or persistance) forecast

    Returns
    -------
    skill : float
        1 = perfect forecast, 0 = as good as the reference, < 0 = worse than the reference

    Notes
    -----
    - Only valid for errors where lower means better (R2 is thus excluded)

    """

    return 1 - np.asarray(score) / np.asarray(reference)
