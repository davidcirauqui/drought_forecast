import lightgbm as lgb


def fit_lgbm(train, val, features, target, params, seed = 0, early_stopping = 100):

    """
    Fit a LightGBM regressor

    Parameters
    ----------
    train : pd.DataFrame
        feature table for the training split. Must include a 'weight' column
    val : pd.DataFrame
        feature table for the validation split. Must include a 'weight' column
    features : list[str]
        feature columns, computed by feature_columns(table, weather, lead)
    target : str
        target column
    params : dict
        parameters to feed the LGBMRegressor
    seed : int
        random seed
    early_stopping : int
        maximum number of allowed training steps without improvement of the validation score

    returns
    -------
    lgb.LGBMRegressor
        fitted model

    Notes
    -----
    - rows with nan target are dropped
    - training is not weighted, so that rare land cover classes are learnt too
    - early stopping uses weighted rmse
    """

    tr = train[train[target].notna()]
    va = val[val[target].notna()]
    x = tr[features]
    y = tr[target]

    model = lgb.LGBMRegressor(**params, random_state = seed)
    model.fit(x, y, 
              eval_X = va[features], eval_y = va[target],
              eval_sample_weight = [va.weight], eval_metric = "rmse",
              callbacks = [lgb.early_stopping(early_stopping, verbose = False)]
    )

    return model

