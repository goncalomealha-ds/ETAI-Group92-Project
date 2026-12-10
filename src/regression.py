"""Model construction for Regression tasks."""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor

from src.preprocessing import build_preprocessor


def adaboost_regressor(max_depth: int = 3, random_state=None, **params):
    """
    AdaBoost Regressor over decision trees of depth `max_depth`.
    `params` go to AdaBoostRegressor. The base trees' depth is tuned as `model__estimator__max_depth`.
    """
    base_estimator = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    return AdaBoostRegressor(estimator=base_estimator, random_state=random_state, **params)


def oblique_random_forest_regressor(
    n_estimators: int = 100,
    n_components: int = 9,
    max_depth: int | None = 5,
    min_samples_leaf: int = 25,
    max_features="sqrt",
    random_state=None,
    **params,
):
    """
    Oblique Random Forest Regressor: BaggingRegressor over pipelines of
    SparseRandomProjection followed by DecisionTreeRegressor.
    """
    base_estimator = Pipeline(
        steps=[
            ("project", SparseRandomProjection(n_components=n_components, random_state=random_state)),
            (
                "tree",
                DecisionTreeRegressor(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return BaggingRegressor(
        estimator=base_estimator,
        n_estimators=n_estimators,
        random_state=random_state,
        **params,
    )


_REGRESSORS = {
    "dummy": DummyRegressor,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "oblique_random_forest": oblique_random_forest_regressor,
    "adaboost": adaboost_regressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def build_regressor(regression_config: dict):
    """
    Builds a regressor instance from a model config or 'regression' configuration dictionary.
    Supports fallback to 'model' for compatibility.
    """
    if "type" in regression_config:
        model_config = regression_config
    else:
        model_config = regression_config.get("regression", regression_config.get("model", {}))

    model_type = model_config.get("type", "dummy")
    params = dict(model_config.get("params") or {})

    if model_type not in _REGRESSORS:
        raise ValueError(f"Unknown regressor type: {model_type}. Options: {list(_REGRESSORS)}")

    return _REGRESSORS[model_type](**params)


class RegressionVoteSelector(SelectorMixin, BaseEstimator):
    """
    Feature selector adapted for regression tasks, combining Random Forest,
    Gradient Boosting, and L1 Regularization (Lasso) importances/coefficients.
    Includes feature and target scaling for Lasso to prevent convergence warnings.
    """

    votes_: np.ndarray
    support_: np.ndarray

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        # Scale both X and y temporarily so Lasso converges cleanly even with large spend values
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        X_scaled = x_scaler.fit_transform(X)
        y_arr = np.asarray(y, dtype=float)
        y_scaled = y_scaler.fit_transform(y_arr.reshape(-1, 1)).ravel()

        forest = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=25,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X, y_arr)

        booster = GradientBoostingRegressor(
            max_depth=3,
            min_samples_leaf=25,
            random_state=self.random_state,
        ).fit(X, y_arr)

        lasso = Lasso(
            alpha=0.05,
            max_iter=30000,
            tol=1e-3,
            random_state=self.random_state,
        ).fit(X_scaled, y_scaled)

        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (np.abs(lasso.coef_) > 1e-6).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_


def build_regression_pipeline(
    preprocessing_config: dict,
    model_config: dict,
    selection_config: dict | None = None,
    memory=None,
) -> Pipeline:
    """
    Builds the full regression pipeline: preprocessor + optional selector + model.
    """
    steps = []

    preprocessor = build_preprocessor(preprocessing_config)
    steps.append(("preprocessor", preprocessor))

    if selection_config and selection_config.get("enabled", False):
        nested_params = selection_config.get("params") or {}
        min_votes = selection_config.get("min_votes", nested_params.get("min_votes", 2))
        random_state = selection_config.get("random_state", nested_params.get("random_state", None))
        selector = RegressionVoteSelector(min_votes=min_votes, random_state=random_state)
        steps.append(("select", selector))

    model = build_regressor(model_config)
    steps.append(("model", model))

    return Pipeline(steps, memory=memory)