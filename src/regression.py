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
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor
from sklearn.random_projection import SparseRandomProjection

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
    max_depth: int | None = None,
    max_features="sqrt",
    random_state=None,
    **params,
):
    """
    Oblique Random Forest Regressor: BaggingRegressor over pipelines of
    SparseRandomProjection followed by DecisionTreeRegressor.
    """
    # Project features into random linear combinations before splitting in the decision tree
    base_estimator = Pipeline(
        steps=[
            ("project", SparseRandomProjection(n_components=n_components, random_state=random_state)),
            (
                "tree",
                DecisionTreeRegressor(
                    max_depth=max_depth,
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


# Registry mapping regressor names in config to estimator factories/classes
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
    # Accept either a direct model dict or an outer config dict containing 'regression'/'model'
    if "type" in regression_config:
        model_config = regression_config
    else:
        model_config = regression_config.get("regression", regression_config.get("model", {}))

    model_type = model_config.get("type", "dummy")
    # Copy parameters so downstream calls do not mutate the config dictionary
    params = dict(model_config.get("params") or {})

    if model_type not in _REGRESSORS:
        raise ValueError(f"Unknown regressor type: {model_type}. Options: {list(_REGRESSORS)}")

    return _REGRESSORS[model_type](**params)


class RegressionVoteSelector(SelectorMixin, BaseEstimator):
    """
    Feature selector adapted for regression tasks, combining Random Forest,
    Gradient Boosting, and L1 Regularization (Lasso) importances/coefficients.
    Includes feature scaling for Lasso to prevent convergence warnings.
    """

    votes_: np.ndarray
    support_: np.ndarray

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        # 1. Scale data temporarily to guarantee Lasso converges without warnings
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 2. Train support models on training-fold data only (trees on unscaled X, Lasso on scaled X)
        forest = RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X, y)

        booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)

        lasso = Lasso(alpha=0.01, max_iter=20000, random_state=self.random_state).fit(X_scaled, y)

        # Aggregate votes across above-average tree importances and non-zero Lasso coefficients
        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (np.abs(lasso.coef_) > 1e-8).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        # Ensure fit() has been executed before querying selected features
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

    # 1. Add Preprocessing step
    preprocessor = build_preprocessor(preprocessing_config)
    steps.append(("preprocessor", preprocessor))

    # 2. Add Feature Selection step if enabled in config
    if selection_config and selection_config.get("enabled", False):
        nested_params = selection_config.get("params") or {}
        min_votes = selection_config.get("min_votes", nested_params.get("min_votes", 2))
        random_state = selection_config.get("random_state", nested_params.get("random_state", None))
        selector = RegressionVoteSelector(min_votes=min_votes, random_state=random_state)
        steps.append(("select", selector))

    # 3. Add Model step
    model = build_regressor(model_config)
    steps.append(("model", model))

    return Pipeline(steps, memory=memory)