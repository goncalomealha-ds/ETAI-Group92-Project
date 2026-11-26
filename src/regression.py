"""Model construction for Regression tasks."""
import numpy as np
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from xgboost import XGBRegressor
from src.preprocessing import build_preprocessor


def build_regressor(regression_config: dict):
    """
    Builds a regressor instance from the 'regression' configuration dictionary.
    Supports fallback to 'model' for compatibility.
    """
    model_config = regression_config.get("regression", regression_config.get("model", {}))
    model_type = model_config.get("type", "dummy")
    params = model_config.get("params", {})

    if model_type not in _REGRESSORS:
        raise ValueError(f"Unknown regressor type: {model_type}. Options: {list(_REGRESSORS)}")

    return _REGRESSORS[model_type](**params)


def build_regression_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict | None = None, memory=None):
    """
    Builds the full regression pipeline: preprocessor + optional selector + model.
    """
    steps = []

    # 1. Add Preprocessing step
    preprocessor = build_preprocessor(preprocessing_config)
    steps.append(("preprocessor", preprocessor))

    # 2. Add Feature Selection step if enabled in config
    if selection_config and selection_config.get("enabled", False):
        select_params = selection_config.get("params", {})
        selector = RegressionVoteSelector(**select_params)
        steps.append(("select", selector))

    # 3. Add Model step
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    
    if "_REGRESSORS" in globals() or "_REGRESSORS" in locals():
        model = _REGRESSORS[model_type](**params)
    else:
        reg_models = {
            "hist_gradient_boosting": HistGradientBoostingRegressor,
            "gradient_boosting": GradientBoostingRegressor,
            "xgboost": XGBRegressor,
        }
        model = reg_models.get(model_type, HistGradientBoostingRegressor)(**params)

    steps.append(("model", model))

    return Pipeline(steps, memory=memory)


def adaboost_regressor(max_depth: int = 3, **params):
    """
    AdaBoost Regressor over decision trees of depth `max_depth`.
    `params` go to AdaBoostRegressor. The base trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=max_depth), **params)


class RegressionVoteSelector(SelectorMixin, BaseEstimator):
    """
    Feature selector adapted for regression tasks, combining Random Forest,
    Gradient Boosting, and L1 Regularization (Lasso) importances/coefficients.
    Includes feature scaling for Lasso to prevent convergence warnings.
    """

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        # 1. Scale data temporarily to guarantee Lasso converges without warnings
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 2. Train support models (trees use unscaled X, Lasso uses scaled X)
        forest = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
        ).fit(X, y)
        
        booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
        
        lasso = Lasso(alpha=0.01, max_iter=20000, random_state=self.random_state).fit(X_scaled, y)

        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean())
            + (np.abs(lasso.coef_) > 1e-8)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        return self.support_


_REGRESSORS = {
    "dummy": DummyRegressor,
    "decision_tree": DecisionTreeRegressor,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestRegressor,
    "adaboost": adaboost_regressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}