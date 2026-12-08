# Imports
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted

# Import the processor builder from preprocessing 
from src.preprocessing import build_preprocessor

def adaboost(max_depth: int = 1, **params):
    """Build an AdaBoost classifier using shallow decision trees as weak learners."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(
    n_estimators: int = 100,
    max_depth: int = 1,
    n_components: int = 10,
    density="auto",
    random_state=None,
    n_jobs=None,
    **tree_params,
):
    """
    Build a bagged ensemble of oblique trees where each tree splits on sparse
    random linear combinations of features rather than single axis-aligned features.
    """
    tree_params.setdefault("max_features", "sqrt")
    # Project features into random linear combinations before fitting the base tree
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(
        estimator=oblique_tree,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )


# Registry mapping config model names to estimator constructors
_MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    """Build the model named by `model_config["type"]` with `model_config["params"]`."""
    model_type = model_config["type"]
    # Copy params so downstream mutations do not alter the loaded config dictionary
    params = dict(model_config.get("params") or {})

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")

    return _MODELS[model_type](**params)


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training
    rows only: a random forest and gradient boosting vote for features with above-average
    importance, an L1-penalised logistic regression for features it doesn't shrink to zero.
    """

    votes_: np.ndarray
    support_: np.ndarray

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    # Keep sklearn's public fit(X, y) signature
    def fit(self, X, y):
        # Fit three diverse base estimators solely on training fold data to avoid leakage
        forest = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=self.random_state,
            n_jobs=-1,
        )
        booster = GradientBoostingClassifier(random_state=self.random_state)
        lasso = LogisticRegression(
            l1_ratio=1.0,
            C=0.01,
            solver="liblinear",
            random_state=self.random_state,
        )
        forest.fit(X, y)
        booster.fit(X, y)
        lasso.fit(X, y)

        # Aggregate binary votes across tree importances and non-zero L1 coefficients
        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (np.abs(lasso.coef_[0]) > 1e-8).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        # Ensure fit() has been called before returning the boolean feature mask
        check_is_fitted(self, "support_")
        return self.support_


def build_classification_pipeline(
    preprocessing_config: dict,
    model_config: dict,
    selection_config: dict | None = None,
    memory=None,
) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, feature selection
    (if `selection_config["enabled"]`) and model as one Pipeline, so every learned step is
    re-fit on the training part of each fold.
    """
    steps = []

    # 1. Add preprocessing step
    preprocessor = build_preprocessor(preprocessing_config)
    steps.append(("preprocessor", preprocessor))

    # 2. Optionally add voting-based feature selection after preprocessing
    if selection_config and selection_config.get("enabled", False):
        nested_params = selection_config.get("params") or {}
        min_votes = selection_config.get("min_votes", nested_params.get("min_votes", 2))
        random_state = selection_config.get("random_state", nested_params.get("random_state", None))
        selector = VoteSelector(min_votes=min_votes, random_state=random_state)
        steps.append(("select", selector))

    # 3. Add final classification estimator
    model = build_model(model_config)
    steps.append(("model", model))

    return Pipeline(steps, memory=memory)