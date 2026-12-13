"""
Evaluation module supporting both classification and regression pipelines,
including cross-validation metrics and out-of-fold report generation.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score, fbeta_score, get_scorer, make_scorer
)
from sklearn.model_selection import cross_validate


def evaluate_classification_split(y_train, y_train_pred, y_test, y_pred) -> str:
    """Prints and returns train/test accuracy gap and test classification report."""
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_pred)
    gap = train_accuracy - test_accuracy

    lines = [
        f"Train accuracy: {train_accuracy:.3f}",
        f"Test accuracy:  {test_accuracy:.3f}",
        f"Gap (train - test): {gap:+.3f}",
        "",
        "Classification report (test set):",
        classification_report(y_test, y_pred, zero_division=0)
    ]
    return "\n".join(lines)


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report of out-of-fold classification predictions (ignoring unvalidated initial NaNs)."""
    # If oof_proba is 2D (probabilities for each class), take class 1 probability
    if isinstance(oof_proba, np.ndarray) and oof_proba.ndim > 1:
        oof_proba = oof_proba[:, 1]
        
    valid_mask = ~np.isnan(oof_proba)
    y_true_valid = np.array(y_true)[valid_mask]
    oof_proba_valid = oof_proba[valid_mask]
    
    y_pred = (oof_proba_valid >= threshold).astype(int)
    cm = pd.DataFrame(
        confusion_matrix(y_true_valid, y_pred),
        index=["true 0", "true 1"],
        columns=["predicted 0", "predicted 1"]
    )
    return (
        f"Out-of-fold classification predictions (threshold {threshold}, evaluated on {len(y_true_valid)}/{len(y_true)} samples):\n\n"
        f"{cm.to_string()}\n\n{classification_report(y_true_valid, y_pred, zero_division=0)}"
    )


def oof_regression_report(y_true, oof_preds) -> str:
    """Performance summary for out-of-fold regression predictions (spend_next_90d, ignoring unvalidated initial NaNs)."""
    valid_mask = ~np.isnan(oof_preds)
    y_true_valid = np.array(y_true)[valid_mask]
    oof_preds_valid = oof_preds[valid_mask]

    rmse = np.sqrt(mean_squared_error(y_true_valid, oof_preds_valid))
    mae = mean_absolute_error(y_true_valid, oof_preds_valid)
    r2 = r2_score(y_true_valid, oof_preds_valid)
    
    lines = [
        f"Out-of-fold regression performance (evaluated on {len(y_true_valid)}/{len(y_true)} samples):",
        f"  - RMSE: {rmse:.4f}",
        f"  - MAE:  {mae:.4f}",
        f"  - R2:   {r2:.4f}"
    ]
    return "\n".join(lines)


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, task_type: str = "classification", n_jobs: int = 1):
    """
    Fits a fresh copy of pipeline on each fold and scores it. 
    Supports both classification (returns oof probabilities) and regression (returns oof predictions).
    Initializes OOF results with NaNs to properly handle time-series splits.
    """
    scores = cross_validate(
        pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
        return_estimator=True, return_indices=True, n_jobs=n_jobs
    )
    
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    # Initialize with NaNs to cleanly support TimeSeriesSplit unvalidated periods
    if task_type == "classification":
        oof_results = np.full((len(X), 2), np.nan)
        for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
            X_val_fold = X.iloc[val_idx]
            oof_results[val_idx] = model.predict_proba(X_val_fold)
    else:
        oof_results = np.full(len(X), np.nan)
        for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
            X_val_fold = X.iloc[val_idx]
            oof_results[val_idx] = model.predict(X_val_fold)
            
    return fold_scores, oof_results


def build_scorers(metrics: list) -> dict:
    """Builds dict of scorers for scikit-learn metrics, including custom fbeta."""
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers