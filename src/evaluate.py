"""
Evaluation module supporting both classification and regression pipelines,
including cross-validation metrics and out-of-fold report generation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    get_scorer,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    recall_score,
    root_mean_squared_error,
    f1_score,
    precision_score
)
from sklearn.model_selection import cross_validate


def evaluate_classification_split(y_train, y_train_pred, y_test, y_pred) -> str:
    """Print and return train/test accuracy gap and test classification report."""
    # Compute train and test accuracy to inspect potential overfitting
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_pred)
    gap = train_accuracy - test_accuracy

    lines = [
        f"Train accuracy: {train_accuracy:.3f}",
        f"Test accuracy:  {test_accuracy:.3f}",
        f"Gap (train - test): {gap:+.3f}",
        "",
        "Classification report (test set):",
        classification_report(y_test, y_pred, zero_division=0),
    ]
    return "\n".join(lines)


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Format per-fold scores along with mean, standard deviation, and average gap."""
    lines = [
        f"{title} ({len(fold_scores)} folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        # Summarize distribution across folds for every configured metric
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """
    Build confusion matrix and classification report from out-of-fold probabilities,
    excluding unvalidated initial rows (NaNs) produced by time-series splits.
    """
    # Extract positive-class probability when 2D class probabilities are provided
    if isinstance(oof_proba, np.ndarray) and oof_proba.ndim > 1:
        oof_proba = oof_proba[:, 1]

    # Mask out rows that never appeared in a validation fold
    valid_mask = ~np.isnan(oof_proba)
    y_true_valid = np.array(y_true)[valid_mask]
    oof_proba_valid = oof_proba[valid_mask]

    y_pred = (oof_proba_valid >= threshold).astype(int)
    cm = pd.DataFrame(
        confusion_matrix(y_true_valid, y_pred),
        index=["true 0", "true 1"],
        columns=["predicted 0", "predicted 1"],
    )
    return (
        f"Out-of-fold classification predictions (threshold {threshold}, evaluated on {len(y_true_valid)}/{len(y_true)} samples):\n\n"
        f"{cm.to_string()}\n\n{classification_report(y_true_valid, y_pred, zero_division=0)}"
    )


def oof_regression_report(y_true, oof_preds) -> str:
    """
    Compute out-of-fold regression metrics (RMSE, MAE, R2) for spend_next_90d,
    ignoring unvalidated initial rows (NaNs).
    """
    # Filter only observations that received an out-of-fold prediction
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
        f"  - R2:   {r2:.4f}",
    ]
    return "\n".join(lines)


def cross_validate_pipeline(
    pipeline,
    X,
    y,
    cv,
    scorers: dict,
    selection_metric: str,
    task_type: str = "classification",
    n_jobs: int = 1,
):
    """
    Fit a fresh clone of the pipeline on each fold and collect fold scores and
    out-of-fold predictions. Initializes OOF arrays with NaNs to support
    TimeSeriesSplit where early rows are never part of a validation fold.
    """
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scorers,
        return_train_score=True,
        return_estimator=True,
        return_indices=True,
        n_jobs=n_jobs,
    )

    # Assemble per-fold train/validation scores and overfitting gap for the selection metric
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]

    # Copy all evaluated test-fold metrics into the summary table
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    # Populate out-of-fold predictions using each fold's fitted estimator and validation indices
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
    """Build a dictionary of scikit-learn scorers, supporting custom `fbeta_<beta>` names."""
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            # Parse beta weight directly from metric names like "fbeta_2"
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


def train_classification_report(pipeline, X_train, y_train, threshold: float = 0.50) -> str:
    """Evaluate a fitted classification pipeline on the training set."""
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X_train)[:, 1]
    else:
        proba = pipeline.predict(X_train)

    preds = (proba >= threshold).astype(int)
    f1 = f1_score(y_train, preds, zero_division=0)
    acc = accuracy_score(y_train, preds)
    err = 1.0 - acc
    prec = precision_score(y_train, preds, zero_division=0)
    rec = recall_score(y_train, preds, zero_division=0)

    try:
        auc = roc_auc_score(y_train, proba)
        auc_str = f"{auc:.4f}"
    except ValueError:
        auc_str = "N/A"

    return (
        f"Training set classification metrics (threshold={threshold:.2f}):\n"
        f"  f1:        {f1:.4f}\n"
        f"  roc_auc:   {auc_str}\n"
        f"  accuracy:  {acc:.4f} (error rate: {err:.4f})\n"
        f"  precision: {prec:.4f}\n"
        f"  recall:    {rec:.4f}"
    )


def train_regression_report(pipeline, X_train, y_train) -> str:
    """Evaluate a fitted regression pipeline on the training set."""
    preds = np.clip(pipeline.predict(X_train), 0.0, None)
    rmse = root_mean_squared_error(y_train, preds)
    mae = mean_absolute_error(y_train, preds)
    r2 = r2_score(y_train, preds)

    return (
        "Training set regression metrics:\n"
        f"  rmse: {rmse:.4f}\n"
        f"  mae:  {mae:.4f}\n"
        f"  r2:   {r2:.4f}"
    )