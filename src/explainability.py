from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import yaml
from lime.lime_tabular import LimeTabularExplainer

from src.data import load_datasets
from src.preparation import DataPreparation
from src.preprocessing import split_features_target


def get_names(pipeline, X: pd.DataFrame) -> list[str]:
    """Extract post-preprocessing feature names if available, falling back to raw column names."""
    try:
        # Exclude the final estimator step so names match transformed feature columns
        return list(pipeline[:-1].get_feature_names_out(X.columns))
    except Exception:
        return list(X.columns)


def transform_X(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Transform a feature DataFrame through all pipeline steps prior to the final model."""
    arr = pipeline[:-1].transform(X)
    # Convert sparse matrices (e.g., from one-hot encoding) to dense arrays for SHAP/LIME
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return np.asarray(arr, dtype=float)


def top_shap(pipeline, X: pd.DataFrame, is_clf: bool, n_samples: int = 200, seed: int = 42) -> pd.DataFrame:
    """Compute global feature importance as mean |SHAP| and return the top 10 features."""
    # Subsample rows to keep SHAP runtime practical while preserving reproducibility
    X_sub = X.sample(min(len(X), n_samples), random_state=seed)
    X_trans = transform_X(pipeline, X_sub)
    names = get_names(pipeline, X_sub)
    model = pipeline.steps[-1][1]

    # Wrap model output to return positive-class probabilities for classification or 1D spend for regression
    fn = (lambda a: model.predict_proba(a)[:, 1]) if is_clf else (lambda a: np.asarray(model.predict(a)).ravel())
    values = shap.Explainer(fn, X_trans[: min(len(X_trans), 100)])(X_trans).values

    # Select class-1 slice if SHAP returns multi-class outputs
    if values.ndim == 3:
        values = values[:, :, 1 if is_clf and values.shape[2] > 1 else 0]

    return (
        pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )


def explain_single_row_lime(
    pipeline,
    X_bg: pd.DataFrame,
    row_df: pd.DataFrame,
    task_type: str = "classification",
    num_features: int = 8,
    random_state: int = 42,
) -> list[tuple[str, float]]:
    """Generate local LIME feature weights for a single observation using a background dataset."""
    X_bg_trans = transform_X(pipeline, X_bg)
    row_trans = transform_X(pipeline, row_df)[0]
    names = get_names(pipeline, X_bg)
    model = pipeline.steps[-1][1]

    is_clf = task_type == "classification"
    explainer = LimeTabularExplainer(
        X_bg_trans,
        feature_names=names,
        mode="classification" if is_clf else "regression",
        random_state=random_state,
    )
    exp = explainer.explain_instance(
        row_trans,
        model.predict_proba if is_clf else model.predict,
        num_features=num_features,
    )

    if is_clf:
        # Use positive class (index 1) when binary/multi-class probabilities are available
        label_idx = 1 if hasattr(model, "classes_") and len(model.classes_) > 1 else 0
        return exp.as_list(label=label_idx)
    return exp.as_list()


def sample_lime(
    pipeline,
    X_bg: pd.DataFrame,
    task_type: str = "classification",
    n_rows: int = 3,
    num_features: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample observations from X_bg and collect local LIME rules and weights into a DataFrame."""
    if len(X_bg) == 0:
        return pd.DataFrame(columns=["instance_position", "original_index", "feature_rule", "weight"])

    # Randomly sample rows with a fixed seed to inspect diverse customer profiles reproducibly
    X_sampled = X_bg.sample(n=min(len(X_bg), n_rows), random_state=seed)
    rows = []
    for pos, (orig_idx, _) in enumerate(X_sampled.iterrows()):
        pairs = explain_single_row_lime(
            pipeline=pipeline,
            X_bg=X_bg,
            row_df=X_sampled.iloc[[pos]],
            task_type=task_type,
            num_features=num_features,
            random_state=seed,
        )
        for rule, weight in pairs:
            rows.append({
                "instance_position": pos,
                "original_index": orig_idx,
                "feature_rule": rule,
                "weight": float(weight),
            })

    return pd.DataFrame(rows)


def main(config_path: str = "config.yaml", out_dir: str = "results/explainability"):
    """Load saved models and prepared data, compute SHAP and LIME summaries, and write the report."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_cfg = cfg.get("output", {})
    prep_cfg = cfg["preparation"]
    seed = cfg.get("tuning", {}).get("random_state", 42)

    # Load fitted two-stage pipelines produced by main.py
    clf_pipe = joblib.load(out_cfg.get("clf_model_path", "models/clf_model.joblib"))
    reg_pipe = joblib.load(out_cfg.get("reg_model_path", "models/reg_model.joblib"))

    # Load raw datasets and apply the same preparation and chronological ordering used in training
    df_raw, _ = load_datasets(cfg)
    df = DataPreparation(cfg).fit_transform(df_raw)
    date_col = prep_cfg.get("date_column", "purchase_date")
    if date_col in df.columns:
        df = df.sort_values(by=date_col).reset_index(drop=True)

    # Split features/targets per stage; regression background is restricted to repeat buyers
    X_clf, y_clf, _ = split_features_target(df, prep_cfg, prep_cfg["target_classification"])
    X_reg_all, _, _ = split_features_target(df, prep_cfg, prep_cfg["target_regression"])
    X_reg = X_reg_all[y_clf == 1]

    lines = [
        f"Explainability Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        "",
        "[1. CLASSIFICATION - repeat_purchase_90d]",
        "Top 10 features by mean |SHAP| (classification):",
        top_shap(clf_pipe, X_clf, is_clf=True, seed=seed).to_string(index=False),
        "",
        "Sample LIME local weights (classification):",
        sample_lime(clf_pipe, X_clf, task_type="classification", seed=seed).to_string(index=False),
        "",
        "[2. REGRESSION - spend_next_90d (repeat buyers)]",
        "Top 10 features by mean |SHAP| (regression):",
        top_shap(reg_pipe, X_reg, is_clf=False, seed=seed).to_string(index=False),
        "",
        "Sample LIME local weights (regression):",
        sample_lime(reg_pipe, X_reg, task_type="regression", seed=seed).to_string(index=False),
        "",
    ]

    # Save text summary to the configured explainability output directory
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "explainability_summary.txt"
    summary_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {summary_file}")


if __name__ == "__main__":
    main()