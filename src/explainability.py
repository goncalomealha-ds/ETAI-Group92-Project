"""
Explainability module using SHAP and LIME for both classification
(repeat_purchase_90d) and regression (spend_next_90d) pipelines.
"""

from datetime import datetime
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml
from lime.lime_tabular import LimeTabularExplainer

from src.data import load_datasets
from src.preparation import DataPreparation
from src.preprocessing import split_features_target


def _resolve_feature_names(pipeline, X: pd.DataFrame, n_features_out: int) -> list[str]:
    """Resolves feature names after preprocessing and optional feature selection steps."""
    raw_names = list(X.columns)

    if hasattr(pipeline, "steps") and len(pipeline.steps) > 1:
        transformer = pipeline[:-1]
        if hasattr(transformer, "get_feature_names_out"):
            try:
                names = list(transformer.get_feature_names_out(raw_names))
                if len(names) == n_features_out:
                    return names
            except Exception:
                pass

        # Fallback if a 'select' step exposes support_ mask
        if "select" in pipeline.named_steps and hasattr(pipeline.named_steps["select"], "support_"):
            mask = pipeline.named_steps["select"].support_
            if len(mask) == len(raw_names):
                selected = [name for name, kept in zip(raw_names, mask) if kept]
                if len(selected) == n_features_out:
                    return selected

    if len(raw_names) == n_features_out:
        return raw_names
    return [f"feature_{i}" for i in range(n_features_out)]


def _transform_for_estimator(pipeline, X: pd.DataFrame):
    """Applies all pipeline steps prior to the final estimator and returns (model, X_trans, feat_names)."""
    if hasattr(pipeline, "steps") and len(pipeline.steps) > 1:
        model = pipeline.steps[-1][1]
        X_trans = pipeline[:-1].transform(X)
    elif hasattr(pipeline, "steps"):
        model = pipeline.steps[-1][1]
        X_trans = X.to_numpy()
    else:
        model = pipeline
        X_trans = X.to_numpy()

    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    X_trans = np.asarray(X_trans, dtype=float)
    feat_names = _resolve_feature_names(pipeline, X, X_trans.shape[1])
    return model, X_trans, feat_names


def _extract_shap_matrix(shap_values_obj, task_type: str) -> np.ndarray:
    """Extracts a 2D (n_samples, n_features) SHAP value matrix for classification or regression."""
    vals = shap_values_obj.values if hasattr(shap_values_obj, "values") else np.asarray(shap_values_obj)

    if task_type == "classification":
        if vals.ndim == 3:
            # Binary classification: take positive class (index 1) if available
            idx = 1 if vals.shape[2] > 1 else 0
            return vals[:, :, idx]
        return vals

    # Regression
    if vals.ndim == 3:
        return vals[:, :, 0]
    return vals


def run_shap_explanation(
    pipeline,
    X: pd.DataFrame,
    output_dir: str,
    prefix: str,
    task_type: str = "classification",
    max_samples: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Computes SHAP values, saves summary plot and CSV ranking, and returns importance DataFrame."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if len(X) == 0:
        raise ValueError(f"Cannot run SHAP for '{prefix}': input DataFrame X is empty.")

    sample_n = min(len(X), max_samples)
    X_sample = X.sample(n=sample_n, random_state=random_state) if len(X) > sample_n else X

    model, X_trans, feat_names = _transform_for_estimator(pipeline, X_sample)

    try:
        explainer = shap.Explainer(model, X_trans, feature_names=feat_names)
        shap_exp = explainer(X_trans)
    except Exception:
        explainer = shap.TreeExplainer(model)
        shap_exp = explainer(X_trans)

    shap_matrix = _extract_shap_matrix(shap_exp, task_type=task_type)
    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)

    importance_df = (
        pd.DataFrame({
            "feature": feat_names,
            "mean_abs_shap": mean_abs_shap,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    csv_path = out_path / f"{prefix}_shap_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    plot_path = out_path / f"{prefix}_shap_summary.png"
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_trans, feature_names=feat_names, show=False)
    plt.title(f"SHAP Summary ({prefix} - {task_type})")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    return importance_df


def explain_single_row_lime(
    pipeline,
    X_background: pd.DataFrame,
    row_df: pd.DataFrame,
    task_type: str = "classification",
    num_features: int = 8,
    random_state: int = 42,
) -> list[tuple[str, float]]:
    """Explains a single row with LIME and returns list of (condition, contribution_weight)."""
    model, X_bg_trans, feat_names = _transform_for_estimator(pipeline, X_background)
    _, row_trans, _ = _transform_for_estimator(pipeline, row_df)

    if task_type == "classification":
        mode = "classification"
        predict_fn = lambda arr: model.predict_proba(arr)
    else:
        mode = "regression"
        predict_fn = lambda arr: model.predict(arr)

    explainer = LimeTabularExplainer(
        training_data=X_bg_trans,
        feature_names=feat_names,
        mode=mode,
        random_state=random_state,
    )

    exp = explainer.explain_instance(
        data_row=row_trans[0],
        predict_fn=predict_fn,
        num_features=num_features,
    )

    if task_type == "classification":
        label_idx = 1 if hasattr(model, "classes_") and len(model.classes_) > 1 else 0
        return exp.as_list(label=label_idx)
    return exp.as_list()


def run_lime_batch(
    pipeline,
    X_background: pd.DataFrame,
    X_instances: pd.DataFrame,
    output_dir: str,
    prefix: str,
    task_type: str = "classification",
    n_instances: int = 3,
    num_features: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Runs LIME on several sample rows and saves a combined CSV of local explanations."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if len(X_instances) == 0:
        return pd.DataFrame(columns=["instance_idx", "feature_rule", "weight"])

    n_to_explain = min(len(X_instances), n_instances)
    records = []

    for i in range(n_to_explain):
        row_df = X_instances.iloc[[i]]
        orig_idx = X_instances.index[i]
        weights = explain_single_row_lime(
            pipeline=pipeline,
            X_background=X_background,
            row_df=row_df,
            task_type=task_type,
            num_features=num_features,
            random_state=random_state,
        )
        for rule, weight in weights:
            records.append({
                "instance_position": i,
                "original_index": orig_idx,
                "feature_rule": rule,
                "weight": float(weight),
            })

    lime_df = pd.DataFrame(records)
    lime_df.to_csv(out_path / f"{prefix}_lime_explanations.csv", index=False)
    return lime_df


def run_all_explainability(
    config_path: str = "config.yaml",
    output_dir: str = "results/explainability",
    max_shap_samples: int = 200,
    n_lime_instances: int = 3,
    num_lime_features: int = 8,
):
    """Runs SHAP and LIME for both classification and regression models and saves outputs."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out_cfg = config.get("output", {})
    prep_cfg = config["preparation"]
    clf_model_path = out_cfg.get("clf_model_path", "models/clf_model.joblib")
    reg_model_path = out_cfg.get("reg_model_path", "models/reg_model.joblib")

    clf_pipeline = joblib.load(clf_model_path)
    reg_pipeline = joblib.load(reg_model_path)

    df_train_raw, _ = load_datasets(config)
    prep = DataPreparation(config)
    df_train_clean = prep.fit_transform(df_train_raw)

    date_col = prep_cfg.get("date_column", "purchase_date")
    if date_col in df_train_clean.columns:
        df_train_clean = df_train_clean.sort_values(by=date_col).reset_index(drop=True)

    target_clf = prep_cfg["target_classification"]
    target_reg = prep_cfg["target_regression"]

    X_clf, y_clf, _ = split_features_target(df_train_clean, prep_cfg, target_clf)
    X_reg_all, y_reg_all, _ = split_features_target(df_train_clean, prep_cfg, target_reg)

    repeat_mask = y_clf == 1
    X_reg = X_reg_all[repeat_mask]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random_state = config.get("tuning", {}).get("random_state", 42)

    report_lines = [
        f"Explainability Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        "",
        "[1. CLASSIFICATION - repeat_purchase_90d]",
    ]

    clf_shap_df = run_shap_explanation(
        pipeline=clf_pipeline,
        X=X_clf,
        output_dir=str(out_dir),
        prefix="classification",
        task_type="classification",
        max_samples=max_shap_samples,
        random_state=random_state,
    )
    report_lines.append("Top 10 features by mean |SHAP| (classification):")
    report_lines.append(clf_shap_df.head(10).to_string(index=False))
    report_lines.append("")

    clf_lime_df = run_lime_batch(
        pipeline=clf_pipeline,
        X_background=X_clf,
        X_instances=X_clf,
        output_dir=str(out_dir),
        prefix="classification",
        task_type="classification",
        n_instances=n_lime_instances,
        num_features=num_lime_features,
        random_state=random_state,
    )
    if not clf_lime_df.empty:
        report_lines.append("Sample LIME local weights (classification):")
        report_lines.append(clf_lime_df.to_string(index=False))
        report_lines.append("")

    report_lines.append("[2. REGRESSION - spend_next_90d (repeat buyers)]")
    if len(X_reg) > 0:
        reg_shap_df = run_shap_explanation(
            pipeline=reg_pipeline,
            X=X_reg,
            output_dir=str(out_dir),
            prefix="regression",
            task_type="regression",
            max_samples=max_shap_samples,
            random_state=random_state,
        )
        report_lines.append("Top 10 features by mean |SHAP| (regression):")
        report_lines.append(reg_shap_df.head(10).to_string(index=False))
        report_lines.append("")

        reg_lime_df = run_lime_batch(
            pipeline=reg_pipeline,
            X_background=X_reg,
            X_instances=X_reg,
            output_dir=str(out_dir),
            prefix="regression",
            task_type="regression",
            n_instances=n_lime_instances,
            num_features=num_lime_features,
            random_state=random_state,
        )
        if not reg_lime_df.empty:
            report_lines.append("Sample LIME local weights (regression):")
            report_lines.append(reg_lime_df.to_string(index=False))
            report_lines.append("")
    else:
        report_lines.append("Skipped regression explainability: no repeat buyers found.")

    report_path = out_dir / "explainability_summary.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Explainability artifacts saved to: {out_dir}")
    return report_path


if __name__ == "__main__":
    run_all_explainability()