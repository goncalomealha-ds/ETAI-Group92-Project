"""
error_analysis.py - Error analysis by customer profile using saved models in models/.
"""

import os
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data import load_datasets
from src.preparation import DataPreparation
from src.preprocessing import split_features_target


def summarize_group(df: pd.DataFrame, col: str, is_clf: bool) -> pd.DataFrame:
    """Aggregate error metrics by customer segment column."""
    if col not in df.columns:
        return pd.DataFrame()

    if is_clf:
        return (
            df.groupby(col, observed=False, dropna=False)
            .agg(
                n=("error", "count"),
                pos_rate=("y_true", "mean"),
                error_rate=("error", "mean"),
                fp_rate=("fp", "mean"),
                fn_rate=("fn", "mean"),
                mean_prob=("y_prob", "mean"),
            )
            .reset_index()
            .sort_values("error_rate", ascending=False)
        )

    return (
        df.groupby(col, observed=False, dropna=False)
        .agg(
            n=("abs_err", "count"),
            y_mean=("y_true", "mean"),
            pred_mean=("y_pred", "mean"),
            mae=("abs_err", "mean"),
            rmse=("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
        )
        .reset_index()
        .sort_values("rmse", ascending=False)
    )


def main():
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    seed = int(config.get("random_state", 42))
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    output_cfg = config.get("output", {})
    out_dir = Path(output_cfg.get("results_dir", "results")) / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf_model = joblib.load(output_cfg.get("clf_model_path", "models/clf_model.joblib"))
    reg_model = joblib.load(output_cfg.get("reg_model_path", "models/reg_model.joblib"))

    # Load and prepare training data
    df_train_raw, _ = load_datasets(config)
    df_train = DataPreparation(config).fit_transform(df_train_raw)

    prep_cfg = config["preparation"]
    date_col = prep_cfg.get("date_column", "purchase_date")
    if date_col in df_train.columns:
        df_train = df_train.sort_values(by=date_col).reset_index(drop=True)

    X_clf, y_clf, _ = split_features_target(df_train, prep_cfg, prep_cfg["target_classification"])
    X_reg, y_reg, _ = split_features_target(df_train, prep_cfg, prep_cfg["target_regression"])

    # Classification errors
    threshold = 0.50
    y_true_clf = np.asarray(y_clf, dtype=int)
    y_prob = (
        clf_model.predict_proba(X_clf)[:, 1]
        if hasattr(clf_model, "predict_proba")
        else np.asarray(clf_model.predict(X_clf), dtype=float)
    )
    y_pred_clf = (y_prob >= threshold).astype(int)

    df_clf = df_train.assign(
        y_true=y_true_clf,
        y_prob=y_prob,
        y_pred=y_pred_clf,
        error=(y_true_clf != y_pred_clf).astype(int),
        fp=((y_true_clf == 0) & (y_pred_clf == 1)).astype(int),
        fn=((y_true_clf == 1) & (y_pred_clf == 0)).astype(int),
    )

    # Regression errors (repeat buyers only)
    repeat_mask = y_true_clf == 1
    y_true_reg = np.asarray(y_reg.loc[repeat_mask], dtype=float)
    y_pred_reg = np.clip(np.asarray(reg_model.predict(X_reg.loc[repeat_mask]), dtype=float), 0.0, None)

    df_reg = df_train.loc[repeat_mask].assign(
        y_true=y_true_reg,
        y_pred=y_pred_reg,
        abs_err=np.abs(y_true_reg - y_pred_reg),
        sq_err=(y_true_reg - y_pred_reg) ** 2,
    )

    # Create quartile buckets for numeric features
    quartile_cols = ["spend_365d", "prior_std_purchase_value", "prior_mean_gap_days", "prior_total_spend"]
    for col in quartile_cols:
        if col in df_clf.columns:
            df_clf[f"{col}_q"] = pd.qcut(df_clf[col], q=4, duplicates="drop")
        if col in df_reg.columns:
            df_reg[f"{col}_q"] = pd.qcut(df_reg[col], q=4, duplicates="drop")

    clf_groups = [
        "is_cold_start_customer",
        "is_single_purchase_customer",
        "customer_maturity_stage",
        "commercial_region",
        "spend_365d_q",
        "prior_std_purchase_value_q",
        "prior_mean_gap_days_q",
    ]
    reg_groups = [
        "is_cold_start_customer",
        "is_single_purchase_customer",
        "customer_maturity_stage",
        "commercial_region",
        "spend_365d_q",
        "prior_std_purchase_value_q",
        "prior_total_spend_q",
    ]

    lines = [
        "=== ERROR ANALYSIS BY CUSTOMER PROFILE ===",
        f"Classification error rate (threshold={threshold:.2f}): {df_clf['error'].mean():.4f} "
        f"(FP={df_clf['fp'].mean():.4f}, FN={df_clf['fn'].mean():.4f})",
        f"Regression on repeat buyers (n={len(df_reg)}): "
        f"MAE={df_reg['abs_err'].mean():.2f}, RMSE={np.sqrt(df_reg['sq_err'].mean()):.2f}",
    ]

    for task, df_task, groups, is_clf in [
        ("Classification", df_clf, clf_groups, True),
        ("Regression", df_reg, reg_groups, False),
    ]:
        for col in groups:
            summary = summarize_group(df_task, col, is_clf)
            if not summary.empty:
                lines.append(f"\n[{task}] Error by {col}:")
                lines.append(summary.head(10).to_string(index=False))

    report = "\n".join(lines)
    print(report)
    summary_path = out_dir / "error_summary.txt"
    summary_path.write_text(report, encoding="utf-8")
    print(f"\nSaved error summary to: {summary_path}")


if __name__ == "__main__":
    main()