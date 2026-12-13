"""
main.py - Pipeline execution entry point for both Classification and Regression with Tuning & Feature Selection.
"""

from datetime import datetime
import os
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
import yaml

from src.classification import build_classification_pipeline as build_clf_pipeline
from src.data import load_datasets
from src.evaluate import (
    build_scorers,
    cross_validate_pipeline,
    cv_report,
    oof_classification_report,
    oof_regression_report,
    train_classification_report,
    train_regression_report,
)
from src.explainability import explain_global, explain_rows
from src.preparation import DataPreparation
from src.preprocessing import split_features_target
from src.regression import build_regression_pipeline as build_reg_pipeline
from src.results import (
    build_score_row,
    generate_test_submission,
    save_run,
    save_scores,
    summarize_runs,
)
from src.tuning import nested_cross_validate, tuning_report, tune_pipeline


def main():
    """Run end-to-end data preparation, CV/tuning, model saving, submission export, and run summaries."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Load project configuration from YAML
    config_path = Path("config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tuning_config = config.get("classification_tuning", {"enabled": False})
    reg_tuning_config = config.get("regression_tuning", tuning_config)
    cv_config = config.get("cross_validation", {"strategy": "timeseries", "n_splits": 5})

    # Seed Python, NumPy, and environment hash seed up front for reproducibility
    random_state = int(
        config.get("random_state")
        if config.get("random_state") is not None
        else tuning_config.get("random_state", cv_config.get("random_state", 42))
    )
    os.environ["PYTHONHASHSEED"] = str(random_state)
    random.seed(random_state)
    np.random.seed(random_state)

    print("=== 1. LOADING DATASETS ===")
    df_train_raw, df_test_raw = load_datasets(config)
    print(f"Loaded raw train set: {df_train_raw.shape}")
    print(f"Loaded raw test set:  {df_test_raw.shape}")

    # 2. Fit shared business preparation on training data and transform both train and test sets
    print("\n=== 2. RUNNING DATA PREPARATION ===")
    prep = DataPreparation(config)
    df_train_clean = prep.fit_transform(df_train_raw)
    df_test_clean = prep.transform(df_test_raw)

    # Sort training data chronologically so time-series splits respect temporal ordering
    date_col = config.get("preparation", {}).get("date_column", "purchase_date")
    if date_col in df_train_clean.columns:
        df_train_clean = df_train_clean.sort_values(by=date_col).reset_index(drop=True)
        print(f"Train dataset sorted chronologically by '{date_col}'.")

    print(f"Prepared clean train set: {df_train_clean.shape}")
    print(f"Prepared clean test set:  {df_test_clean.shape}")

    prep_config = config["preprocessing"]
    prep_cfg = config["preparation"]
    output_cfg = config.get("output", {})
    results_dir = output_cfg.get("results_dir", "results")
    scoreboard_path = output_cfg.get("scoreboard", "results/runs.csv")

    # 3. Split feature matrices, task targets, and auxiliary metadata for both pipeline stages
    target_clf = prep_cfg["target_classification"]
    X_train_clf, y_train_clf, extras_train_clf = split_features_target(df_train_clean, prep_cfg, target_clf)
    X_test_clf, y_test_clf, extras_test_clf = split_features_target(df_test_clean, prep_cfg, target_clf)

    target_reg = prep_cfg["target_regression"]
    X_train_reg, y_train_reg, extras_train_reg = split_features_target(df_train_clean, prep_cfg, target_reg)
    X_test_reg, y_test_reg, extras_test_reg = split_features_target(df_test_clean, prep_cfg, target_reg)

    print(f"\nTraining features shape (X): {X_train_clf.shape}")
    print(f"Classification Target shape (y): {y_train_clf.shape}")
    print(f"Regression Target shape (y):     {y_train_reg.shape}")

    # 4. Configure outer/inner cross-validation splitters, tuning options, and feature selection defaults
    cv_strategy = str(cv_config.get("strategy", "timeseries")).lower()
    n_splits = int(cv_config.get("n_splits", 5))
    cv_seed = int(cv_config.get("random_state", random_state))

    if cv_strategy in {"timeseries", "tscv", "time_series"}:
        cv_splitter = TimeSeriesSplit(n_splits=n_splits)
        cv_strategy_label = "TimeSeriesSplit"
    elif cv_strategy in {"kfold", "k_fold"}:
        cv_splitter = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        cv_strategy_label = "KFold"
    elif cv_strategy in {"stratified_kfold", "stratified"}:
        cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        cv_strategy_label = "StratifiedKFold"
    else:
        raise ValueError(f"Unsupported cross-validation strategy: '{cv_strategy}'")

    tuning_enabled = bool(tuning_config.get("enabled", False))
    n_trials = int(tuning_config.get("n_trials", 20))
    tuning_seed = int(tuning_config.get("random_state", random_state))
    tuning_n_jobs = int(tuning_config.get("n_jobs", -1))
    tuning_splits = int(tuning_config.get("n_splits", n_splits))
    search_spaces = tuning_config.get("search_spaces", {})

    # Reuse outer splitter when inner CV matches split count and seed; otherwise build a dedicated splitter
    if tuning_splits == n_splits and tuning_seed == cv_seed:
        inner_cv = cv_splitter
    elif cv_strategy in {"timeseries", "tscv", "time_series"}:
        inner_cv = TimeSeriesSplit(n_splits=tuning_splits)
    elif cv_strategy in {"stratified_kfold", "stratified"}:
        inner_cv = StratifiedKFold(n_splits=tuning_splits, shuffle=True, random_state=tuning_seed)
    else:
        inner_cv = KFold(n_splits=tuning_splits, shuffle=True, random_state=tuning_seed)

    # Global feature selection config acts as fallback when task-specific selection settings are omitted
    global_fs_config = config.get("feature_selection", {"enabled": False})

    # ==========================================
    # TASK 1: CLASSIFICATION (`repeat_purchase_90d`)
    # ==========================================
    print("\n=== 3. TRAINING & EVALUATING CLASSIFICATION TASK ===")
    clf_config = config.get("classification", {})
    clf_model_cfg = clf_config.get("model", {"type": "logistic_regression", "params": {}})
    clf_sel_cfg = {**global_fs_config, **(clf_config.get("selection") or {})}
    if clf_sel_cfg.get("random_state") is None:
        clf_sel_cfg["random_state"] = random_state

    clf_pipeline = build_clf_pipeline(
        preprocessing_config=prep_config,
        model_config=clf_model_cfg,
        selection_config=clf_sel_cfg,
    )

    clf_metrics = ["roc_auc", "accuracy", "f1", "precision", "recall"]
    clf_scorers = build_scorers(clf_metrics)
    selection_metric_clf = "f1"

    model_type_clf = clf_model_cfg.get("type", "logistic_regression")
    search_space_clf = search_spaces.get(model_type_clf, {}) if tuning_enabled else {}
    clf_tuned_active = bool(tuning_enabled and search_space_clf)
    clf_study = None

    if clf_tuned_active:
        # Use nested CV for an honest out-of-fold estimate, then tune once on full training data
        print(f"Running Optuna tuning for classification model ({model_type_clf}) with {n_trials} trials...")
        clf_fold_scores, clf_oof_preds = nested_cross_validate(
            pipeline=clf_pipeline,
            X=X_train_clf,
            y=y_train_clf,
            outer_cv=cv_splitter,
            inner_cv=inner_cv,
            scorers=clf_scorers,
            selection_metric=selection_metric_clf,
            search_space=search_space_clf,
            n_trials=n_trials,
            random_state=tuning_seed,
            n_jobs=tuning_n_jobs,
            task_type="classification",
        )
        final_clf_pipeline, clf_study = tune_pipeline(
            clf_pipeline,
            X_train_clf,
            y_train_clf,
            inner_cv,
            clf_scorers[selection_metric_clf],
            search_space_clf,
            n_trials,
            tuning_seed,
            n_jobs=tuning_n_jobs,
        )
        clf_cv_text = tuning_report(clf_study, clf_fold_scores, selection_metric_clf)
    else:
        print("Running standard cross-validation (tuning disabled or no search space)...")
        clf_fold_scores, clf_oof_preds = cross_validate_pipeline(
            pipeline=clf_pipeline,
            X=X_train_clf,
            y=y_train_clf,
            cv=cv_splitter,
            scorers=clf_scorers,
            selection_metric=selection_metric_clf,
            task_type="classification",
            n_jobs=tuning_n_jobs,
        )
        clf_cv_text = cv_report(clf_fold_scores, clf_metrics, selection_metric_clf, "Classification CV Report")
        final_clf_pipeline = clf_pipeline

    clf_oof_text = oof_classification_report(y_train_clf, clf_oof_preds)
    print("\n" + clf_cv_text)
    print("\n" + clf_oof_text)

    # Record classification CV/tuning summary in the experiment scoreboard
    clf_score_row = build_score_row(
        run_id=run_id,
        task="classification",
        target=target_clf,
        model_cfg=clf_model_cfg,
        sel_cfg=clf_sel_cfg,
        prep_config=prep_config,
        cv_strategy=cv_strategy_label,
        selection_metric=selection_metric_clf,
        fold_scores=clf_fold_scores,
        tuned=clf_tuned_active,
        study=clf_study,
        threshold=0.50,
    )
    save_scores(scoreboard_path, clf_score_row)
    print(f"Saved classification scores to '{scoreboard_path}'.")

    # Fit final classification pipeline on all training rows before serializing and saving run details
    print("Fitting final classification model on full training set...")
    final_clf_pipeline.fit(X_train_clf, y_train_clf)

    clf_train_text = train_classification_report(final_clf_pipeline, X_train_clf, y_train_clf, threshold=0.50)
    print("\n" + clf_train_text)

    # Clear pipeline cache reference before serializing to disk
    clf_model_path = output_cfg.get("clf_model_path", "models/clf_model.joblib")
    os.makedirs(os.path.dirname(clf_model_path) or ".", exist_ok=True)
    if hasattr(final_clf_pipeline, "set_params"):
        try:
            final_clf_pipeline.set_params(memory=None)
        except ValueError:
            pass
    joblib.dump(final_clf_pipeline, clf_model_path)

    clf_report_text = f"{clf_cv_text}\n\n{clf_oof_text}\n\n{clf_train_text}"

    test_preds_clf_prob = (
        final_clf_pipeline.predict_proba(X_test_clf)[:, 1]
        if hasattr(final_clf_pipeline, "predict_proba")
        else final_clf_pipeline.predict(X_test_clf)
    )

    # Convert predicted probabilities into binary repeat-purchase decisions at 0.50
    test_preds_clf_binary = (test_preds_clf_prob >= 0.50).astype(int)
    print("Test classification predictions generated using threshold: 0.50")

    # ==========================================
    # TASK 2: REGRESSION (`spend_next_90d`)
    # ==========================================
    print("\n=== 4. TRAINING & EVALUATING REGRESSION TASK ===")
    reg_config = config.get("regression", {})
    reg_model_cfg = reg_config.get("model", {"type": "xboost", "params": {}})
    reg_sel_cfg = {**global_fs_config, **(reg_config.get("selection") or {})}
    if reg_sel_cfg.get("random_state") is None:
        reg_sel_cfg["random_state"] = random_state

    reg_pipeline = build_reg_pipeline(
        preprocessing_config=prep_config,
        model_config=reg_model_cfg,
        selection_config=reg_sel_cfg,
    )

    # Train stage-2 regression exclusively on repeat buyers (`repeat_purchase_90d == 1`)
    repeat_mask = y_train_clf == 1
    X_train_reg_filtered = X_train_reg[repeat_mask]
    y_train_reg_filtered = y_train_reg[repeat_mask]

    print(f"Training regression model on {sum(repeat_mask)} repeat buyers (filtered from {len(y_train_clf)} total).")

    if len(y_train_reg_filtered) > 0:
        reg_metrics = ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"]
        reg_scorers = build_scorers(reg_metrics)
        selection_metric_reg = "neg_root_mean_squared_error"

        reg_tuning_enabled = bool(reg_tuning_config.get("enabled", False))
        reg_n_trials = int(reg_tuning_config.get("n_trials", 20))
        reg_tuning_seed = int(reg_tuning_config.get("random_state", random_state))
        reg_tuning_n_jobs = int(reg_tuning_config.get("n_jobs", -1))
        reg_search_spaces = reg_tuning_config.get("search_spaces", {})

        model_type_reg = reg_model_cfg.get("type", "hist_gradient_boosting")
        search_space_reg = reg_search_spaces.get(model_type_reg, {}) if reg_tuning_enabled else {}
        reg_tuned_active = bool(reg_tuning_enabled and search_space_reg)
        reg_study = None

        if reg_tuned_active:
            print(f"Running Optuna tuning for regression model ({model_type_reg}) with {reg_n_trials} trials...")
            reg_fold_scores, reg_oof_preds = nested_cross_validate(
                pipeline=reg_pipeline,
                X=X_train_reg_filtered,
                y=y_train_reg_filtered,
                outer_cv=cv_splitter,
                inner_cv=inner_cv,
                scorers=reg_scorers,
                selection_metric=selection_metric_reg,
                search_space=search_space_reg,
                n_trials=reg_n_trials,
                random_state=reg_tuning_seed,
                n_jobs=reg_tuning_n_jobs,
                task_type="regression",
            )
            final_reg_pipeline, reg_study = tune_pipeline(
                reg_pipeline,
                X_train_reg_filtered,
                y_train_reg_filtered,
                inner_cv,
                reg_scorers[selection_metric_reg],
                search_space_reg,
                reg_n_trials,
                reg_tuning_seed,
                n_jobs=reg_tuning_n_jobs,
            )
            reg_cv_text = tuning_report(reg_study, reg_fold_scores, selection_metric_reg)
        else:
            print("Running standard cross-validation for regression...")
            reg_fold_scores, reg_oof_preds = cross_validate_pipeline(
                pipeline=reg_pipeline,
                X=X_train_reg_filtered,
                y=y_train_reg_filtered,
                cv=cv_splitter,
                scorers=reg_scorers,
                selection_metric=selection_metric_reg,
                task_type="regression",
                n_jobs=reg_tuning_n_jobs,
            )
            reg_cv_text = cv_report(reg_fold_scores, reg_metrics, selection_metric_reg, "Regression CV Report")
            final_reg_pipeline = reg_pipeline

        reg_oof_text = oof_regression_report(y_train_reg_filtered, reg_oof_preds)
        print("\n" + reg_cv_text)
        print("\n" + reg_oof_text)

        # Record regression CV/tuning summary in the experiment scoreboard
        reg_score_row = build_score_row(
            run_id=run_id,
            task="regression",
            target=target_reg,
            model_cfg=reg_model_cfg,
            sel_cfg=reg_sel_cfg,
            prep_config=prep_config,
            cv_strategy=cv_strategy_label,
            selection_metric=selection_metric_reg,
            fold_scores=reg_fold_scores,
            tuned=reg_tuned_active,
            study=reg_study,
            threshold=None,
        )
        save_scores(scoreboard_path, reg_score_row)
        print(f"Saved regression scores to '{scoreboard_path}'.")

        # Fit final regression pipeline on repeat buyers before saving artifacts
        print("Fitting final regression model on repeat buyers...")
        final_reg_pipeline.fit(X_train_reg_filtered, y_train_reg_filtered)

        reg_train_text = train_regression_report(final_reg_pipeline, X_train_reg_filtered, y_train_reg_filtered)
        print("\n" + reg_train_text)

        # Save fitted regression pipeline to disk
        reg_model_path = output_cfg.get("reg_model_path", "models/reg_model.joblib")
        os.makedirs(os.path.dirname(reg_model_path) or ".", exist_ok=True)
        if hasattr(final_reg_pipeline, "set_params"):
            try:
                final_reg_pipeline.set_params(memory=None)
            except ValueError:
                pass
        joblib.dump(final_reg_pipeline, reg_model_path)

        # Save regression report after fitting so selector attributes are available
        save_run(
            "results",
            config,
            f"{reg_cv_text}\n\n{reg_oof_text}\n\n{reg_train_text}",
            task_name="regression",
            pipeline=final_reg_pipeline,
            feature_names=X_train_reg_filtered.columns.tolist(),
        )

        # Clip negative spend predictions and gate by predicted repeat-buyer status
        raw_spend_preds = final_reg_pipeline.predict(X_test_reg)
        clipped_spend_preds = np.clip(raw_spend_preds, 0.0, None)
        test_preds_reg = clipped_spend_preds * test_preds_clf_binary
    else:
        print("Warning: No repeat buyers found in training data for regression!")
        test_preds_reg = np.zeros(len(X_test_reg))

    # ==========================================
    # 5. GENERATING TEST SUBMISSION
    # ==========================================
    print("\n=== 5. GENERATING TEST SUBMISSION ===")
    os.makedirs(results_dir, exist_ok=True)

    id_col = prep_cfg.get("id_column") or config.get("diagnostics", {}).get("id_column", "ID")
    test_ids = df_test_clean[id_col].values if id_col in df_test_clean.columns else range(len(X_test_clf))
    submission_path = output_cfg.get("submission_path", "results/sample_submission.csv")
    reg_pred_path = output_cfg.get("regression_predictions_path", "results/regression_predictions.csv")

    generate_test_submission(
        ids=test_ids,
        clf_preds=test_preds_clf_binary,
        output_path=submission_path,
        id_col=id_col,
    )

    # Export combined two-stage predictions (classification decision and expected 90d spend)
    os.makedirs(os.path.dirname(reg_pred_path) or ".", exist_ok=True)
    pd.DataFrame({
        id_col: test_ids,
        "repeat_purchase_90d": test_preds_clf_binary,
        "spend_next_90d": test_preds_reg,
    }).to_csv(reg_pred_path, index=False)

    # ==========================================
    # 6. SCOREBOARD SUMMARY
    # ==========================================
    summary_csv_path = output_cfg.get("scoreboard_summary", "results/runs_summary.csv")
    if Path(scoreboard_path).exists():
        summary_df = summarize_runs(
            runs_csv_path=scoreboard_path,
            output_csv_path=summary_csv_path,
        )
        if not summary_df.empty:
            display_cols = [
                c for c in ["model", "tuned", "metric", "n_runs", "best_mean", "avg_mean", "best_std", "best_run"]
                if c in summary_df.columns
            ]

            print("\n=== TOP CLASSIFICATION MODELS ===")
            clf_top = summary_df[summary_df["task"] == "classification"].head(5)
            print(clf_top[display_cols].to_string(index=False) if not clf_top.empty else "No classification runs yet.")

            print("\n=== TOP REGRESSION MODELS ===")
            reg_top = summary_df[summary_df["task"] == "regression"].head(5)
            print(reg_top[display_cols].to_string(index=False) if not reg_top.empty else "No regression runs yet.")

    # ==========================================
    # 7. EXPLAINABILITY (SHAP & LIME)
    # ==========================================
    explain_config = config.get("explain", {})
    if explain_config.get("enabled", False):
        print("\n=== 7. MODEL EXPLAINABILITY (SHAP & LIME) ===")
        explain_dir = os.path.join(results_dir, f"explain_{run_id}")

        explain_runtime_cfg = {
            **config,
            "explain": {
                **explain_config,
                "random_state": explain_config.get("random_state", random_state),
            },
        }

        global_text = explain_global(
            final_clf_pipeline,
            X_train_clf,
            y_train_clf,
            cv_splitter,
            explain_runtime_cfg,
            explain_dir,
            mode="classification",
        )
        print(global_text)
        clf_report_text += "\n" + global_text

        id_series_train = (
            df_train_clean[id_col]
            if id_col in df_train_clean.columns
            else extras_train_clf[id_col]
        )

        target_purchase_ids = explain_config.get("ids", [])
        if target_purchase_ids:
            idx_clf = [
                i
                for i in id_series_train[id_series_train.isin(target_purchase_ids)].index
                if i in X_train_clf.index
            ]
            rows_to_explain_clf = X_train_clf.loc[idx_clf].copy()
            rows_to_explain_clf.index = pd.Index(id_series_train.loc[idx_clf], name=id_col)

            if not rows_to_explain_clf.empty:
                local_text = explain_rows(
                    final_clf_pipeline,
                    X_train_clf,
                    rows_to_explain_clf,
                    explain_runtime_cfg,
                    explain_dir,
                    mode="classification",
                )
                print(local_text)
                clf_report_text += "\n" + local_text
            else:
                print(
                    f"No matching '{id_col}' found in training set for explain.ids: {target_purchase_ids}"
                )

        if len(y_train_reg_filtered) > 0:
            reg_explain_dir = os.path.join(explain_dir, "regression")
            reg_global_text = explain_global(
                final_reg_pipeline,
                X_train_reg_filtered,
                y_train_reg_filtered,
                cv_splitter,
                explain_runtime_cfg,
                reg_explain_dir,
                mode="regression",
            )
            print(reg_global_text)

            if target_purchase_ids:
                idx_reg = [
                    i
                    for i in id_series_train[id_series_train.isin(target_purchase_ids)].index
                    if i in X_train_reg_filtered.index
                ]
                rows_to_explain_reg = X_train_reg_filtered.loc[idx_reg].copy()
                rows_to_explain_reg.index = pd.Index(id_series_train.loc[idx_reg], name=id_col)

                if not rows_to_explain_reg.empty:
                    reg_local_text = explain_rows(
                        final_reg_pipeline,
                        X_train_reg_filtered,
                        rows_to_explain_reg,
                        explain_runtime_cfg,
                        reg_explain_dir,
                        mode="regression",
                    )
                    print(reg_local_text)

    # Save full classification report after fitting and explainability so all summaries are included
    save_run(
        results_dir,
        config,
        clf_report_text,
        task_name="classification",
        pipeline=final_clf_pipeline,
        feature_names=X_train_clf.columns.tolist(),
    )

    print("Pipeline execution completed successfully!")


if __name__ == "__main__":
    main()