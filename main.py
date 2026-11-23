import sys
import yaml
import optuna
from datetime import datetime
import shutil
import tempfile
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
from src.data import load_data, load_and_join
from src.classification import build_model, build_pipeline
from src.evaluate import evaluate, fairness_report, oof_classification_report, cross_validate_pipeline, cv_report, build_scorers, corrected_paired_test
from src.results import save_run
from src.preprocessing import (
    clean_dataset, split_features_target, split_dev_test, add_engineered_features, drop_duplicate_rows
)
from src.tuning import *
from sklearn.model_selection import StratifiedGroupKFold
#from src.tuning import tune_pipeline, nested_cross_validate, tuning_report
from src.results import save_scores
from sklearn.model_selection import GroupShuffleSplit


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main(config_path: str = "config.yaml"):
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    df_raw = load_and_join(config["data"])
    #df_raw = load_data(config["data"]["path"])
    #df_raw = load_and_join(
    #config["data"],
    #code_columns=["island", "commercial_region", "address"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])
    print("df_clean rows", len(df_clean))
    print("df_clean columns", df_clean.columns)
    print("is df_clean null",df_clean.isna().values.any())
    print("columns with null in df_clean", df_clean.isnull().sum())
    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))
    groups = df_clean[config["data"]["group_column"]].copy()
    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y = split_features_target(df_clean, config["data"], mnar_sources)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"]
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_dev = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_dev = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    groups_dev = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    print("Total de clientes no dataset:", groups.nunique())
    print("Total de clientes no desenvolvimento:", groups_dev.nunique())
    print("Total de clientes no teste:", groups_test.nunique())
    print("Primeiros grupos:", groups_dev.head().tolist())
    print("Primeiros grupos:", groups_dev.head().tolist())
    groups_test = groups.iloc[test_idx]
    # From here on, every decision uses the development set only; the test set stays locked.
    print("Target present:", y is not None)



    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedGroupKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)

    outer_splits = list(
        cv.split(X_dev, y_dev, groups=groups_dev)
    )
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled")
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   feature selection: "
          f"{'min_votes ' + str(selection_config.get('min_votes', 2)) if selection_enabled else 'off'}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    print("Colunas disponíveis:", X_dev.columns.tolist())
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir)  
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(
        floor_pipeline,
        X_dev,
        y_dev,
        outer_splits,
        {selection_metric: scorers[selection_metric]},
        selection_metric,
        n_jobs
    )

    fold_scores, oof_proba = cross_validate_pipeline(
        pipeline,
        X_dev,
        y_dev,
        outer_splits,
        scorers,
        selection_metric,
        n_jobs
    )
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = search_spaces[model_type]
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = StratifiedGroupKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs, groups=groups_dev
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(
            pipeline,
            X_dev,
            y_dev,
            inner_cv,
            scorers[selection_metric],
            search_space,
            n_trials,
            tuning_seed,
            n_jobs=n_jobs,
            groups=groups_dev
        )
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)
    
    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\n" + oof_classification_report(y_dev, oof_proba)
    #report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"])
    # Find the best classification threshold using OOF predictions
    thresholds = np.arange(0.20, 0.81, 0.01)

    # Ensure all OOF predictions are available
    valid_mask = np.isfinite(oof_proba)

    if not valid_mask.all():
        raise ValueError("Some OOF predictions are missing")

    y_oof = np.asarray(y_dev)[valid_mask]
    proba_oof = np.asarray(oof_proba)[valid_mask]

    f1_scores = [
        f1_score(y_oof, (proba_oof >= threshold).astype(int))
        for threshold in thresholds
    ]

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best OOF F1: {f1_scores[best_idx]:.4f}")

    # Save threshold results in the experiment report
    report += (
        f"\nBest threshold: {best_threshold:.2f}"
        f"\nBest OOF F1: {f1_scores[best_idx]:.4f}\n"
    )
    # train final model
    # Train the final model using all labeled data
    # Train the final model on all labeled data
    refit = (
        f"Final model: {model_type} refit on "
        f"all {len(X)} labeled rows."
    )
    # Load the Kaggle test dataset
    test_path = config["data"]["new_path"]
    df_test = load_data(test_path)

    # Preserve the original IDs
    ids = df_test["ID"].copy()

    # Join customer information if required
    customers = load_data(config["data"]["customers_path"])

    df_test = df_test.merge(
        customers[config["data"]["customer_columns"]],
        on=config["data"]["join_key"],
        how="left",
        validate="many_to_one"
    )

    # Clean the test data
    df_test = clean_dataset(
        df_test,
        config["diagnostics"],
        drop_rows=False
    )

    # Prepare test features
    # The feature extraction function must support unlabeled data
    X_test_kaggle, _ = split_features_target(
        df_test,
        config["data"],
        mnar_sources
    )

    X_test_kaggle = X_test_kaggle.reindex(columns=X.columns)
    pipeline.fit(X, y)
    # Generate binary predictions for the F1 competition
    # Generate positive-class probabilities
    probabilities = pipeline.predict_proba(X_test_kaggle)[:, 1]

    # Apply the threshold selected on development data
    predictions = (probabilities >= best_threshold).astype(int)
    # Create the submission file
    submission = pd.DataFrame({
        "ID": ids.to_numpy(),
        "repeat_purchase_90d": predictions
    })

    # Save the CSV
    output_path = Path("results/submission.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    submission.to_csv(output_path, index=False)

    print("Kaggle submission saved:", output_path.resolve())
    print(submission.head())

    # Describe the final model training
    refit = (
        f"Final model: {model_type} refit on "
        f"all {len(X)} labeled rows."
    )
    if selection_enabled:
        all_features = pipeline.named_steps["prep"].get_feature_names_out()
        kept = pipeline.named_steps["select"].get_feature_names_out(all_features)
        refit += f"\nFeatures kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
    report += "\n" + refit + "\n"

    row = {"run": run, "data": config["data"]["train_path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "feature_selection": (f"min_votes {pipeline.named_steps['select'].min_votes}" if selection_enabled else "off"),
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "encoder", "scaler", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    fold_cols = [
        f"fold_{i}"
        for i in range(1, len(final_scores) + 1)
    ]
    others = same[same["run"] != run].copy()

    for col in fold_cols:
        if col not in others.columns:
            others[col] = float("nan")

    others = others.dropna(subset=fold_cols)
    if len(others):
        best = others.sort_values("mean", ascending=False).iloc[0]
        k = len(fold_cols)
        test = corrected_paired_test(
            row_scores := [row[c] for c in fold_cols],
            best[fold_cols].astype(float).values,
            test_train_ratio=1 / (k - 1),
        )
        comparison = (
            f"\nCorrected paired t-test: this run ({run}) vs best earlier run ({best['run']}), "
            f"{selection_metric}\n"
            f"  mean diff = {test['mean_diff']:+.4f}  wins = {test['wins']}  "
            f"t = {test['t']:.2f}  p = {test['p_value']:.3f}"
        )
        print(comparison)
        report += comparison + "\n"

    shutil.rmtree(cache_dir, ignore_errors=True)
    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")

if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(config_path)
