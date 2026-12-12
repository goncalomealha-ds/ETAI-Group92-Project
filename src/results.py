"""
Saving each run's results to disk.

Printing to the terminal is fine while you're watching it happen, but it's gone the moment 
you scroll past it or close the window. This module writes the full report to a timestamped 
file in `results/` instead, so you can open it again later, or compare two runs side by side 
after changing something in config.yaml.
"""

from datetime import datetime
import os
import pandas as pd


def save_run(
    results_dir: str,
    config: dict,
    report_text: str,
    task_name: str = "classification",
    pipeline=None,
    feature_names=None,
) -> str:
    """
    Writes one run's full report to a timestamped .txt file inside
    `results/` (created automatically if it doesn't exist yet) and
    returns the path that was written.
    """
    os.makedirs(results_dir, exist_ok=True)

    # Use a timestamp suffix so consecutive runs do not overwrite previous reports
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(results_dir, f"run_{task_name}_{timestamp}.txt")

    # 1. Obtain task-specific settings (classification or regression), falling back to top-level keys
    task_cfg = config.get(task_name, {})
    model_cfg = task_cfg.get("model", config.get("model", {}))
    fs_config = task_cfg.get("selection", config.get("feature_selection", {}))

    fs_enabled = fs_config.get("enabled", False)
    fs_line = (
        f"Feature selection: enabled={fs_enabled} (min_votes={fs_config.get('min_votes', 2)})\n"
        if fs_enabled
        else "Feature selection: enabled=False\n"
    )

    # 2. Extract selected and dropped features from the fitted selector step, if available
    fs_report = ""
    if fs_enabled and pipeline is not None and feature_names is not None:
        if "select" in pipeline.named_steps:
            selector = pipeline.named_steps["select"]
            if hasattr(selector, "support_"):
                mask = list(selector.support_)
                names_pool = list(feature_names)

                if "preprocessor" in pipeline.named_steps and hasattr(
                    pipeline.named_steps["preprocessor"], "get_feature_names_out"
                ):
                    try:
                        out_names = [
                            str(n).split("__", 1)[-1]
                            for n in pipeline.named_steps["preprocessor"].get_feature_names_out()
                        ]
                        if len(out_names) == len(mask):
                            names_pool = out_names
                    except Exception:
                        pass

                if len(mask) == len(names_pool):
                    selected = [name for name, kept in zip(names_pool, mask) if kept]
                    dropped = [name for name, kept in zip(names_pool, mask) if not kept]
                else:
                    selected = [f"feature_{i}" for i, kept in enumerate(mask) if kept]
                    dropped = [f"feature_{i}" for i, kept in enumerate(mask) if not kept]

                fs_report = (
                    f"\n--- FEATURE SELECTION REPORT ---\n"
                    f"Total features considered: {len(mask)}\n"
                    f"Features selected ({len(selected)}): {selected}\n"
                    f"Features dropped ({len(dropped)}): {dropped}\n"
                )

    # 3. Construct report header with run metadata and configuration snapshot
    header = (
        f"Run: {timestamp}\n"
        f"Task: {task_name}\n"
        f"Model: {model_cfg.get('type', 'unknown')}  params={model_cfg.get('params', {})}\n"
        f"{fs_line}"
        + "=" * 60
        + "\n\n"
    )

    full_content = header + report_text + (f"\n{fs_report}" if fs_report else "")

    with open(path, "w", encoding="utf-8") as f:
        f.write(full_content)

    return path


def save_scores(path: str, row: dict, dedup_on: list[str] | None = None) -> pd.DataFrame:
    """
    Appends (or updates, if `dedup_on` is given) one experiment run to `path` (CSV)
    and returns all recorded runs across tasks (classification and regression).
    """
    # Read run IDs as strings so leading zeros or numeric IDs are preserved consistently
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    new_df = pd.DataFrame([row])

    if runs.empty:
        combined = new_df
    else:
        combined = pd.concat([runs, new_df], ignore_index=True)

    # Optionally replace prior rows matching `dedup_on` columns, keeping the latest run
    if dedup_on:
        existing_cols = [c for c in dedup_on if c in combined.columns]
        if existing_cols:
            combined = combined.drop_duplicates(subset=existing_cols, keep="last").reset_index(drop=True)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    combined.to_csv(path, index=False)
    return combined


def summarize_runs(
    runs_csv_path: str = "results/runs.csv",
    output_csv_path: str | None = "results/runs_summary.csv",
) -> pd.DataFrame:
    """
    Aggregates experiment runs by task, model, tuned flag, and metric,
    returning a ranked summary DataFrame and optionally saving it to CSV.
    """
    runs = pd.read_csv(runs_csv_path, dtype={"run": str})
    if runs.empty:
        return pd.DataFrame()

    rows = []
    group_cols = [c for c in ["task", "model", "tuned", "metric"] if c in runs.columns]

    # Group runs by experiment configuration and pick the best-performing run per group
    for keys, grp in runs.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_cols, keys))

        best_idx = grp["mean"].idxmax()
        best_row = grp.loc[best_idx]

        record["n_runs"] = len(grp)
        record["best_mean"] = float(best_row["mean"])
        record["avg_mean"] = float(grp["mean"].mean())
        record["best_std"] = float(best_row["std"]) if "std" in best_row and pd.notna(best_row["std"]) else None
        record["best_run"] = str(best_row["run"])
        if "tuned_params" in best_row:
            record["best_tuned_params"] = best_row["tuned_params"]

        rows.append(record)

    summary = pd.DataFrame(rows)
    if not summary.empty:
        # Rank highest-scoring configurations first within each task
        summary = summary.sort_values(["task", "best_mean"], ascending=[True, False]).reset_index(drop=True)

    if output_csv_path:
        summary.to_csv(output_csv_path, index=False)

    return summary


def build_score_row(
    run_id: str,
    task: str,
    target: str,
    model_cfg: dict,
    sel_cfg: dict,
    prep_config: dict,
    cv_strategy: str,
    selection_metric: str,
    fold_scores: pd.DataFrame,
    tuned: bool,
    study=None,
    threshold: float | None = None,
) -> dict:
    """Builds a standardized scoreboard row for either classification or regression."""
    val_scores = fold_scores["validation"]
    return {
        "run": run_id,
        "task": task,
        "target": target,
        "cv_strategy": cv_strategy,
        "model": model_cfg.get("type", "unknown"),
        "tuned": tuned,
        "threshold": threshold,
        "encoder": prep_config.get("encoder"),
        "scaler": prep_config.get("scaler"),
        "feature_selection": (
            f"min_votes {sel_cfg.get('min_votes', 2)}" if sel_cfg.get("enabled") else "off"
        ),
        "params": str(model_cfg.get("params", {})),
        "tuned_params": str(study.best_params) if (tuned and study is not None) else "",
        "metric": selection_metric,
        "mean": float(val_scores.mean()),
        # Use sample standard deviation (ddof=1) across folds when more than one fold exists
        "std": float(val_scores.std(ddof=1)) if len(val_scores) > 1 else 0.0,
        # Unpack each validation fold score into its own column (fold_1, fold_2, ...)
        **{f"fold_{i}": float(score) for i, score in enumerate(val_scores, start=1)},
    }


def generate_test_submission(
    ids,
    clf_preds,
    output_path: str = "results/sample_submission.csv",
    id_col: str = "ID",
):
    """Generates the final test submission CSV with repeat_purchase_90d predictions."""
    sub_df = pd.DataFrame({
        id_col: ids,
        "repeat_purchase_90d": clf_preds,
    })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # Write without row index so the submission contains only the ID and prediction columns
    sub_df.to_csv(output_path, index=False)
    print(f"Test submission successfully saved to: {output_path}")