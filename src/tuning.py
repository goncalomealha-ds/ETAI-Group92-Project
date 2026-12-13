"""
Hyperparameter tuning module using Optuna and nested cross-validation.
"""

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score

# Silence logs in terminal
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _index_rows(data, idx):
    """Slice rows safely for both pandas objects (.iloc) and NumPy arrays."""
    if hasattr(data, "iloc"):
        return data.iloc[idx]
    return data[idx]


def tune_pipeline(
    pipeline,
    X,
    y,
    cv,
    scorer,
    search_space: dict,
    n_trials: int,
    random_state: int,
    n_jobs: int = 1,
):
    """
    Run an Optuna study (seeded TPE sampler) on (X, y). Each trial draws one value per entry
    of `search_space` (`type`: int / float / categorical; keys are Pipeline parameter names,
    e.g. `model__max_depth`), sets them on a fresh copy of `pipeline`, and returns its mean
    CV score over `cv` with `scorer` (the selection metric).

    Returns (best_pipeline, study): an unfitted copy of `pipeline` with the best trial's
    hyperparameters, and the study with every trial (mean score and fold std).
    """
    resolved_scorer = get_scorer(scorer) if isinstance(scorer, str) else scorer

    def objective(trial):
        # Sample candidate hyperparameters according to each search-space specification
        params = {}
        for name, spec in search_space.items():
            param_type = spec["type"]
            if param_type == "int":
                params[name] = trial.suggest_int(
                    name,
                    spec["low"],
                    spec["high"],
                    log=spec.get("log", False),
                )
            elif param_type == "float":
                params[name] = trial.suggest_float(
                    name,
                    spec["low"],
                    spec["high"],
                    log=spec.get("log", False),
                )
            elif param_type == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(
                    f"Unknown search-space type for {name}: {param_type}. "
                    "Options: int, float, categorical"
                )

        # Clone the pipeline so each trial evaluates a fresh, unfitted estimator
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(
            candidate,
            X,
            y,
            cv=cv,
            scoring=resolved_scorer,
            n_jobs=n_jobs,
        )

        # Store across-fold dispersion on the trial for later inspection in tuning_report()
        std_val = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
        trial.set_user_attr("std", std_val)
        return float(scores.mean())

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    # Return an unfitted pipeline configured with the best trial parameters for refitting
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study


def nested_cross_validate(
    pipeline,
    X,
    y,
    outer_cv,
    inner_cv,
    scorers: dict,
    selection_metric: str,
    search_space: dict,
    n_trials: int,
    random_state: int,
    n_jobs: int = 1,
    task_type: str = "classification",
):
    """
    Compute an unbiased estimate of the tuning procedure. For every outer fold: tune on the
    outer-training rows (`tune_pipeline` with `inner_cv`, on `selection_metric`), refit the
    best pipeline on them, and score it on the outer-validation rows, which took no part in
    the tuning.

    Returns (fold_scores, oof_results), with extra columns: `inner_best` and hyperparameters.
    """
    rows = []
    # Initialize with NaNs to handle TimeSeriesSplit folds where early rows are never validated
    oof_results = np.full(len(X), np.nan)
    sel_scorer = scorers[selection_metric]

    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train = _index_rows(X, train_idx)
        y_train = _index_rows(y, train_idx)
        X_val = _index_rows(X, val_idx)
        y_val = _index_rows(y, val_idx)

        # Offset seed per outer fold so each inner Optuna study has an independent draw
        fold_seed = int(random_state) + fold if random_state is not None else None
        best_pipeline, study = tune_pipeline(
            pipeline=pipeline,
            X=X_train,
            y=y_train,
            cv=inner_cv,
            scorer=sel_scorer,
            search_space=search_space,
            n_trials=n_trials,
            random_state=fold_seed,
            n_jobs=n_jobs,
        )

        # Refit selected configuration on all outer-training rows before evaluating outer validation
        best_pipeline.fit(X_train, y_train)
        train_score = sel_scorer(best_pipeline, X_train, y_train)

        val_scores = {
            name: scorer(best_pipeline, X_val, y_val)
            for name, scorer in scorers.items()
        }

        # Store out-of-fold predictions for the held-out outer validation fold
        if task_type == "classification":
            if hasattr(best_pipeline, "predict_proba"):
                oof_results[val_idx] = best_pipeline.predict_proba(X_val)[:, 1]
            else:
                oof_results[val_idx] = best_pipeline.predict(X_val)
        else:
            oof_results[val_idx] = best_pipeline.predict(X_val)

        rows.append({
            "fold": fold,
            "train": float(train_score),
            "validation": float(val_scores[selection_metric]),
            "gap": float(train_score - val_scores[selection_metric]),
            **{k: float(v) for k, v in val_scores.items()},
            "inner_best": float(study.best_value),
            **study.best_params,
        })

    return pd.DataFrame(rows), oof_results


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Format best hyperparameters and top trials from the full-dev Optuna study, along with
    the nested-CV optimism check and outer-fold summary metrics.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})

    # Compare inner tuning scores against outer nested CV to quantify selection optimism
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()

    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False)
        .head(top)
        .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)    mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]

    candidate_metrics = [
        "roc_auc",
        "accuracy",
        "f1",
        "precision",
        "recall",
        "neg_root_mean_squared_error",
        "neg_mean_absolute_error",
        "r2",
    ]
    extra_cols = [c for c in candidate_metrics if c in nested_scores.columns]
    if extra_cols:
        lines.append("")
        lines.append("Outer-fold mean metrics (nested CV):")
        for col in extra_cols:
            mean_val = nested_scores[col].mean()
            std_val = nested_scores[col].std(ddof=1) if len(nested_scores) > 1 else 0.0
            lines.append(f"  {col}: {mean_val:.4f} ± {std_val:.4f}")

    return "\n".join(lines)