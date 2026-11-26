"""
Hyperparameter tuning module using Optuna and nested cross-validation.
"""

import optuna
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score


def tune_pipeline(pipeline, X, y, cv, scorer, search_space: dict, n_trials: int,
                 random_state: int, n_jobs: int = 1):
    """
    Runs an Optuna study (seeded TPE sampler) on (X, y). Each trial draws one value per entry
    of `search_space` (`type`: int / float / categorical; keys are Pipeline parameter names,
    e.g. `model__max_depth`), sets them on a fresh copy of `pipeline`, and returns its mean
    CV score over `cv` with `scorer` (the selection metric).

    Returns (best_pipeline, study): an unfitted copy of `pipeline` with the best trial's
    hyperparameters, and the study with every trial (mean score and fold std).
    """
    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. "
                                 "Options: int, float, categorical")
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scorer, n_jobs=n_jobs)
        trial.set_user_attr("std", float(scores.std(ddof=1)))
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study


def nested_cross_validate(pipeline, X, y, outer_cv, inner_cv, scorers: dict, selection_metric: str,
                         search_space: dict, n_trials: int, random_state: int, n_jobs: int = 1, task_type: str = "classification"):
    """
    Honest estimate of the tuning procedure. For every outer fold: tune on the outer-training
    rows (`tune_pipeline` with `inner_cv`, on `selection_metric`), refit the best pipeline on
    them, and score it on the outer-validation rows, which took no part in the tuning.

    Returns (fold_scores, oof_results), with extra columns: `inner_best` and hyperparameters.
    """
    rows = []
    oof_results = np.full(len(X), np.nan)
    
    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        best_pipeline, study = tune_pipeline(
            pipeline, X_train, y_train, inner_cv, scorers[selection_metric],
            search_space, n_trials, random_state, n_jobs
        )
        best_pipeline.fit(X_train, y_train)

        train_score = scorers[selection_metric](best_pipeline, X_train, y_train)
        
        # Safe evaluation of validation scores
        val_scores = {}
        for name, scorer in scorers.items():
            if name.startswith("neg_"):
                # For negative metrics, scikit-learn scorers handle them directly
                val_scores[name] = scorer(best_pipeline, X_val, y_val)
            else:
                val_scores[name] = scorer(best_pipeline, X_val, y_val)

        if task_type == "classification":
            oof_results[val_idx] = best_pipeline.predict_proba(X_val)[:, 1]
        else:
            oof_results[val_idx] = best_pipeline.predict(X_val)

        rows.append({
            "fold": fold, 
            "train": train_score, 
            "validation": val_scores[selection_metric],
            "gap": train_score - val_scores[selection_metric], 
            **val_scores,
            "inner_best": study.best_value, 
            **study.best_params
        })
        
    return pd.DataFrame(rows), oof_results


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Best hyperparameters and top trials of the final study, plus the optimism check, as text.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)    mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]
    return "\n".join(lines)