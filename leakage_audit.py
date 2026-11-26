from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.data import load_datasets
from src.preparation import DataPreparation
from src.preprocessing import split_features_target
from src.classification import build_classification_pipeline as build_clf_pipeline


def audit_temporal_leakage(
    df_train_raw: pd.DataFrame,
    prep_factory,
    feature_fn,
    clf_pipeline_factory,
    target_col: str,
    date_col: str = "purchase_date",
    id_col: str = "ID",
    n_splits: int = 5,
    random_state: int = 42,
    top_k_diffs: int = 5,
):
    df = df_train_raw.copy()

    # Check if IDs are unique in raw train data
    if id_col in df.columns:
        dup_ids = df[df.duplicated(subset=[id_col], keep=False)]
        print(f"[0] Duplicate '{id_col}' count in raw train: {len(dup_ids)} rows ({dup_ids[id_col].nunique()} unique IDs)")
        if not dup_ids.empty:
            print(dup_ids[[id_col, date_col]].head(10).to_string(index=False))

    if date_col in df.columns:
        sort_cols = [date_col, id_col] if id_col in df.columns else [date_col]
        df = df.sort_values(by=sort_cols).reset_index(drop=True)
        print(f"[1] Chronological order ('{date_col}' monotonic increasing): {df[date_col].is_monotonic_increasing}")
    else:
        print(f"[1] Date column '{date_col}' not found; skipping date checks.")

    tscv = TimeSeriesSplit(n_splits=n_splits)

    if date_col in df.columns:
        boundary_ok = True
        for fold, (tr_idx, va_idx) in enumerate(tscv.split(df), start=1):
            max_tr = df.iloc[tr_idx][date_col].max()
            min_va = df.iloc[va_idx][date_col].min()
            if max_tr > min_va:
                boundary_ok = False
            print(f"    Fold {fold}: max(train_date)={max_tr} | min(val_date)={min_va}")
        print(f"    Fold boundary check (max_train <= min_val): {boundary_ok}")

    full_prep = prep_factory()
    full_clean = full_prep.fit_transform(df)
    X_full, y_full, _ = feature_fn(full_clean, target_col)

    cutoff = int(len(df) * 0.7)
    prefix_prep = prep_factory()
    prefix_clean = prefix_prep.fit_transform(df.iloc[:cutoff].copy())
    X_prefix, _, _ = feature_fn(prefix_clean, target_col)

    if id_col in full_clean.columns and id_col in prefix_clean.columns:
        full_sub = X_full.copy()
        full_sub[id_col] = full_clean[id_col].values
        prefix_sub = X_prefix.copy()
        prefix_sub[id_col] = prefix_clean[id_col].values

        merged = pd.merge(
            prefix_sub,
            full_sub,
            on=id_col,
            suffixes=("_prefix", "_full"),
        )
        print(
            f"[2] Prefix vs. full-fit aligned rows: {len(merged)} "
            f"(prefix clean={len(prefix_clean)}, full clean={len(full_clean)})"
        )

        common_cols = [c for c in X_prefix.columns if c in X_full.columns and c != id_col]
        diffs = {}
        for col in common_cols:
            a = merged[f"{col}_prefix"]
            b = merged[f"{col}_full"]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                if not np.allclose(a.fillna(-999999), b.fillna(-999999), equal_nan=True):
                    abs_diff = (a - b).abs()
                    max_val = float(np.nanmax(abs_diff.to_numpy(dtype=float)))
                    diffs[col] = max_val

                    top_idx = abs_diff.sort_values(ascending=False).head(top_k_diffs).index
                    print(f"\n    WARNING -> '{col}' changed (max |a - b| = {max_val:.6f}). Top {top_k_diffs} rows:")
                    preview = pd.DataFrame({
                        id_col: merged.loc[top_idx, id_col],
                        "prefix": a.loc[top_idx],
                        "full": b.loc[top_idx],
                        "abs_diff": abs_diff.loc[top_idx],
                    })
                    print(preview.to_string(index=False))
            else:
                mismatch_mask = ~a.fillna("__NA__").eq(b.fillna("__NA__"))
                if mismatch_mask.any():
                    diffs[col] = "categorical_diff"
                    print(f"\n    WARNING -> '{col}' changed (categorical_diff, {mismatch_mask.sum()} rows). Sample:")
                    preview = pd.DataFrame({
                        id_col: merged.loc[mismatch_mask, id_col],
                        "prefix": a.loc[mismatch_mask],
                        "full": b.loc[mismatch_mask],
                    }).head(top_k_diffs)
                    print(preview.to_string(index=False))

        print(f"\n    Total differing columns on overlapping rows: {len(diffs)}")
    else:
        print(f"[2] Missing '{id_col}' column for alignment.")

    rng = np.random.default_rng(random_state)
    shuffled_aucs = []
    for tr_idx, va_idx in tscv.split(X_full):
        X_tr, y_tr = X_full.iloc[tr_idx], y_full.iloc[tr_idx].to_numpy()
        X_va, y_va = X_full.iloc[va_idx], y_full.iloc[va_idx].to_numpy()

        model = clf_pipeline_factory()
        model.fit(X_tr, rng.permutation(y_tr))
        if hasattr(model, "predict_proba") and len(np.unique(y_va)) > 1:
            probs = model.predict_proba(X_va)[:, 1]
            shuffled_aucs.append(roc_auc_score(y_va, probs))

    if shuffled_aucs:
        print(f"\n[3] Shuffled-target CV ROC-AUC mean: {np.mean(shuffled_aucs):.3f} (expected ~0.500 if leak-free)")


def main():
    config_path = Path("config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    df_train_raw, _ = load_datasets(config)

    prep_cfg = config["preparation"]
    prep_config = config["preprocessing"]
    target_clf = prep_cfg["target_classification"]
    date_col = prep_cfg.get("date_column", "purchase_date")
    id_col = prep_cfg.get("id_column", "ID")
    n_splits = config.get("cross_validation", {}).get("n_splits", 5)
    random_state = config.get("tuning", {}).get("random_state", 42)

    clf_config = config.get("classification", {})
    clf_model_cfg = clf_config.get("model", {"type": "logistic_regression", "params": {}})
    global_fs_config = config.get("feature_selection", {"enabled": False})
    clf_sel_cfg = clf_config.get("selection", global_fs_config)

    audit_temporal_leakage(
        df_train_raw=df_train_raw,
        prep_factory=lambda: DataPreparation(config),
        feature_fn=lambda df_clean, tgt: split_features_target(df_clean, prep_cfg, tgt),
        clf_pipeline_factory=lambda: build_clf_pipeline(
            preprocessing_config=prep_config,
            model_config=clf_model_cfg,
            selection_config=clf_sel_cfg,
        ),
        target_col=target_clf,
        date_col=date_col,
        id_col=id_col,
        n_splits=n_splits,
        random_state=random_state,
    )


if __name__ == "__main__":
    main()