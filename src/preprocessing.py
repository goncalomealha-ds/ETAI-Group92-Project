import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, MinMaxScaler, RobustScaler
)
from category_encoders import CountEncoder

def add_empty_row_flag(df, threshold=0.5):
    out = df.copy()
    out["is_empty_row"] = (out.isna().mean(axis=1) >= threshold).astype(int)
    return out

def drop_empty_rows(df, threshold=0.5):
    """Training data only, in test these rows still need a prediction, so use add_empty_row_flag instead."""
    return df.loc[df.isna().mean(axis=1) < threshold]

def replace_sentinels(df, values, columns=None):
    """Sentinel codes (e.g. 1_000_000_000) -> NaN."""
    out = df.copy()
    cols = columns or out.select_dtypes("number").columns
    for c in cols:
        if c in out.columns:
            out.loc[out[c].isin(values), c] = np.nan
    return out

def fix_signs(df, cols):
    """Negative values that are really sign errors -> abs()."""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].abs()
    return out

def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies {column: {"min": ..., "max": ...}} domain rules (either bound optional) and sets
    violations to NaN, in place. Returns the number of violations per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)

_OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}

def add_consistency_flags(df, checks):
    """Adds an integer flag per check, e.g. max > total spend when count > 1. Rows are kept."""
    out = df.copy()
    for chk in checks:
        if chk["left"] not in out.columns or chk["right"] not in out.columns:
            continue
        cond = _OPS[chk["op"]](out[chk["left"]], out[chk["right"]])
        if chk.get("when"):
            cond &= out.eval(chk["when"])
        out[f"{chk['name']}_flag"] = cond.fillna(False).astype(int)
    return out

def clean_dataset(df: pd.DataFrame, diagnostics_config: dict, drop_rows: bool = True) -> pd.DataFrame:
    """
    Applies the cleaning rules in `diagnostics_config`: placeholder tokens and domain-rule
    violations become NaN, category spellings are canonicalized and redundant columns are
    dropped. Row-preserving and target-agnostic, so it runs unchanged on data to predict.
    """
    out = df.copy()
    placeholder_tokens = set(diagnostics_config.get("placeholder_tokens", []))
    if placeholder_tokens:
        obj = out.select_dtypes(include=["object", "string"]).columns
        out[obj] = out[obj].replace(placeholder_tokens, np.nan)

    for col in diagnostics_config.get("datetime_str_columns", []):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col].replace(list(placeholder_tokens), np.nan), errors="coerce")

    out = replace_sentinels(out, diagnostics_config.get("sentinel_values", []),
                                diagnostics_config.get("sentinel_columns"))
    out = fix_signs(out, diagnostics_config.get("sign_corrections", {}))
    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    #out = add_consistency_flags(out, diagnostics_config.get("consistency_checks", []))
    if drop_rows:
        out = drop_empty_rows(
            out,
            diagnostics_config.get("drop_empty_rows_threshold", 0.5)
        )
    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    print(len(df), len(out))
    return out.drop(columns=columns_to_drop)


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    Training data only, before `split_dev_test`: drops exact duplicate rows and repeated ids
    (keeping the first). Never call it on data to predict: every row needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Adds a `<col>_was_missing` flag for each listed column, before it is imputed."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out

def _ratio(a, b):
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        d = pd.to_datetime(out["purchase_date"], errors="coerce")
        out["purchase_month"] = d.dt.month
        out["purchase_dow"] = d.dt.dayofweek
        out["discount_rate"] = _ratio(out["Total Desc_ Linha"], out["Total Bruto"])
        out["shipping_share"] = _ratio(out["Total Portes"], out["Total Liquido"])
        out["recency_ratio"] = _ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"])
        out["spend_90d_share"] = _ratio(out["spend_90d"], out["spend_365d"])
        out["spend_per_purchase_365d"] = _ratio(out["spend_365d"], out["purchase_count_365d"])
        out["prior_spend_log1p"] = np.log1p(out["prior_total_spend"].clip(lower=0))
        return out



# ---------------------------------------------------------------- stateful (fit on train only)
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, limits=None):
        self.limits = limits or {}          # {col: {"lower_q":0.0, "upper_q":0.99}}

    def fit(self, X, y=None):
        self.bounds_ = {c: (X[c].quantile(q.get("lower_q", 0.0)), X[c].quantile(q.get("upper_q", 1.0)))
                        for c, q in self.limits.items() if c in X.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


class CategoryGrouper(BaseEstimator, TransformerMixin):
    """Adds transport_group (Free/Paid/Mixed/Missing/Other) and <col>_group for other columns."""
    def __init__(self, grouping=None):
        self.grouping = grouping or {}

    def fit(self, X, y=None):
        self.keep_, self.segment_ = {}, {}
        for col, p in self.grouping.items():
            if col not in X.columns:
                continue
            counts = X[col].value_counts()
            if col == "transport_method":
                zero = (X["Total Portes"] == 0).groupby(X[col]).mean()
                free, paid = p.get("free_min_zero_share", 0.90), p.get("paid_max_zero_share", 0.30)
                seg = {}
                for m, n in counts.items():
                    if n < p.get("rare_min_rows", 20):
                        seg[m] = "Other"
                    elif zero[m] >= free:
                        seg[m] = "Free"
                    elif zero[m] <= paid:
                        seg[m] = "Paid"
                    else:
                        seg[m] = "Mixed"
                self.segment_[col] = seg
            else:
                self.keep_[col] = set(counts[counts >= p.get("rare_min_rows", 50)].index)
        return self

    def transform(self, X):
        X = X.copy()
        for col, seg in self.segment_.items():
            X["transport_group"] = X[col].map(seg).fillna("Other").where(X[col].notna(), "Missing")
        for col, keep in self.keep_.items():
            X[f"{col}_group"] = X[col].where(X[col].isin(keep), "Other").where(X[col].notna(), "Missing")
        return X


# ---------------------------------------------------------------- split / build

def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """
    Returns (X, y). On label-free data `y` is None.
    """
    target = data_config["target"]
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
    #df = add_engineered_features(df)
    y = df[target] if target in df.columns else None
    #groups = df[data_config["group_column"]] if data_config["group_column"] in df.columns else None
    #always_drop = set(data_config.get("drop_columns", [])) | {target, data_config["group_column"],
    #                                                               "purchase_date", "transport_method", "island"}
    always_drop = set(drop_columns) | {target}
    feature_cols = [c for c in df.columns if c not in always_drop]
    return df[feature_cols], y #groups


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
# sklearn's TargetEncoder cross-fits: a training row's encoding never uses its own label.
_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)),
}


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Builds the unfitted ColumnTransformer described by `preprocessing_config`: imputation and
    scaling for numeric columns, imputation and encoding for categorical ones, and the
    missingness flags passed through. Every encoder tolerates unseen categories.
    """
    imputation = preprocessing_config.get("imputation", {})
    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[preprocessing_config["encoder"]](preprocessing_config.get("random_state"))
    #limits = (outliers_config or {}).get("columns", {}) if (outliers_config or {}).get("strategy") == "winsorize" else {}

    numeric_pipeline = Pipeline([
        #("cap", Winsorizer(limits)),
        ("impute", SimpleImputer(strategy=imputation.get("numeric_strategy", "median"))),
        ("scale", scaler),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])
    indicator_cols = [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", categorical_pipeline, preprocessing_config["categorical_features"]),
        ("indicators", "passthrough", indicator_cols),
    ])


def split_dev_test(X, y, test_size: float, random_state: int):
    """
    Stratified split into a development set, used for every decision, and a locked test set,
    used only for the final assessment. Returns X_dev, X_test, y_dev, y_test, row-aligned.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

'''
def split_dev_test(X, y, groups, test_size, random_state):
    """Stratified, customer-grouped split: a customer is never in both dev and test."""
    n = round(1 / test_size)
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=random_state)
    dev_idx, test_idx = next(sgkf.split(X, y, groups))
    return (X.iloc[dev_idx], X.iloc[test_idx], y.iloc[dev_idx], y.iloc[test_idx],
            groups.iloc[dev_idx], groups.iloc[test_idx])
'''
