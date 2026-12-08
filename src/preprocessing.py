"""
preprocessing.py - Scikit-Learn based feature preprocessing pipeline with optional imputation.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

# Scaler mappings
_SCALERS = {
    "none": "passthrough", 
    "standard": StandardScaler, 
    "minmax": MinMaxScaler, 
    "robust": RobustScaler
}

# Encoder mappings with safe unseen categories handling
_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}


def split_features_target(df: pd.DataFrame, preparation_config: dict, target_col: str):
    """
    Split a prepared DataFrame into model features (X), target values (y),
    and auxiliary identifier/date columns (extras).
    """
    id_col = preparation_config.get("id_column", "ID")
    customer_id_col = preparation_config.get("customer_id_column", "customer_id")
    date_col = preparation_config.get("date_column", "purchase_date")

    # Target may be absent on unlabeled test/inference data
    y = df[target_col] if target_col in df.columns else None

    # Exclude identifiers, timestamps, and both task targets to prevent target leakage
    always_drop = {
        id_col,
        customer_id_col,
        date_col,
        target_col,
        "repeat_purchase_90d",
        "spend_next_90d",
    }

    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]

    # Retain metadata columns separately for traceability, ordering, or submission export
    extras_cols = [c for c in [id_col, customer_id_col, date_col] if c in df.columns]
    extras = df[extras_cols].copy() if extras_cols else None

    return X, y, extras


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Build a leak-safe ColumnTransformer from `preprocessing_config` settings,
    with optional missing-value imputation, numeric scaling, and categorical encoding.
    """
    encoder_name = preprocessing_config.get("encoder", "onehot")
    scaler_name = preprocessing_config.get("scaler", "robust")
    numeric_features = preprocessing_config.get("numeric_features", [])
    categorical_features = preprocessing_config.get("categorical_features", [])

    # Default to "passthrough" so models that natively handle missing values can skip imputation
    impute_config = preprocessing_config.get("imputation", {"strategy": "passthrough"})

    scaler_factory = _SCALERS.get(scaler_name, RobustScaler)
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory

    encoder_factory = _ENCODERS.get(encoder_name, _ENCODERS["onehot"])
    encoder = encoder_factory(preprocessing_config.get("random_state", 42))

    numeric_steps = []

    # Impute missing numeric values before scaling when required by the model/config
    if impute_config.get("strategy") != "passthrough":
        strategy = impute_config.get("strategy", "constant")
        fill_value = impute_config.get("fill_value", -1)
        numeric_steps.append(("impute", SimpleImputer(strategy=strategy, fill_value=fill_value)))

    # Scale numeric features inside the pipeline so fold statistics never leak across splits
    numeric_steps.append(("scale", scaler))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("encode", encoder),
    ])

    # Keep any unmentioned columns rather than dropping them silently
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="passthrough",
    )