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
    Splits features (X), target (y), and auxiliary metadata (extras) 
    for a given partition (train or test).
    """
    id_col = preparation_config.get("id_column", "ID")
    customer_id_col = preparation_config.get("customer_id_column", "customer_id")
    date_col = preparation_config.get("date_column", "purchase_date")
    
    y = df[target_col] if target_col in df.columns else None

    always_drop = {id_col, customer_id_col, date_col, target_col, "repeat_purchase_90d", "spend_next_90d"}
    
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    
    extras_cols = [c for c in [id_col, customer_id_col, date_col] if c in df.columns]
    extras = df[extras_cols].copy() if extras_cols else None

    return X, y, extras


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Factory: builds a leak-safe ColumnTransformer using config.yaml settings,
    supporting optional imputation (e.g., fill_value=-1 for linear models).
    """
    encoder_name = preprocessing_config.get("encoder", "onehot")
    scaler_name = preprocessing_config.get("scaler", "robust")
    numeric_features = preprocessing_config.get("numeric_features", [])
    categorical_features = preprocessing_config.get("categorical_features", [])

    # Optional imputation (ex: strategy="constant", fill_value=-1)
    impute_config = preprocessing_config.get("imputation", {"strategy": "passthrough"})
    
    scaler_factory = _SCALERS.get(scaler_name, RobustScaler)
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    
    encoder_factory = _ENCODERS.get(encoder_name, _ENCODERS["onehot"])
    encoder = encoder_factory(preprocessing_config.get("random_state", 42))

    
    numeric_steps = []

    # Impute missings on models that don´t accept them
    if impute_config.get("strategy") != "passthrough":
        strategy = impute_config.get("strategy", "constant")
        fill_value = impute_config.get("fill_value", -1) 
        numeric_steps.append(("impute", SimpleImputer(strategy=strategy, fill_value=fill_value)))
        
    numeric_steps.append(("scale", scaler))
    numeric_pipeline = Pipeline(numeric_steps)
    
    categorical_pipeline = Pipeline([
        ("encode", encoder),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ], remainder="passthrough")