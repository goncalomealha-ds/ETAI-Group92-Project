"""Data loading module."""
from typing import List, Optional, Tuple
import pandas as pd


def load_data(path: str, usecols: Optional[List[str]] = None) -> pd.DataFrame:
    """Load a dataset from a CSV file."""
    return pd.read_csv(path, usecols=usecols)


def load_datasets(config: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw train and test datasets and merge with customer metadata
    using paths defined in the configuration dictionary.
    """
    data_cfg = config.get("data", {})
    
    # Load customer metadata
    df_clientes = load_data(
        path=data_cfg["clientes_path"],
        usecols=data_cfg.get("customer_cols")
    )

    # Load and merge train
    df_train = load_data(data_cfg["train_path"])
    df_train = df_train.merge(df_clientes, on="customer_id", how="left")

    # Load and merge test
    df_test = load_data(data_cfg["test_path"])
    df_test = df_test.merge(df_clientes, on="customer_id", how="left")

    return df_train, df_test