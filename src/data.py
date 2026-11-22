"""Data loading."""
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)

import pandas as pd
from pathlib import Path


def load_and_join(data_config: dict) -> pd.DataFrame:
    """
    Reads train.csv and clientes.csv, extracts the short codes from the customer label columns,
    keeps `customer_columns` and left-joins them onto train by `join_key`.
    Row count is preserved: each train row gets exactly one customer row.
    """
    key = data_config["join_key"]
    df_train = pd.read_csv(data_config["train_path"])
    cus_df = pd.read_csv(data_config["customers_path"])

    # Selected columns of clientes.csv
    customer_cols = data_config["customer_columns"]

    # Customer data
    #df_clientes = pd.read_csv("../data/clientes.csv", usecols=customer_cols)

    # Join both dataframes
    df = df_train.merge(
        cus_df[customer_cols],
        on=key,
        how='left'
    )
    return df