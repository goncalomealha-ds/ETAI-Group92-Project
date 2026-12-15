"""
preparation.py - Data cleaning, deterministic imputation, and feature engineering.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


class DataPreparation:
    """
    Executes leak-safe data preparation, deterministic imputation, and feature engineering
    driven entirely by parameters provided in the configuration dictionary.
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config.get("preparation", {})

        # Core feature identifiers
        self.target_clf = cfg.get("target_classification", "repeat_purchase_90d")
        self.target_reg = cfg.get("target_regression", "spend_next_90d")
        self.id_col = cfg.get("id_column", "ID")
        self.cust_id_col = cfg.get("customer_id_column", "customer_id")
        self.date_col = cfg.get("date_column", "purchase_date")
        self.spend_col = cfg.get("current_spend_column", "Total a Pagar")
        self.tenure_col = cfg.get("tenure_column", "customer_tenure_days")

        # Feature groupings and parameters
        self.drop_cols = cfg.get("drop_columns", [])
        self.categorical_modes_ = cfg.get("categorical_modes", {})
        self.rare_freq_thresholds = cfg.get("rare_frequency_thresholds", {})
        self.fixed_rare_categories = cfg.get("fixed_rare_categories", {})
        self.features_to_winsorize = cfg.get("winsorize_features", [])

        # Thresholds
        self.tol = cfg.get("tolerance", 0.01)
        self.billion_threshold = cfg.get("billion_threshold", 1e8)
        self.upper_quantile = cfg.get("upper_quantile", 0.99)
        self.ghost_null_threshold = cfg.get("ghost_null_threshold", 24)

        # Sentinel & cleaning target columns
        sentinel_cfg = cfg.get("sentinel_masking", {})
        self.billion_scale_cols = sentinel_cfg.get(
            "billion_scale_cols", ["spend_365d", "prior_mean_purchase_value"]
        )
        self.negative_interval_cols = sentinel_cfg.get(
            "negative_interval_cols", ["days_since_previous_purchase", "prior_mean_gap_days"]
        )

        # Artifacts fitted strictly on training data
        self.winsor_bounds_: Dict[str, float] = {}
        self.target_cap_: Optional[float] = None
        self.rare_categories_: Dict[str, List[str]] = {}
        self.known_categories_: Dict[str, List[Any]] = {}

    def _sort_chronologically(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort deterministically by customer, purchase date, and tie-breaker ID if present."""
        sort_cols = [
            c for c in [self.cust_id_col, self.date_col, self.id_col] if c in df.columns
        ]
        if sort_cols:
            return df.sort_values(by=sort_cols).reset_index(drop=True)
        return df.reset_index(drop=True)

    def drop_unnecessary_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop uninformative synthetic features and near-zero variance columns specified in config."""
        return df.drop(columns=[col for col in self.drop_cols if col in df.columns], errors="ignore")

    def remove_ghost_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop systemic ghost records with missing attributes above threshold."""
        ghost_mask = df.isnull().sum(axis=1) >= self.ghost_null_threshold
        return df.loc[~ghost_mask].copy().reset_index(drop=True)

    def clean_sentinels_and_negatives(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Mask billion-scale sentinels and correct corrupted negative values.
        """
        df = df.copy()

        # 1. Mask sentinel values exceeding billion-scale threshold to NaN
        for col in self.billion_scale_cols:
            if col in df.columns:
                df.loc[df[col] >= self.billion_threshold, col] = np.nan

        # 2. Map negative interval sentinels to NaN
        for col in self.negative_interval_cols:
            if col in df.columns:
                df.loc[df[col] < 0, col] = np.nan

        # 3. Correct sign inversion in prior_mean_purchase_value
        if "prior_mean_purchase_value" in df.columns and (df["prior_mean_purchase_value"] < 0).any():
            neg_mean_mask = df["prior_mean_purchase_value"] < 0
            theoretical_mean = np.where(
                df["prior_purchase_count"] > 0,
                df["prior_total_spend"] / df["prior_purchase_count"],
                0.0,
            )
            match_mean = np.isclose(
                df.loc[neg_mean_mask, "prior_mean_purchase_value"].abs(),
                theoretical_mean[neg_mean_mask],
                atol=self.tol,
            )
            valid_idx = df.loc[neg_mean_mask][match_mean].index
            corrupt_idx = df.loc[neg_mean_mask][~match_mean].index

            df.loc[valid_idx, "prior_mean_purchase_value"] = df.loc[
                valid_idx, "prior_mean_purchase_value"
            ].abs()
            df.loc[corrupt_idx, "prior_mean_purchase_value"] = np.nan

        return df

    def recalibrate_historical_counts_and_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Recalibrate prior_purchase_count, reconstruct missing prior_total_spend causally,
        and recompute prior_mean_purchase_value without forcing 0.0 when N > 0.
        """
        df = df.copy()

        # Ensure datetime format and strict chronological order
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        # Recalculate true cumulative prior purchase count (starts at 0)
        df["prior_purchase_count"] = df.groupby(self.cust_id_col).cumcount().astype(float)

        # Reconstruct missing prior_total_spend causally (only force 0.0 when N == 0)
        if "prior_total_spend" in df.columns:
            missing_prior_spend = df["prior_total_spend"].isna()
            if missing_prior_spend.any():
                df.loc[
                    missing_prior_spend & (df["prior_purchase_count"] == 0),
                    "prior_total_spend",
                ] = 0.0

                if self.spend_col in df.columns:
                    calc_prior_spend = (
                        df.groupby(self.cust_id_col)[self.spend_col]
                        .transform(lambda s: s.cumsum().shift(1))
                    )
                    still_missing = df["prior_total_spend"].isna() & calc_prior_spend.notna()
                    df.loc[still_missing, "prior_total_spend"] = calc_prior_spend.loc[
                        still_missing
                    ]

        # Deterministically recompute prior_mean_purchase_value
        df["prior_mean_purchase_value"] = np.where(
            df["prior_purchase_count"] > 0,
            (df["prior_total_spend"] / df["prior_purchase_count"]).round(2),
            0.0,
        )

        return df

    def impute_tenure_and_since_year(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing customer_since_year and customer_tenure_days causally from earliest
        observed customer purchase date.
        """
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        if self.cust_id_col in df.columns and self.date_col in df.columns:
            first_seen_date = df.groupby(self.cust_id_col)[self.date_col].transform("min")

            if "customer_since_year" in df.columns:
                missing_year = df["customer_since_year"].isna()
                df.loc[missing_year, "customer_since_year"] = first_seen_date.loc[
                    missing_year
                ].dt.year.astype(float)

            if self.tenure_col in df.columns:
                missing_tenure = df[self.tenure_col].isna()
                calc_tenure = (df[self.date_col] - first_seen_date).dt.days.astype(float)
                calc_tenure = np.maximum(calc_tenure, 0.0)
                df.loc[missing_tenure, self.tenure_col] = calc_tenure.loc[missing_tenure]

        return df

    def fix_boundary_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fix logical boundary violations where prior_max exceeds prior_total_spend.
        """
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        # 1. Single purchase (N == 1): max must equal total spend
        single_corrupt = (df["prior_purchase_count"] == 1) & (
            (df["prior_max_purchase_value"] - df["prior_total_spend"]) > self.tol
        )
        df.loc[single_corrupt, "prior_max_purchase_value"] = df.loc[
            single_corrupt, "prior_total_spend"
        ]

        # 2. Multi-purchase corruption (N > 1): reconstruct using expanding maximum of order log
        multi_corrupt = (df["prior_purchase_count"] > 1) & (
            (df["prior_max_purchase_value"] - df["prior_total_spend"]) > self.tol
        )
        if multi_corrupt.any():
            df_hist = df[[self.cust_id_col, self.date_col, self.spend_col]].copy()
            df_hist["_calc_max"] = (
                df_hist.groupby(self.cust_id_col)[self.spend_col]
                .transform(lambda s: s.expanding().max().shift(1))
            )
            recon_max = df_hist["_calc_max"]
            valid_recon = (
                multi_corrupt
                & recon_max.notna()
                & ((recon_max - df["prior_total_spend"]) <= self.tol)
            )
            df.loc[valid_recon, "prior_max_purchase_value"] = recon_max.loc[valid_recon]

            # Fallback to customer's own recalculated prior_mean
            still_corrupt = (df["prior_purchase_count"] > 1) & (
                (df["prior_max_purchase_value"] - df["prior_total_spend"]) > self.tol
            )
            df.loc[still_corrupt, "prior_max_purchase_value"] = df.loc[
                still_corrupt, "prior_mean_purchase_value"
            ]

        return df

    def impute_min_max_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values in prior_min_purchase_value and prior_max_purchase_value.
        """
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        # 1. Zero-purchase customers (N == 0) -> deterministic 0.0
        zero_min_nan = (df["prior_purchase_count"] == 0) & df["prior_min_purchase_value"].isna()
        zero_max_nan = (df["prior_purchase_count"] == 0) & df["prior_max_purchase_value"].isna()
        df.loc[zero_min_nan, "prior_min_purchase_value"] = 0.0
        df.loc[zero_max_nan, "prior_max_purchase_value"] = 0.0

        # 2. Single-purchase customers (N = 1) -> min = max = prior_total_spend
        single_min_nan = (df["prior_purchase_count"] == 1) & df["prior_min_purchase_value"].isna()
        single_max_nan = (df["prior_purchase_count"] == 1) & df["prior_max_purchase_value"].isna()
        df.loc[single_min_nan, "prior_min_purchase_value"] = df.loc[
            single_min_nan, "prior_total_spend"
        ]
        df.loc[single_max_nan, "prior_max_purchase_value"] = df.loc[
            single_max_nan, "prior_total_spend"
        ]

        # 3. Multi-purchase customers (N > 1) -> reconstruct via expanding min and max
        multi_min_nan = (df["prior_purchase_count"] > 1) & df["prior_min_purchase_value"].isna()
        multi_max_nan = (df["prior_purchase_count"] > 1) & df["prior_max_purchase_value"].isna()

        if multi_min_nan.any() or multi_max_nan.any():
            df_hist = df[[self.cust_id_col, self.date_col, self.spend_col]].copy()
            df_hist["_calc_min"] = (
                df_hist.groupby(self.cust_id_col)[self.spend_col]
                .transform(lambda s: s.expanding().min().shift(1))
            )
            df_hist["_calc_max"] = (
                df_hist.groupby(self.cust_id_col)[self.spend_col]
                .transform(lambda s: s.expanding().max().shift(1))
            )

            recon_min = df_hist["_calc_min"]
            recon_max = df_hist["_calc_max"]

            valid_min = multi_min_nan & recon_min.notna()
            valid_max = multi_max_nan & recon_max.notna()
            df.loc[valid_min, "prior_min_purchase_value"] = recon_min.loc[valid_min]
            df.loc[valid_max, "prior_max_purchase_value"] = recon_max.loc[valid_max]

            # Fallback to prior_mean if orders occurred prior to observed window
            still_min_nan = (df["prior_purchase_count"] > 1) & df["prior_min_purchase_value"].isna()
            still_max_nan = (df["prior_purchase_count"] > 1) & df["prior_max_purchase_value"].isna()
            df.loc[still_min_nan, "prior_min_purchase_value"] = df.loc[
                still_min_nan, "prior_mean_purchase_value"
            ]
            df.loc[still_max_nan, "prior_max_purchase_value"] = df.loc[
                still_max_nan, "prior_mean_purchase_value"
            ]

        return df

    def handle_structural_historical_missings(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enforce strict mathematical boundaries on historical gaps and sample variances/standard deviations.
        Undefined values are preserved as NaN.
        """
        df = df.copy()

        # N == 0: elapsed interval is mathematically undefined
        if "days_since_previous_purchase" in df.columns:
            df.loc[df["prior_purchase_count"] == 0, "days_since_previous_purchase"] = np.nan

        # N < 2: gap mean is undefined
        if "prior_mean_gap_days" in df.columns:
            df.loc[df["prior_purchase_count"] < 2, "prior_mean_gap_days"] = np.nan

        # N < 2: spend standard deviation is undefined
        if "prior_std_purchase_value" in df.columns:
            df.loc[df["prior_purchase_count"] < 2, "prior_std_purchase_value"] = np.nan

        # N < 3: gap standard deviation is undefined
        if "prior_std_gap_days" in df.columns:
            df.loc[df["prior_purchase_count"] < 3, "prior_std_gap_days"] = np.nan

        return df

    def impute_intervals_and_rolling(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reconstruct days_since_previous_purchase, prior_mean_gap_days,
        prior_std_purchase_value (N >= 2), prior_std_gap_days (N >= 3),
        and spend_365d; fill only true NaNs in remaining rolling windows without overwriting.
        """
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])

        # Sort chronologically by customer to calculate inter-purchase gaps and rolling windows
        df = self._sort_chronologically(df)

        df["_calc_gap"] = df.groupby(self.cust_id_col)[self.date_col].diff().dt.days.astype(float)
        df["_calc_mean_gap"] = (
            df.groupby(self.cust_id_col)["_calc_gap"]
            .transform(lambda s: s.expanding().mean().shift(1))
        )

        # Impute missing intervals only when past orders exist (N >= 1 or N >= 2)
        if "days_since_previous_purchase" in df.columns:
            impute_days = (
                df["days_since_previous_purchase"].isna()
                & (df["prior_purchase_count"] >= 1)
                & df["_calc_gap"].notna()
            )
            df.loc[impute_days, "days_since_previous_purchase"] = df.loc[impute_days, "_calc_gap"]

        if "prior_mean_gap_days" in df.columns:
            impute_mean_gap = (
                df["prior_mean_gap_days"].isna()
                & (df["prior_purchase_count"] >= 2)
                & df["_calc_mean_gap"].notna()
            )
            df.loc[impute_mean_gap, "prior_mean_gap_days"] = df.loc[
                impute_mean_gap, "_calc_mean_gap"
            ]

        # Reconstruct prior_std_purchase_value causally when N >= 2 and value is missing
        if "prior_std_purchase_value" in df.columns and self.spend_col in df.columns:
            impute_std_spend = (
                df["prior_std_purchase_value"].isna() & (df["prior_purchase_count"] >= 2)
            )
            if impute_std_spend.any():
                calc_std_spend = (
                    df.groupby(self.cust_id_col)[self.spend_col]
                    .transform(lambda s: s.expanding(min_periods=2).std().shift(1))
                )
                valid_std_spend = impute_std_spend & calc_std_spend.notna()
                df.loc[valid_std_spend, "prior_std_purchase_value"] = calc_std_spend.loc[
                    valid_std_spend
                ]

        # Reconstruct prior_std_gap_days causally when N >= 3 and value is missing
        if "prior_std_gap_days" in df.columns:
            impute_std_gap = (
                df["prior_std_gap_days"].isna() & (df["prior_purchase_count"] >= 3)
            )
            if impute_std_gap.any():
                calc_std_gap = (
                    df.groupby(self.cust_id_col)["_calc_gap"]
                    .transform(lambda s: s.expanding(min_periods=2).std().shift(1))
                )
                valid_std_gap = impute_std_gap & calc_std_gap.notna()
                df.loc[valid_std_gap, "prior_std_gap_days"] = calc_std_gap.loc[valid_std_gap]

        # Reconstruct spend_365d as in the 0.80 baseline
        if "spend_365d" in df.columns and self.spend_col in df.columns:
            def get_rolling_365(group):
                return group.rolling("365D", on=self.date_col, closed="left")[self.spend_col].sum()

            calc_spend_365 = (
                df.groupby(self.cust_id_col, group_keys=False)
                .apply(get_rolling_365)
                .reindex(df.index)
            )

            invalid_spend_365 = (
                df["spend_365d"].isna()
                | ((df["spend_365d"] - df["prior_total_spend"]) > self.tol)
                | (df["spend_365d"] < 0)
            )
            df.loc[invalid_spend_365, "spend_365d"] = calc_spend_365.loc[invalid_spend_365]
            df["spend_365d"] = df["spend_365d"].fillna(0.0)
            df["spend_365d"] = np.minimum(df["spend_365d"], df["prior_total_spend"])

        # For 30D, 90D, 180D (and purchase_count_365d): fill ONLY true NaNs without overwriting
        other_windows = [
            ("30D", "purchase_count_30d", "spend_30d"),
            ("90D", "purchase_count_90d", "spend_90d"),
            ("180D", "purchase_count_180d", "spend_180d"),
            ("365D", "purchase_count_365d", None),
        ]

        for win_str, count_col, spend_col in other_windows:
            if count_col and count_col in df.columns and df[count_col].isna().any():
                def _rolling_count(group, w=win_str):
                    return group.rolling(w, on=self.date_col, closed="left")[self.spend_col].count()

                calc_count = (
                    df.groupby(self.cust_id_col, group_keys=False)
                    .apply(_rolling_count)
                    .reindex(df.index)
                    .astype(float)
                )
                na_count = df[count_col].isna()
                df.loc[na_count & (df["prior_purchase_count"] == 0), count_col] = 0.0
                fill_c = df[count_col].isna() & calc_count.notna()
                df.loc[fill_c, count_col] = calc_count.loc[fill_c]

            if spend_col and spend_col in df.columns and df[spend_col].isna().any():
                def _rolling_spend(group, w=win_str):
                    return group.rolling(w, on=self.date_col, closed="left")[self.spend_col].sum()

                calc_spend = (
                    df.groupby(self.cust_id_col, group_keys=False)
                    .apply(_rolling_spend)
                    .reindex(df.index)
                    .astype(float)
                )
                na_spend = df[spend_col].isna()
                df.loc[na_spend & (df["prior_purchase_count"] == 0), spend_col] = 0.0
                fill_s = df[spend_col].isna() & calc_spend.notna()
                df.loc[fill_s, spend_col] = calc_spend.loc[fill_s]

        df.drop(columns=["_calc_gap", "_calc_mean_gap"], inplace=True)
        return df

    def fit_categoricals(self, df_train: pd.DataFrame) -> None:
        """Identify rare categories using thresholds and store known training categories for unseen filtering."""
        self.known_categories_ = {}

        for col in list(self.rare_freq_thresholds.keys()) + list(self.fixed_rare_categories.keys()):
            if col in df_train.columns:
                threshold = self.rare_freq_thresholds.get(col, 0)
                counts = df_train[col].value_counts(dropna=True)
                rare_in_train = counts[counts < threshold].index.tolist()
                explicit_rare = self.fixed_rare_categories.get(col, [])

                all_rare = list(set(rare_in_train + explicit_rare))
                self.rare_categories_[col] = all_rare

                # Store valid known categories (excluding rare ones)
                train_categories = df_train[col].dropna().unique().tolist()
                self.known_categories_[col] = [
                    cat for cat in train_categories if cat not in all_rare
                ]

    def transform_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply rare category grouping, map unseen categories to 'Other', and impute causally."""
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        # Map training rare categories and unseen test categories to 'Other'
        for col, known_cats in self.known_categories_.items():
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: x if (pd.isna(x) or x in known_cats) else "Other"
                )

        # Causal modal imputation per customer: only uses non-null values up to current row
        for col, default_mode in self.categorical_modes_.items():
            if col in df.columns:
                if self.cust_id_col in df.columns:
                    imputed_series = pd.Series(index=df.index, dtype=object)

                    for _, grp in df.groupby(self.cust_id_col, sort=False):
                        seen_counts: Dict[Any, int] = {}
                        for idx, val in grp[col].items():
                            if pd.isna(val):
                                if seen_counts:
                                    # Pick most frequent prior value deterministically
                                    best_cat = max(
                                        seen_counts.items(),
                                        key=lambda kv: (kv[1], str(kv[0])),
                                    )[0]
                                    imputed_series.loc[idx] = best_cat
                                else:
                                    imputed_series.loc[idx] = default_mode
                            else:
                                imputed_series.loc[idx] = val
                                seen_counts[val] = seen_counts.get(val, 0) + 1

                    df[col] = imputed_series
                else:
                    df[col] = df[col].fillna(default_mode)

        return df

    def process_target_variables(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """
        Harmonize regression and classification targets; drop contradictory records.
        """
        df = df_train.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])

        no_repeat_mask = df[self.target_clf] == 0
        df.loc[no_repeat_mask, self.target_reg] = 0.0

        # Calculate spend_next_90d when repeat_purchase_90d = 1
        needs_forward = df[self.target_reg].isna() & (df[self.target_clf] == 1)
        if needs_forward.any():
            df_forward = (
                df[[self.cust_id_col, self.date_col, self.spend_col]]
                .sort_values(by=[self.cust_id_col, self.date_col])
                .copy()
            )

            def compute_forward_spend(group):
                dates = group[self.date_col].values
                spends = group[self.spend_col].values
                n = len(dates)
                res = np.zeros(n)
                for i in range(n):
                    t_curr = dates[i]
                    t_limit = t_curr + np.timedelta64(90, "D")
                    mask = (dates > t_curr) & (dates <= t_limit)
                    res[i] = spends[mask].sum()
                group["_recomputed"] = res
                return group

            df_forward = df_forward.groupby(self.cust_id_col, group_keys=False).apply(
                compute_forward_spend
            )
            recomputed_values = df_forward["_recomputed"].reindex(df.index)
            df.loc[needs_forward, self.target_reg] = recomputed_values.loc[needs_forward]

        # Drop cases when repeat_purchase_90d = 1 but spend_next_90d = 0
        anomalous_zero = (df[self.target_clf] == 1) & (df[self.target_reg] == 0)
        df = df.loc[~anomalous_zero].copy().reset_index(drop=True)

        return df

    def fit_winsorization(self, df_train: pd.DataFrame) -> None:
        """Compute the 99th percentile upper bounds strictly on training data."""
        cols = [c for c in self.features_to_winsorize if c in df_train.columns]
        for col in cols:
            self.winsor_bounds_[col] = df_train[col].quantile(self.upper_quantile)

        if self.target_reg in df_train.columns:
            active_target = df_train.loc[df_train[self.target_clf] == 1, self.target_reg]
            if not active_target.empty:
                self.target_cap_ = active_target.quantile(self.upper_quantile)

    def apply_winsorization(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """Clip heavy-tailed continuous features to learned training thresholds."""
        df = df.copy()
        for col, upper_val in self.winsor_bounds_.items():
            if col in df.columns:
                df[col] = np.clip(df[col], a_min=None, a_max=upper_val)

        if is_train and self.target_reg in df.columns and self.target_cap_ is not None:
            df[self.target_reg] = np.clip(df[self.target_reg], a_min=None, a_max=self.target_cap_)

        return df

    def add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive annualized velocity, recent momentum, and customer lifecycle features.
        """
        df = df.copy()
        eps = 1e-6

        # Annualized prior purchase rate (+1.0 avoids division by zero on zero-tenure records)
        df["purchase_frequency_per_year"] = (
            df["prior_purchase_count"] / (df[self.tenure_col] + 1.0)
        ) * 365.25

        # Share of historical spend occurring in the last 90 days, clipped to [0, 1] (0.0 if no prior spend)
        df["spend_velocity_90d"] = np.where(
            df["prior_total_spend"] > 0,
            np.clip(df["spend_90d"] / (df["prior_total_spend"] + eps), 0.0, 1.0),
            0.0,
        )

        # Flag customers with zero prior purchases (cold-start)
        df["is_cold_start_customer"] = (df["prior_purchase_count"] == 0).astype(int)
        # Flag customers with exactly one prior purchase
        df["is_single_purchase_customer"] = (df["prior_purchase_count"] == 1).astype(int)

        # Bucket prior purchase count into lifecycle stages: (<=0, (0,3], (3,10], >10)
        df["customer_maturity_stage"] = pd.cut(
            df["prior_purchase_count"],
            bins=[-np.inf, 0, 3, 10, np.inf],
            labels=["First_Order", "Early_Repeat", "Established", "High_Frequency"],
        )

        return df

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """Execute the full data preparation pipeline on the training dataset."""
        df = self.drop_unnecessary_columns(df_train)
        df = self.remove_ghost_records(df)

        # Ensure chronological ordering in train
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        df = self.clean_sentinels_and_negatives(df)
        df = self.recalibrate_historical_counts_and_metrics(df)
        df = self.impute_tenure_and_since_year(df)
        df = self.fix_boundary_anomalies(df)
        self.fit_winsorization(df)
        df = self.apply_winsorization(df, is_train=True)
        df = self.impute_min_max_bounds(df)
        df = self.handle_structural_historical_missings(df)
        df = self.impute_intervals_and_rolling(df)

        self.fit_categoricals(df)
        df = self.transform_categoricals(df)

        df = self.process_target_variables(df)
        df = self.add_engineered_features(df)
        return df

    def transform(self, df_test: pd.DataFrame) -> pd.DataFrame:
        """Apply learned preparation and imputation transformations to the test dataset."""
        df = self.drop_unnecessary_columns(df_test)

        # Ensure chronological ordering in test
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = self._sort_chronologically(df)

        df = self.clean_sentinels_and_negatives(df)
        df = self.recalibrate_historical_counts_and_metrics(df)
        df = self.impute_tenure_and_since_year(df)
        df = self.fix_boundary_anomalies(df)
        df = self.apply_winsorization(df, is_train=False)
        df = self.impute_min_max_bounds(df)
        df = self.handle_structural_historical_missings(df)
        df = self.impute_intervals_and_rolling(df)
        df = self.transform_categoricals(df)
        df = self.add_engineered_features(df)
        return df