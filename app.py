"""
app.py - Streamlit interface to predict repeat purchase (90d), expected spend (90d),
and locally explain predictions for a new purchase/customer.
"""

from pathlib import Path
import inspect
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.data import load_datasets
from src.explainability import lime_explanations
from src.preparation import DataPreparation
from src.preprocessing import split_features_target


# Configure wide layout so multi-column forms and side-by-side LIME plots have ample room
st.set_page_config(
    page_title="Repeat Purchase & Spend Prediction (90 Days)",
    layout="wide",
)

UNKNOWN_CAT_LABEL = "(Unknown / NaN)"

# In cold-start mode (new customer without prior purchases), past counts and spend
# are 0.0, while interval and dispersion metrics remain unknown (NaN).
COLD_START_ZERO_COLS = {
    "prior_purchase_count",
    "prior_total_spend",
    "prior_mean_purchase_value",
    "prior_min_purchase_value",
    "prior_max_purchase_value",
    "purchase_count_30d",
    "spend_30d",
    "purchase_count_90d",
    "spend_90d",
    "purchase_count_180d",
    "spend_180d",
    "purchase_count_365d",
    "spend_365d",
}


@st.cache_resource
def load_project_resources(config_path: str = "config.yaml"):
    """Load configuration, fitted two-stage pipelines, raw datasets, and prepared training data."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out_cfg = config.get("output", {})
    clf_path = out_cfg.get("clf_model_path", "models/clf_model.joblib")
    reg_path = out_cfg.get("reg_model_path", "models/reg_model.joblib")

    # Require trained artifacts up front so the app fails fast with an actionable message
    if not Path(clf_path).exists() or not Path(reg_path).exists():
        raise FileNotFoundError(
            f"Models not found at '{clf_path}' or '{reg_path}'. Run 'python main.py' first."
        )

    clf_model = joblib.load(clf_path)
    reg_model = joblib.load(reg_path)

    # Fit DataPreparation once on raw training data so UI defaults and transforms match training
    df_train_raw, df_test_raw = load_datasets(config)
    prep = DataPreparation(config)
    df_train_clean = prep.fit_transform(df_train_raw)

    prep_cfg = config["preparation"]
    X_train_clf, y_train_clf, _ = split_features_target(
        df_train_clean, prep_cfg, prep_cfg["target_classification"]
    )
    X_train_reg, _, _ = split_features_target(
        df_train_clean, prep_cfg, prep_cfg["target_regression"]
    )
    # Restrict regression background/reference rows to repeat buyers
    X_train_reg_repeat = X_train_reg[y_train_clf == 1]

    return (
        config,
        clf_model,
        reg_model,
        prep,
        df_train_raw,
        df_test_raw,
        X_train_clf,
        X_train_reg_repeat,
    )


def _safe_default_float(df: pd.DataFrame, col: str, row_idx: int) -> float:
    """Return a finite float default for a numeric input field, falling back to a safe median."""
    if col not in df.columns:
        return 0.0
    val = pd.to_numeric(df[col], errors="coerce").iloc[row_idx]
    # Guard against NaNs, infinities, or sentinel/extreme values that could break numeric inputs
    if pd.isna(val) or np.isinf(val) or abs(float(val)) >= 1e8:
        med = pd.to_numeric(df[col], errors="coerce")
        med = med[(med.notna()) & (med.abs() < 1e8)]
        return float(med.median()) if len(med) > 0 else 0.0
    return float(val)


def _is_missing_in_row(df: pd.DataFrame, col: str, row_idx: int) -> bool:
    """Check whether a cell in the reference row is missing or an extreme sentinel."""
    if col not in df.columns:
        return True
    raw_val = df[col].iloc[row_idx]
    if pd.isna(raw_val):
        return True
    num_val = pd.to_numeric(pd.Series([raw_val]), errors="coerce").iloc[0]
    if pd.notna(num_val) and (np.isinf(num_val) or abs(float(num_val)) >= 1e8):
        return True
    return False


def _get_latest_customer_row(df: pd.DataFrame, customer_id_col: str, cust_id, date_col: str) -> pd.DataFrame:
    """Return the most recent record for a given customer ID based on `date_col` when available."""
    matches = df[df[customer_id_col] == cust_id].copy()
    if len(matches) == 0:
        return df.iloc[[0]].copy()
    if date_col in matches.columns:
        parsed_dates = pd.to_datetime(matches[date_col], errors="coerce")
        matches = (
            matches.assign(_parsed_date=parsed_dates)
            .sort_values("_parsed_date")
            .drop(columns=["_parsed_date"])
        )
    return matches.iloc[[-1]].copy()


def _sanitize_simulation_df(df: pd.DataFrame, numeric_features: list, cat_features: list) -> pd.DataFrame:
    """Ensure unknown values use standard `np.nan` (never `pd.NA`) with clean column dtypes."""
    out = df.copy()
    for col in numeric_features:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
            out.loc[~np.isfinite(out[col]), col] = np.nan
    for col in cat_features:
        if col in out.columns:
            vals = []
            for v in out[col].tolist():
                if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
                    vals.append(np.nan)
                else:
                    s = str(v).strip()
                    vals.append(np.nan if s == "" or s == UNKNOWN_CAT_LABEL else s)
            out[col] = pd.Series(vals, index=out.index, dtype="object")
    return out


def _get_lime_explanation(
    pipeline,
    X_bg: pd.DataFrame,
    row_df: pd.DataFrame,
    preprocessing_config: dict,
    num_features: int,
    random_state,
    mode: str = "classification",
):
    """Compute a LIME explanation for a single row using `lime_explanations`."""
    kwargs = {}
    if "mode" in inspect.signature(lime_explanations).parameters:
        kwargs["mode"] = mode

    exps = lime_explanations(
        pipeline=pipeline,
        X_background=X_bg,
        X_rows=row_df,
        preprocessing_config=preprocessing_config,
        num_features=num_features,
        random_state=random_state,
        **kwargs,
    )
    return exps[0]


def _plot_lime_explanation(lime_exp, title: str):
    """Render a horizontal bar chart of local LIME feature weights (positive in green, negative in red)."""
    weights = lime_exp.as_list()
    # Reverse order so the highest-magnitude rules appear at the top of the horizontal bar chart
    labels = [w[0] for w in weights][::-1]
    vals = [w[1] for w in weights][::-1]
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in vals]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(labels, vals, color=colors)
    ax.axvline(0, color="#444444", linewidth=0.9)
    ax.set_title(f"{title} (fidelity R²: {lime_exp.score:.2f})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Weight in LIME's local linear model")
    plt.tight_layout()
    return fig


def main():
    """Run the Streamlit simulation and local explainability application."""
    st.title("Repeat Purchase & Spend Prediction (Next 90 Days)")
    st.markdown(
        "Simulate a new purchase or select an existing customer ID to predict whether they will buy again "
        "within 90 days, their expected spend, and the key features driving the prediction. "
        "Unknown fields are kept as `NaN` so the fitted pipeline imputes them consistently with training."
    )

    try:
        (
            config,
            clf_model,
            reg_model,
            prep,
            df_train_raw,
            df_test_raw,
            X_train_clf,
            X_train_reg_repeat,
        ) = load_project_resources()
    except Exception as exc:
        st.error(f"Error loading project resources: {exc}")
        st.stop()

    prep_cfg = config["preparation"]
    preproc_cfg = config["preprocessing"]
    seed = config.get("explain", {}).get(
        "random_state",
        config.get("tuning", {}).get("random_state", 42),
    )
    date_col = prep_cfg.get("date_column", "purchase_date")
    customer_id_col = prep_cfg.get("customer_id_column", "customer_id")
    numeric_features = preproc_cfg.get("numeric_features", [])
    cat_features = preproc_cfg.get("categorical_features", [])

    # Sidebar controls for baseline source, customer lookup, cold-start preset, threshold, and LIME
    with st.sidebar:
        st.header("Simulation Settings")
        source_choice = st.radio(
            "Pre-fill baseline from:",
            options=["Test Dataset", "Training Dataset"],
            index=0,
        )
        ref_df = df_test_raw if source_choice == "Test Dataset" and len(df_test_raw) > 0 else df_train_raw

        lookup_mode = st.radio(
            "Select baseline by:",
            options=["Row Index", "Existing Customer ID"],
            index=0,
        )

        if lookup_mode == "Existing Customer ID" and customer_id_col in ref_df.columns:
            existing_ids = ref_df[customer_id_col].dropna().unique().tolist()
            try:
                existing_ids = sorted(existing_ids)
            except TypeError:
                # Fall back to string sorting if IDs contain mixed comparable types
                existing_ids = sorted(existing_ids, key=str)

            if existing_ids:
                selected_cust_id = st.selectbox(
                    f"Existing {customer_id_col} ({len(existing_ids)} available)",
                    options=existing_ids,
                )
                base_row_raw = _get_latest_customer_row(ref_df, customer_id_col, selected_cust_id, date_col)
                baseline_key = f"{source_choice}_id_{selected_cust_id}"
                st.caption(f"Loaded latest record for `{customer_id_col} = {selected_cust_id}`.")
            else:
                st.warning(f"No '{customer_id_col}' values found in {source_choice}.")
                max_idx = max(0, len(ref_df) - 1)
                sample_idx = st.number_input(
                    f"Baseline record index (0 to {max_idx})",
                    min_value=0,
                    max_value=max_idx,
                    value=0,
                    step=1,
                )
                base_row_raw = ref_df.iloc[[sample_idx]].copy()
                baseline_key = f"{source_choice}_idx_{sample_idx}"
        else:
            if lookup_mode == "Existing Customer ID":
                st.info(f"Column '{customer_id_col}' not found; using row index instead.")
            max_idx = max(0, len(ref_df) - 1)
            sample_idx = st.number_input(
                f"Baseline record index (0 to {max_idx})",
                min_value=0,
                max_value=max_idx,
                value=0,
                step=1,
            )
            base_row_raw = ref_df.iloc[[sample_idx]].copy()
            baseline_key = f"{source_choice}_idx_{sample_idx}"

        cold_start_mode = st.checkbox(
            "New / Cold-Start customer (history fields = NaN)",
            value=False,
            help="Sets past purchase counts and spend values to 0.0 while leaving interval and dispersion fields as unknown (NaN).",
        )

        threshold = st.slider(
            "Repeat purchase decision threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        show_lime = st.checkbox("Show local explanation (LIME)", value=True)
        default_lime_feats = int(config.get("explain", {}).get("lime_num_features", 5))
        lime_features = st.slider(
            "Number of LIME features",
            min_value=3,
            max_value=12,
            value=max(3, min(12, default_lime_feats)),
        )

    # Resolve positional index in `ref_df` even when `base_row_raw` comes from a filtered subset
    base_row_pos = base_row_raw.index[0]
    base_pos_in_ref = ref_df.index.get_loc(base_row_pos)
    if isinstance(base_pos_in_ref, slice):
        base_pos_in_ref = base_pos_in_ref.start or 0
    elif isinstance(base_pos_in_ref, np.ndarray):
        base_pos_in_ref = int(np.flatnonzero(base_pos_in_ref)[0])

    st.subheader("1. New Purchase & Customer History Data")

    # Group numeric features into logical tabs so users can inspect/edit scenarios cleanly
    purchase_cols = [
        c for c in [
            "Total a Pagar",
            "Total Bruto",
            "Total Liquido",
            "Total Desc_ Linha",
            "Total Desc_ Global",
            "Total Imp_",
            "Total Portes",
            "Custo",
            "N_ Detalhes",
            "invoice_count_current_purchase",
        ]
        if c in numeric_features
    ]

    history_cols = [
        c for c in [
            "days_since_previous_purchase",
            "customer_tenure_days",
            "prior_purchase_count",
            "prior_total_spend",
            "prior_mean_purchase_value",
            "prior_min_purchase_value",
            "prior_max_purchase_value",
            "prior_mean_gap_days",
            "purchase_count_30d",
            "spend_30d",
            "purchase_count_90d",
            "spend_90d",
            "purchase_count_180d",
            "spend_180d",
            "purchase_count_365d",
            "spend_365d",
            "purchase_frequency_per_year",
            "spend_velocity_90d",
            "customer_since_year",
            "is_cold_start_customer",
            "is_single_purchase_customer",
        ]
        if c in numeric_features
    ]

    # Include any remaining configured numeric features in the history tab
    remaining_num = [c for c in numeric_features if c not in purchase_cols and c not in history_cols]
    history_cols.extend(remaining_num)

    updated_values = {}
    mode_key = f"{baseline_key}_cs_{int(cold_start_mode)}"

    # Wrap inputs in a form so predictions and LIME charts update only on explicit submit
    with st.form("new_purchase_form"):
        tab_purchase, tab_history, tab_cat = st.tabs(
            ["Current Purchase", "History & Frequency", "Profile & Commercial"]
        )

        with tab_purchase:
            cols = st.columns(3)
            for i, col in enumerate(purchase_cols):
                default_val = _safe_default_float(ref_df, col, base_pos_in_ref)
                default_unknown = _is_missing_in_row(ref_df, col, base_pos_in_ref)
                with cols[i % 3]:
                    num_val = st.number_input(
                        col,
                        value=default_val,
                        format="%.2f",
                        key=f"num_{col}_{mode_key}",
                    )
                    is_unknown = st.checkbox(
                        "Unknown (NaN)",
                        value=default_unknown,
                        key=f"unk_num_{col}_{mode_key}",
                    )
                    updated_values[col] = np.nan if is_unknown else float(num_val)

        with tab_history:
            if cold_start_mode:
                st.info(
                    "Cold-start mode active: prior purchase counts and past spend values default to `0.0`, "
                    "while interval and dispersion fields default to `Unknown (NaN)`."
                )
            cols = st.columns(3)
            for i, col in enumerate(history_cols):
                if cold_start_mode and col in COLD_START_ZERO_COLS:
                    default_val = 0.0
                    default_unknown = False
                else:
                    default_val = _safe_default_float(ref_df, col, base_pos_in_ref)
                    default_unknown = True if cold_start_mode else _is_missing_in_row(ref_df, col, base_pos_in_ref)
                with cols[i % 3]:
                    num_val = st.number_input(
                        col,
                        value=default_val,
                        format="%.2f",
                        key=f"hist_{col}_{mode_key}",
                    )
                    is_unknown = st.checkbox(
                        "Unknown (NaN)",
                        value=default_unknown,
                        key=f"unk_hist_{col}_{mode_key}",
                    )
                    updated_values[col] = np.nan if is_unknown else float(num_val)

        with tab_cat:
            cols = st.columns(2)
            for i, col in enumerate(cat_features):
                with cols[i % 2]:
                    base_options = (
                        sorted(df_train_raw[col].dropna().astype(str).unique().tolist())
                        if col in df_train_raw.columns
                        else []
                    )
                    options = [UNKNOWN_CAT_LABEL] + base_options
                    raw_val = base_row_raw[col].iloc[0] if col in base_row_raw.columns else None

                    if pd.isna(raw_val) or str(raw_val).strip() == "":
                        default_choice = UNKNOWN_CAT_LABEL
                    else:
                        default_str = str(raw_val)
                        if default_str not in options:
                            options = [UNKNOWN_CAT_LABEL, default_str] + base_options
                        default_choice = default_str

                    chosen = st.selectbox(
                        col,
                        options=options,
                        index=options.index(default_choice),
                        key=f"cat_{col}_{mode_key}",
                    )
                    updated_values[col] = np.nan if chosen == UNKNOWN_CAT_LABEL else chosen

        submitted = st.form_submit_button(
            "Predict Repeat Purchase & Spend (90d)",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        sim_row = base_row_raw.copy()
        for col, val in updated_values.items():
            sim_row[col] = val

        sim_row = _sanitize_simulation_df(
            sim_row,
            numeric_features=numeric_features,
            cat_features=cat_features,
        )
        sim_row["_is_sim_target"] = True

        # Attach strictly prior transactions (< sim_date) for the same customer when not cold-start
        hist_rows = pd.DataFrame(columns=sim_row.columns)
        if (
            not cold_start_mode
            and customer_id_col in sim_row.columns
            and date_col in sim_row.columns
        ):
            cust_val = sim_row[customer_id_col].iloc[0]
            sim_date = pd.to_datetime(sim_row[date_col].iloc[0], errors="coerce")
            if pd.notna(cust_val) and pd.notna(sim_date):
                pool_df = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
                same_cust = pool_df[pool_df[customer_id_col] == cust_val].copy()
                same_cust[date_col] = pd.to_datetime(same_cust[date_col], errors="coerce")
                hist_rows = same_cust[same_cust[date_col] < sim_date].copy()
                if len(hist_rows) > 0:
                    hist_rows = _sanitize_simulation_df(
                        hist_rows,
                        numeric_features=numeric_features,
                        cat_features=cat_features,
                    )
                    hist_rows["_is_sim_target"] = False

        batch_df = (
            pd.concat([hist_rows, sim_row], ignore_index=True)
            if len(hist_rows) > 0
            else sim_row
        )

        # 1. Run fitted DataPreparation (same as main.py) and extract the simulated target row
        clean_batch_df = prep.transform(batch_df)
        if "_is_sim_target" in clean_batch_df.columns:
            clean_new_df = clean_batch_df[clean_batch_df["_is_sim_target"] == True].copy()
            if len(clean_new_df) == 0:
                clean_new_df = clean_batch_df.iloc[[-1]].copy()
            clean_new_df = clean_new_df.drop(columns=["_is_sim_target"])
        else:
            clean_new_df = clean_batch_df.iloc[[-1]].copy()

        # 2. Split task-specific feature matrices (same as main.py)
        X_new_clf, _, _ = split_features_target(
            clean_new_df, prep_cfg, prep_cfg["target_classification"]
        )
        X_new_reg, _, _ = split_features_target(
            clean_new_df, prep_cfg, prep_cfg["target_regression"]
        )

        # 3. Run fitted .joblib pipelines (which already embed preprocessing + selection + model)
        if hasattr(clf_model, "predict_proba"):
            proba_repeat = float(clf_model.predict_proba(X_new_clf)[:, 1][0])
        else:
            proba_repeat = float(clf_model.predict(X_new_clf)[0])

        will_repeat = int(proba_repeat >= threshold)

        raw_spend = float(reg_model.predict(X_new_reg)[0])
        conditional_spend = max(0.0, raw_spend)
        final_expected_spend = conditional_spend * will_repeat

        st.divider()
        st.subheader("2. Prediction Results")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Will Buy Again (90d)?",
            "Yes (1)" if will_repeat == 1 else "No (0)",
        )
        m2.metric(
            "Repeat Probability",
            f"{proba_repeat:.1%}",
            delta=f"{(proba_repeat - threshold):+.1%} vs threshold",
        )
        m3.metric(
            "Expected Spend (90d)",
            f"{final_expected_spend:,.2f} €",
        )
        m4.metric(
            "Conditional Spend (if repeat)",
            f"{conditional_spend:,.2f} €",
        )

        if will_repeat == 1:
            st.success(
                f"Customer predicted as a **repeat buyer** (probability {proba_repeat:.1%}) "
                f"with an expected spend of **{final_expected_spend:,.2f} €** over the next 90 days."
            )
        else:
            st.warning(
                f"Customer predicted as a **non-repeat buyer** (probability {proba_repeat:.1%} < threshold {threshold:.0%}). "
                f"Under the two-stage rule, expected spend is **0.00 €** "
                f"(if they were to repurchase, the regression model estimates **{conditional_spend:,.2f} €**)."
            )

        if show_lime:
            st.divider()
            st.subheader("3. Local Prediction Explanation (LIME)")
            col_l1, col_l2 = st.columns(2)

            with col_l1:
                try:
                    with st.spinner("Computing LIME explanation for repeat purchase..."):
                        lime_clf = _get_lime_explanation(
                            pipeline=clf_model,
                            X_bg=X_train_clf,
                            row_df=X_new_clf,
                            preprocessing_config=preproc_cfg,
                            num_features=lime_features,
                            random_state=seed,
                            mode="classification",
                        )
                    fig_clf = _plot_lime_explanation(lime_clf, "Drivers for Repeat Purchase (repeat_purchase_90d)")
                    st.pyplot(fig_clf)
                    plt.close(fig_clf)
                except Exception as exc:
                    st.info(f"LIME for classification skipped when NaNs are present ({exc}).")

            with col_l2:
                if len(X_train_reg_repeat) > 0:
                    try:
                        with st.spinner("Computing LIME explanation for spend..."):
                            lime_reg = _get_lime_explanation(
                                pipeline=reg_model,
                                X_bg=X_train_reg_repeat,
                                row_df=X_new_reg,
                                preprocessing_config=preproc_cfg,
                                num_features=lime_features,
                                random_state=seed,
                                mode="regression",
                            )
                        fig_reg = _plot_lime_explanation(lime_reg, "Drivers for Spend (spend_next_90d)")
                        st.pyplot(fig_reg)
                        plt.close(fig_reg)
                    except Exception as exc:
                        st.info(f"LIME for regression skipped when NaNs are present ({exc}).")


if __name__ == "__main__":
    main()