"""
app.py - Streamlit interface to predict repeat purchase (90d), expected spend (90d),
and locally explain predictions for a new purchase/customer.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.data import load_datasets
from src.preparation import DataPreparation
from src.preprocessing import split_features_target
from src.explainability import explain_single_row_lime


st.set_page_config(
    page_title="Repeat Purchase & Spend Prediction (90 Days)",
    layout="wide",
)


@st.cache_resource
def load_project_resources(config_path: str = "config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out_cfg = config.get("output", {})
    clf_path = out_cfg.get("clf_model_path", "models/clf_model.joblib")
    reg_path = out_cfg.get("reg_model_path", "models/reg_model.joblib")

    if not Path(clf_path).exists() or not Path(reg_path).exists():
        raise FileNotFoundError(
            f"Models not found at '{clf_path}' or '{reg_path}'. Run 'python main.py' first."
        )

    clf_model = joblib.load(clf_path)
    reg_model = joblib.load(reg_path)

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
    if col not in df.columns:
        return 0.0
    val = pd.to_numeric(df[col], errors="coerce").iloc[row_idx]
    if pd.isna(val) or np.isinf(val) or abs(float(val)) >= 1e8:
        med = pd.to_numeric(df[col], errors="coerce")
        med = med[(med.notna()) & (med.abs() < 1e8)]
        return float(med.median()) if len(med) > 0 else 0.0
    return float(val)


def _plot_lime_weights(weights: list[tuple[str, float]], title: str):
    labels = [w[0] for w in weights][::-1]
    vals = [w[1] for w in weights][::-1]
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in vals]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(labels, vals, color=colors)
    ax.axvline(0, color="#444444", linewidth=0.9)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Local contribution weight (LIME)")
    plt.tight_layout()
    return fig


def main():
    st.title("Repeat Purchase & Spend Prediction (Next 90 Days)")
    st.markdown(
        "Simulate a **new purchase** for a customer to predict whether they will buy again within **90 days**, "
        "their **expected spend**, and the key features driving the prediction."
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
    numeric_features = preproc_cfg.get("numeric_features", [])
    cat_features = preproc_cfg.get("categorical_features", [])

    # Sidebar: load baseline record and decision settings
    with st.sidebar:
        st.header("Simulation Settings")
        source_choice = st.radio(
            "Pre-fill baseline from:",
            options=["Test Dataset", "Training Dataset"],
            index=0,
        )
        ref_df = df_test_raw if source_choice == "Test Dataset" and len(df_test_raw) > 0 else df_train_raw
        max_idx = max(0, len(ref_df) - 1)
        sample_idx = st.number_input(
            f"Baseline record index (0 to {max_idx})",
            min_value=0,
            max_value=max_idx,
            value=0,
            step=1,
        )
        threshold = st.slider(
            "Repeat purchase decision threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        show_lime = st.checkbox("Show local explanation (LIME)", value=True)
        lime_features = st.slider("Number of LIME features", min_value=4, max_value=12, value=8)

    base_row_raw = ref_df.iloc[[sample_idx]].copy()

    st.subheader("1. New Purchase & Customer History Data")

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

    remaining_num = [c for c in numeric_features if c not in purchase_cols and c not in history_cols]
    history_cols.extend(remaining_num)

    updated_values = {}

    with st.form("new_purchase_form"):
        tab_purchase, tab_history, tab_cat = st.tabs(
            ["Current Purchase", "History & Frequency", "Profile & Commercial"]
        )

        with tab_purchase:
            cols = st.columns(3)
            for i, col in enumerate(purchase_cols):
                default_val = _safe_default_float(ref_df, col, sample_idx)
                with cols[i % 3]:
                    updated_values[col] = st.number_input(
                        col,
                        value=default_val,
                        format="%.2f",
                        key=f"num_{col}_{source_choice}_{sample_idx}",
                    )

        with tab_history:
            cols = st.columns(3)
            for i, col in enumerate(history_cols):
                default_val = _safe_default_float(ref_df, col, sample_idx)
                with cols[i % 3]:
                    updated_values[col] = st.number_input(
                        col,
                        value=default_val,
                        format="%.2f",
                        key=f"hist_{col}_{source_choice}_{sample_idx}",
                    )

        with tab_cat:
            cols = st.columns(2)
            for i, col in enumerate(cat_features):
                with cols[i % 2]:
                    options = (
                        sorted(df_train_raw[col].dropna().astype(str).unique().tolist())
                        if col in df_train_raw.columns
                        else []
                    )
                    raw_val = base_row_raw[col].iloc[0] if col in base_row_raw.columns else None
                    default_str = str(raw_val) if pd.notna(raw_val) else (options[0] if options else "")

                    if options:
                        if default_str not in options:
                            options = [default_str] + options
                        updated_values[col] = st.selectbox(
                            col,
                            options=options,
                            index=options.index(default_str),
                            key=f"cat_{col}_{source_choice}_{sample_idx}",
                        )
                    else:
                        updated_values[col] = st.text_input(
                            col,
                            value=default_str,
                            key=f"cat_{col}_{source_choice}_{sample_idx}",
                        )

        submitted = st.form_submit_button("Predict Repeat Purchase & Spend (90d)", type="primary", use_container_width=True)

    if submitted:
        new_purchase_df = base_row_raw.copy()
        for col, val in updated_values.items():
            new_purchase_df[col] = val

        # Apply the same data preparation pipeline as training
        clean_new_df = prep.transform(new_purchase_df)
        X_new_clf, _, _ = split_features_target(
            clean_new_df, prep_cfg, prep_cfg["target_classification"]
        )
        X_new_reg, _, _ = split_features_target(
            clean_new_df, prep_cfg, prep_cfg["target_regression"]
        )

        # Stage 1: Classification (repeat_purchase_90d)
        if hasattr(clf_model, "predict_proba"):
            proba_repeat = float(clf_model.predict_proba(X_new_clf)[:, 1][0])
        else:
            proba_repeat = float(clf_model.predict(X_new_clf)[0])

        will_repeat = int(proba_repeat >= threshold)

        # Stage 2: Regression (spend_next_90d)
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
                with st.spinner("Computing LIME explanation for repeat purchase..."):
                    clf_weights = explain_single_row_lime(
                        pipeline=clf_model,
                        X_background=X_train_clf,
                        row_df=X_new_clf,
                        task_type="classification",
                        num_features=lime_features,
                    )
                fig_clf = _plot_lime_weights(clf_weights, "Drivers for Repeat Purchase (repeat_purchase_90d)")
                st.pyplot(fig_clf)
                plt.close(fig_clf)

            with col_l2:
                if len(X_train_reg_repeat) > 0:
                    with st.spinner("Computing LIME explanation for spend..."):
                        reg_weights = explain_single_row_lime(
                            pipeline=reg_model,
                            X_background=X_train_reg_repeat,
                            row_df=X_new_reg,
                            task_type="regression",
                            num_features=lime_features,
                        )
                    fig_reg = _plot_lime_weights(reg_weights, "Drivers for Spend (spend_next_90d)")
                    st.pyplot(fig_reg)
                    plt.close(fig_reg)


if __name__ == "__main__":
    main()