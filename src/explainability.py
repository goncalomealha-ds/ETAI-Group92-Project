import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer


def input_columns(preprocessing_config: dict) -> list:
    """The original columns the pipeline uses: numeric, categorical and the missingness flags."""
    return (
        preprocessing_config["numeric_features"]
        + preprocessing_config["categorical_features"]
        + [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])]
    )


def _selected_feature_names(pipeline) -> list:
    """
    Returns readable feature names strictly for the features selected to enter
    the final estimator (`pipeline[-1]`), applying any selector `support_` mask.
    """
    steps = getattr(pipeline, "steps", [])
    if len(steps) <= 1:
        return []

    cols = [name.split("__", 1)[-1] for name in pipeline[:-1].get_feature_names_out()]

    for _, step in steps[:-1]:
        support = getattr(step, "support_", None)
        if support is None and hasattr(step, "get_support"):
            try:
                support = step.get_support()
            except Exception:
                support = None

        if support is not None:
            mask = np.asarray(support, dtype=bool)
            if len(mask) == len(cols):
                cols = [col for col, keep in zip(cols, mask) if keep]

    return cols


def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them (every step before the model applied), with readable names."""
    Xt = pipeline[:-1].transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    Xt = np.asarray(Xt)

    names = _selected_feature_names(pipeline)
    if len(names) != Xt.shape[1]:
        raw_names = [name.split("__", 1)[-1] for name in pipeline[:-1].get_feature_names_out()]
        if len(raw_names) == Xt.shape[1]:
            names = raw_names
        else:
            names = [f"feature_{i}" for i in range(Xt.shape[1])]

    return pd.DataFrame(Xt, columns=names, index=X.index)


def _selected_raw_columns(pipeline, preprocessing_config: dict, available_cols: list) -> list:
    """
    Restricts LIME perturbation columns to raw input features that contribute to
    the selected features entering the final estimator.
    """
    selected = set(_selected_feature_names(pipeline))
    if not selected:
        return available_cols

    cat_cols = set(preprocessing_config.get("categorical_features", []))
    active = []
    for col in available_cols:
        if col in selected:
            active.append(col)
        elif col in cat_cols and any(
            feat == col or feat.startswith(f"{col}_") for feat in selected
        ):
            active.append(col)

    return active if active else available_cols


def _is_regression(mode: str) -> bool:
    return str(mode).lower() == "regression"


def shap_explanation(
    pipeline,
    X,
    X_background,
    n_background: int = 100,
    random_state=None,
    mode: str = "classification",
) -> shap.Explanation:
    """
    SHAP values for `X`:
- classification: probability of the positive class (`base + contributions = probability`).
- regression: predicted target value (`base + contributions = prediction`).
    """
    is_reg = _is_regression(mode)
    Z = model_input(pipeline, X)
    background = model_input(
        pipeline,
        X_background.sample(min(n_background, len(X_background)), random_state=random_state),
    )
    model = pipeline[-1]

    if is_reg:
        try:
            explanation = shap.TreeExplainer(model, data=background, model_output="raw")(Z)
        except Exception:
            explainer = shap.Explainer(
                model.predict,
                background.to_numpy(),
                feature_names=list(Z.columns),
                seed=random_state,
            )
            explanation = explainer(Z.to_numpy())
        if explanation.values.ndim == 3:
            explanation = explanation[:, :, 0]
        explanation.feature_names = list(Z.columns)
        return explanation

    try:
        explanation = shap.TreeExplainer(model, data=background, model_output="probability")(Z)
    except Exception:
        explainer = shap.Explainer(
            lambda z: model.predict_proba(z)[:, 1],
            background.to_numpy(),
            feature_names=list(Z.columns),
            seed=random_state,
        )
        explanation = explainer(Z.to_numpy())
    if explanation.values.ndim == 3:
        explanation = explanation[:, :, 1]
    explanation.feature_names = list(Z.columns)
    return explanation


def lime_explanations(
    pipeline,
    X_background,
    X_rows,
    preprocessing_config: dict,
    num_features: int = 5,
    random_state=None,
    mode: str = "classification",
) -> list:
    """
    One LIME explanation per row of `X_rows`, in the original selected columns, for either
    classification (`mode="classification"`) or regression (`mode="regression"`).
    """
    is_reg = _is_regression(mode)
    all_columns = [c for c in input_columns(preprocessing_config) if c in X_background.columns and c in X_rows.columns]
    columns = _selected_raw_columns(pipeline, preprocessing_config, all_columns)
    categorical = [c for c in preprocessing_config.get("categorical_features", []) if c in columns]

    categories = {}
    modes = {}
    for c in categorical:
        cats = list(pd.Categorical(X_background[c].dropna()).categories)
        categories[c] = cats if cats else ["missing"]
        m = X_background[c].dropna().mode()
        modes[c] = m.iloc[0] if not m.empty else categories[c][0]

    medians = X_background[columns].median(numeric_only=True)
    baseline_row = X_background[all_columns].iloc[0].copy()
    for c in all_columns:
        if c in categorical:
            baseline_row[c] = modes[c]
        elif pd.api.types.is_numeric_dtype(X_background[c]):
            baseline_row[c] = X_background[c].median()

    def encode(X):
        out = X[columns].copy()
        for c in categorical:
            mapping = {v: i for i, v in enumerate(categories[c])}
            out[c] = out[c].fillna(modes[c]).map(mapping).fillna(0)
        return out.fillna(medians).fillna(0).to_numpy(dtype=float)

    def predict_fn(rows):
        X_full = pd.DataFrame([baseline_row.values] * len(rows), columns=all_columns)
        X_pert = pd.DataFrame(rows, columns=columns)
        for c in columns:
            if c in categorical:
                cats = categories[c]
                X_full[c] = [cats[max(0, min(len(cats) - 1, int(round(code))))] for code in X_pert[c]]
            else:
                X_full[c] = X_pert[c].values
        if is_reg:
            return pipeline.predict(X_full)
        return pipeline.predict_proba(X_full)

    explainer_kwargs = dict(
        feature_names=columns,
        mode="regression" if is_reg else "classification",
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical},
        random_state=random_state,
    )
    if not is_reg:
        explainer_kwargs["class_names"] = ["no", "yes"]

    explainer = LimeTabularExplainer(encode(X_background), **explainer_kwargs)
    return [explainer.explain_instance(row, predict_fn, num_features=num_features) for row in encode(X_rows)]


def plot_person(
    row_id,
    prediction_value: float,
    base_value: float,
    contributions: pd.Series,
    values: pd.Series,
    lime,
    path: str,
    max_features: int = 8,
    mode: str = "classification",
) -> None:
    """
    Saves one person's SHAP contributions and LIME weights side by side.
    """
    is_reg = _is_regression(mode)
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {values.get(name, 'N/A')}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 0.45 * max(len(top), len(rules)) + 2.0))

    fmt = "%+.2f" if is_reg else "%+.3f"
    val_spec = ".2f"

    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    left.bar_label(bars, fmt=fmt, padding=3)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel("contribution to the prediction" if is_reg else "contribution to the probability")
    left.set_title(
        f"SHAP: average {float(base_value):{val_spec}} -> this person {float(prediction_value):{val_spec}}"
    )

    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, fmt=fmt, padding=3)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel("weight in LIME's local linear model")
    right.set_title(f"LIME: local model {float(lime.local_pred[0]):{val_spec}} , fidelity R2 {lime.score:.2f}")

    for ax in (left, right):
        ax.margins(x=0.25)
    fig.suptitle(
        f"Row {row_id}: predicted spend {float(prediction_value):,.2f}"
        if is_reg
        else f"Row {row_id}: probability {float(prediction_value):.2f}",
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def explain_global(pipeline, X, y, cv, config: dict, out_dir: str, mode: str = "classification") -> str:
    """
    Saves global SHAP explanations (bar and beeswarm plots) of the fitted pipeline to `out_dir`
    and returns a summary table of mean |SHAP|.
    """
    is_reg = _is_regression(mode)
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
    explanation = shap_explanation(
        pipeline,
        sample,
        X,
        explain_config.get("n_background", 100),
        seed,
        mode=mode,
    )
    mean_abs_shap = (
        pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)
        .sort_values(ascending=False)
    )

    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        if name == "shap_beeswarm":
            ax = plt.gca()
            fmt = "%.0f" if is_reg else "%.2f"
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter(fmt))
            ax.tick_params(axis="x", labelsize=9, pad=4)
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150, bbox_inches="tight", pad_inches=0.2)
        plt.close("all")

    task_label = "regression" if is_reg else "classification"
    unit_label = "change in the predicted spend" if is_reg else "change in the probability"
    table = mean_abs_shap.to_frame(name="mean_abs_shap")
    return (
        f"\nGlobal SHAP explanations ({task_label}) of the final model\n"
        f"mean |SHAP|: average {unit_label}, on {len(sample)} training rows.\n"
        + table.to_string(float_format=lambda v: f"{v:.4f}")
        + f"\nPlots: {out_dir} (shap_bar.png, shap_beeswarm.png)\n"
    )


def explain_rows(
    pipeline,
    X,
    rows: pd.DataFrame,
    config: dict,
    out_dir: str,
    mode: str = "classification",
) -> str:
    """
    Explains each row of `rows` (its index names the files) with SHAP and LIME plots saved to `out_dir`,
    and returns a report with both explanations. `X` gives the background.
    """
    if rows.empty:
        return ""
    is_reg = _is_regression(mode)
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    explanation = shap_explanation(
        pipeline,
        rows,
        X,
        explain_config.get("n_background", 100),
        seed,
        mode=mode,
    )
    limes = lime_explanations(
        pipeline,
        X,
        rows,
        config["preprocessing"],
        explain_config.get("lime_num_features", 5),
        seed,
        mode=mode,
    )

    if is_reg:
        predictions = pipeline.predict(rows)
        header = "\nLocal explanations (predicted spend)\n"
    else:
        predictions = pipeline.predict_proba(rows)[:, 1]
        header = "\nLocal explanations (probability of the positive class)\n"

    report = header
    for i, (row_id, lime) in enumerate(zip(rows.index, limes)):
        person = explanation[i]
        person.data = np.array(
            [rows.iloc[i].get(name, value) for name, value in zip(person.feature_names, person.data)],
            dtype=object,
        )
        shap.plots.waterfall(person, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, f"shap_waterfall_{row_id}.png"),
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.2,
        )
        plt.close("all")

        lime.as_pyplot_figure()
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, f"lime_{row_id}.png"),
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.2,
        )
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        plot_person(
            row_id,
            predictions[i],
            explanation.base_values[i],
            contributions,
            pd.Series(person.data, index=person.feature_names),
            lime,
            os.path.join(out_dir, f"person_{row_id}.png"),
            mode=mode,
        )
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        if is_reg:
            pred_line = f"\nRow {row_id}: predicted spend {predictions[i]:.2f}\n"
            shap_line = f"  SHAP (base {explanation.base_values[i]:.2f} + contributions = prediction):\n"
            val_fmt = "+.2f"
        else:
            pred_line = f"\nRow {row_id}: probability {predictions[i]:.3f}\n"
            shap_line = f"  SHAP (base {explanation.base_values[i]:.3f} + contributions = probability):\n"
            val_fmt = "+.3f"

        report += (
            pred_line
            + shap_line
            + "".join(f"    {name:<30s} {value:{val_fmt}}\n" for name, value in top.items())
            + f"  LIME (local linear model, fidelity R2 {lime.score:.2f}):\n"
            + "".join(f"    {rule:<30s} {weight:{val_fmt}}\n" for rule, weight in lime.as_list())
        )
    return report + f"\nPlots: {out_dir} (person_<id>.png: SHAP and LIME side by side)\n"