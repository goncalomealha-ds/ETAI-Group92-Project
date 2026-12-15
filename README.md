# Repeat Purchase & 90-Day Customer Spend Prediction

A two-stage machine learning pipeline and interactive Streamlit application designed to predict whether a customer will make a repeat purchase within **90 days** (`repeat_purchase_90d`) and estimate their **expected spend** over that window (`spend_next_90d`).

---

## Group Information

| Member Name | Student ID | Email |
| :--- | :--- | :--- |
| Darija Avramoska | 20260488 | 20260488@novaims.unl.pt |
| Gonçalo Mealha| 20260565 | 20260565@novaims.unl.pt |
| Lara Monteiro | 20260496 | 20260496@novaims.unl.pt |
| Lucas Rocha | 20260526 | 20260526@novaims.unl.pt |

---

## Project Overview & Datasets

### Business Problem
Accurately anticipating customer retention and short-term revenue enables targeted commercial actions, better inventory planning, and proactive churn prevention. This project models customer behavior in two sequential stages:
1. **Stage 1 — Classification (`repeat_purchase_90d`):** Predicts the probability that a customer will purchase again within the next 90 days.
2. **Stage 2 — Regression (`spend_next_90d`):** Estimates the conditional spend over the next 90 days, trained exclusively on repeat buyers (`repeat_purchase_90d == 1`) so structural zeros from non-returning customers do not bias spend estimates or error metrics for active repeat buyers. The final expected spend combines both stages (Expected Spend = `y_pred_reg` * `y_pred_clf`), ensuring non-repeat predictions yield `0.00 €`.


### Datasets Used
* **`data/train.csv`:** Historical transaction and customer behavioral records used for training, cross-validation, and hyperparameter tuning.
* **`data/test.csv`:** Hold-out transaction records used to generate final classification and expected-spend predictions.
* **`data/clientes.csv`:** Customer-level master metadata (`customer_id`, `customer_since_year`, `commercial_region`) merged during preparation.

---

## Repository Structure

```text
├── config.yaml                  # Central configuration (paths, features, CV, models, tuning)
├── main.py                      # End-to-end training, CV/tuning, evaluation & artifact generation
├── error_analysis.py            # Error analysis by customer profile using saved models in models/
├── app.py                       # Interactive Streamlit app for simulation & LIME explanations
├── requirements.txt             # Python dependencies
├── data/                        # Raw datasets (train.csv, test.csv, clientes.csv)
├── images/                      # Explainability plots referenced in documentation (e.g., SHAP & LIME figures)
├── models/                      # Saved production models (clf_model.joblib, reg_model.joblib)
├── results/                     # Scoreboards (runs.csv, runs_summary.csv), error reports, explainability plots & submission files
└── src/
    ├── data.py                  # Dataset loading and initial merging
    ├── preparation.py           # Business rules, sentinel cleaning, winsorization & feature prep
    ├── preprocessing.py         # Encoding, scaling, imputation & feature/target splitting
    ├── classification.py        # Classification pipeline builder
    ├── regression.py            # Regression pipeline builder
    ├── tuning.py                # Optuna hyperparameter tuning & nested cross-validation
    ├── evaluate.py              # Scorers, CV evaluation & out-of-fold reporting
    ├── results.py               # Scoreboard logging, run summaries & submission export
    └── explainability.py        # SHAP & local LIME explanations
```



## Data Preparation & Preprocessing Decisions

### 1. Data Preparation (`src/preparation.py`)
All transformations are fit strictly on the training set and applied consistently to validation, test, and simulation splits to prevent data leakage:
- **Chronological Ordering:** Data is sorted deterministically by `customer_id`, `purchase_date`, and `ID` during preparation (and sorted chronologically by `purchase_date` in `main.py` prior to time-series cross-validation splits).
- **Dropped Columns:** Columns configured in `drop_columns` (such as `random_noise`, `commercial_zone`, and `warehouse`) are removed.
- **Ghost-Null Row Removal:** Records with missing/null attributes meeting or exceeding `ghost_null_threshold` (default `24`) are dropped from training data.
- **Sentinel & Boundary Anomaly Handling:**
  - Billion-scale sentinels (`>= billion_threshold`, default `1e8`) in `billion_scale_cols` (`spend_365d`, `prior_mean_purchase_value`) and negative interval sentinels (`< 0`) in `negative_interval_cols` (`days_since_previous_purchase`, `prior_mean_gap_days`) are masked to `NaN`.
  - Sign-inverted `prior_mean_purchase_value` entries are restored when matching `prior_total_spend / prior_purchase_count` within `tolerance` (`0.01`) or masked to `NaN` otherwise; `prior_max_purchase_value` exceeding `prior_total_spend` is corrected using expanding prior maxima or `prior_mean_purchase_value`.
- **Deterministic History & Rolling Window Reconstruction:**
  - Recalculates `prior_purchase_count` causally via `cumcount()` per customer, reconstructs missing `prior_total_spend` from prior spend (`cumsum().shift(1)` with `0.0` fallback when no prior history exists), and recomputes `prior_mean_purchase_value`.
  - Imputes missing `customer_since_year` and `customer_tenure_days` causally from each customer's earliest observed purchase date.
  - Reconstructs missing `prior_min_purchase_value` and `prior_max_purchase_value` (`0.0` for `N == 0`, `prior_total_spend` for `N == 1`, and causal expanding min/max with `prior_mean_purchase_value` fallback for `N > 1`).
  - Preserves structurally undefined historical values as `NaN` (`days_since_previous_purchase` for `N == 0`; `prior_mean_gap_days` and `prior_std_purchase_value` for `N < 2`; `prior_std_gap_days` for `N < 3`), reconstructs valid causal gaps/standard deviations when sufficient history exists, and reconstructs rolling window counts and spends (`30d`, `90d`, `180d`, `365d` with `closed="left"`) with `0.0` fallbacks.
- **Outlier Winsorization:** Monetary and spend features (`Total a Pagar`, `Total Bruto`, `Total Liquido`, `Total Desc_ Linha`, `Custo`, `prior_total_spend`, `prior_max_purchase_value`, `spend_30d`, `spend_90d`, `spend_180d`, `spend_365d`) and the regression target (`spend_next_90d` on active repeat buyers in training) are clipped at `upper_quantile` (`0.99`) fit strictly on training data.
- **Categorical Consolidation & Causal Imputation:** Rare categories below `rare_frequency_thresholds` (`transport_method`, `commercial_region`) or listed in `fixed_rare_categories` (`payment_type`, `salesperson`), as well as unseen test categories, are mapped to `"Other"`, while missing categorical values use causal per-customer mode imputation with `categorical_modes` fallbacks.
- **Feature Engineering:** Adds annualized purchase rate (`purchase_frequency_per_year`), clipped 90-day spend share (`spend_velocity_90d`), cold-start and single-purchase indicators (`is_cold_start_customer`, `is_single_purchase_customer`), and lifecycle buckets (`customer_maturity_stage`).

### 2. Preprocessing & Feature Selection (`src/preprocessing.py`)
- **Target Separation:** Features and targets are split independently for classification (`repeat_purchase_90d`) and regression (`spend_next_90d`), with regression training restricted to repeat buyers (`y_train_clf == 1`) so the regressor focuses only on how much returning customers spend, without being skewed by zeros from non-returning customers.
* **Missing Value Imputation:** Uses `imputation.strategy: "constant"` with `fill_value: -1` (or `"passthrough"` when configured for models that natively handle missing values).
* **Encoding & Scaling:** Configurable categorical encoding (`onehot` or `ordinal`) and numeric scaling (`robust` by default, or `standard`, `minmax`, `none`) inside the scikit-learn pipeline.
* **Feature Selection:** Supports optional voting-based feature selection (`min_votes: 2` when `enabled: true`) per task so only features with consensus support across selectors are retained.

### 3. Validation Strategy & Hyperparameter Tuning (`src/tuning.py` & `src/evaluate.py`)

* **Time-Series Validation (TimeSeriesSplit):** Evaluation and tuning use chronological splits (`TimeSeriesSplit`) on data ordered by purchase_date to prevent temporal leakage (ensuring future transactions never inform past predictions).

* **Hyperparameter Tuning with Optuna:** Models are tuned independently for classification (optimizing `f1-score`) and regression (optimizing `neg_root_mean_squared_error`) using Optuna search spaces and cross-validation, with deterministic seeding (random_state) for reproducible runs.

---

## Model Results

Models are evaluated via out-of-fold cross-validation (`TimeSeriesSplit` across training folds) using specific metrics:
- **Classification (`repeat_purchase_90d`):** Selected by **`f1`** (`0.5` decision threshold) and tracked alongside **`roc_auc`**, **`accuracy`**, **`precision`**, and **`recall`**.
- **Regression (`spend_next_90d` on repeat buyers):** Selected by **`neg_root_mean_squared_error`** (reported as positive **RMSE**) and tracked alongside **MAE** and **$R^2$**.

### Classification (`repeat_purchase_90d` — Selection Metric: `f1`) 

| Model | Tuned | Feature Selection | CV F1 (Mean ± Std) | ROC-AUC | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | No | `min_votes 2` | 0.731 ± 0.029 | 0.784 | 0.712 | 0.767 | 0.703 |
| Logistic Regression | Yes | `min_votes 2` | 0.743 ± 0.021 | 0.777 | 0.709 | 0.736 | 0.753 |
| Decision Tree | No | `min_votes 2` | 0.725 ± 0.026 | 0.752 | 0.697 | 0.739 | 0.713 |
| Decision Tree | Yes | `min_votes 2` | 0.726 ± 0.035 | 0.756 | 0.699 | 0.740 | 0.714 |
| Random Forest | No | `min_votes 2` | 0.747 ± 0.018 | 0.786 | 0.717 | 0.749 | 0.748 |
| Random Forest | Yes | `min_votes 2` | 0.746 ± 0.021 | 0.783 | 0.711 | 0.736 | 0.758 |
| Oblique Random Forest | No | `min_votes 2` | 0.752 ± 0.020 | 0.784 | 0.714 | 0.731 | 0.776 |
| **Oblique Random Forest** | **Yes** | **`min_votes 2`** | **0.754 ± 0.020** | **0.785** | **0.707** | **0.713** | **0.802** |
| AdaBoost | No | `min_votes 2` | 0.738 ± 0.025 | 0.783 | 0.711 | 0.751 | 0.728 |
| AdaBoost | Yes | `min_votes 2` | 0.739 ± 0.024 | 0.783 | 0.712 | 0.750 | 0.731 |
| Gradient Boosting | No | `min_votes 2` | 0.739 ± 0.022 | 0.780 | 0.709 | 0.744 | 0.736 |
| Gradient Boosting | Yes | `min_votes 2` | 0.743 ± 0.021 | 0.784 | 0.709 | 0.736 | 0.752 |
| HistGradientBoosting | No | `min_votes 2` | 0.734 ± 0.021 | 0.773 | 0.703 | 0.739 | 0.731 |
| HistGradientBoosting | Yes | `min_votes 2` | 0.735 ± 0.026 | 0.775 | 0.699 | 0.726 | 0.748 |
| XGBoost | No | `min_votes 2` | 0.738 ± 0.016 | 0.772 | 0.707 | 0.742 | 0.736 |
| XGBoost | Yes | `min_votes 2` | 0.746 ± 0.019 | 0.784 | 0.711 | 0.736 | 0.758 |

### Regression (`spend_next_90d` on Repeat Buyers — Selection Metric: `neg_root_mean_squared_error`)

| Model | Tuned | Feature Selection | CV RMSE (Mean ± Std) | MAE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | No | `min_votes 2` | 1980.553 ± 195.841 | 1315.052 | 0.334 |
| Decision Tree | Yes | `min_votes 2` | 1953.743 ± 153.346 | 1296.237 | 0.354 |
| Random Forest | No | `min_votes 2` | 1862.247 ± 175.362 | 1220.534 | 0.412 |
| Random Forest | Yes | `min_votes 2` | 1867.843 ± 164.176 | 1224.655 | 0.409 |
| Oblique Random Forest | No | `min_votes 2` | 1861.488 ± 154.763 | 1235.175 | 0.413 |
| **Oblique Random Forest** | **Yes** | **`min_votes 2`** | **1857.242 ± 158.382** | **1230.820** | **0.416** |
| AdaBoost | No | `min_votes 2` | 2050.570 ± 167.583 | 1600.000 | 0.288 |
| AdaBoost | Yes | `min_votes 2` | 2005.052 ± 165.548 | 1378.940 | 0.319 |
| Gradient Boosting | No | `min_votes 2` | 1941.534 ± 221.531 | 1275.057 | 0.359 |
| Gradient Boosting | Yes | `min_votes 2` | 1906.036 ± 163.580 | 1252.938 | 0.385 |
| HistGradientBoosting | No | `min_votes 2` | 1975.828 ± 267.364 | 1265.556 | 0.333 |
| HistGradientBoosting | Yes | `min_votes 2` | 1932.406 ± 179.031 | 1268.845 | 0.367 |
| XGBoost | No | `min_votes 2` | 1985.897 ± 230.413 | 1285.385 | 0.329 |
| XGBoost | Yes | `min_votes 2` | 1897.437 ± 192.749 | 1239.474 | 0.389 |


### Selected Features (`min_votes 2`)

Voting feature selection (`min_votes 2`) runs over the transformed feature space produced by the preprocessing pipeline (`108` transformed features in classification and `107` in regression, from `39` raw input features), retaining **17** features for **classification** and **13** features for **regression** (with **7** shared across both tasks: `prior_purchase_count`, `prior_total_spend`, `prior_std_purchase_value`, `spend_90d`, `purchase_count_180d`, `spend_365d` and `purchase_frequency_per_year`):

- **Classification (17 / 108 transformed):** `Total Imp_`, `Total Desc_ Linha`, `days_since_previous_purchase`, `prior_purchase_count`, `prior_total_spend`, `prior_std_purchase_value`, `prior_mean_gap_days`, `purchase_count_90d`, `spend_90d`, `purchase_count_180d`, `purchase_count_365d`, `spend_365d`, `customer_since_year`, `purchase_frequency_per_year`, `spend_velocity_90d`, `salesperson_VLOOKUP Master 4`, `commercial_region_Region RG17: We Will See Later`.
- **Regression (13 / 107 transformed):** `customer_tenure_days`, `prior_purchase_count`, `prior_total_spend`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `prior_max_purchase_value`, `prior_std_gap_days`, `spend_90d`, `purchase_count_180d`, `spend_365d`, `purchase_frequency_per_year`, `spend_velocity_90d`, `commercial_region_Region RG24: We Will See Later`.

### Best Models Analysis


- **Classification (`Oblique Random Forest`, Tuned):** Achieves **`0.754 ± 0.0200` CV F1** and **`0.785 ± 0.0085` ROC-AUC** (`0.707` accuracy, `0.713` precision, `0.802` recall; `min_votes=2`, keeping **17** of **108** features), combining oblique projections with strong recall so returning buyers are rarely missed.
  - **Best hyperparameters (30 Optuna trials on `f1`):** `max_depth=7`, `min_samples_leaf=19`, and `n_components=5` (best tuning score `0.755`; nested CV optimism check confirms `0.7538` as the honest out-of-fold score).
  - **Out-of-fold predictions (`5,370` samples, threshold `0.5`):** `1,370` true negatives, `981` false positives, `595` false negatives, and `2,424` true positives. Performance is stronger for repeat buyers (**class `1`:** precision `0.70`, recall `0.80`, F1 `0.75`) than for non-repeaters (**class `0`:** precision `0.69`, recall `0.58`, F1 `0.63`), with higher false-positive rates on non-returning customers.
  - **Training vs. out-of-fold performance:** On the full training set (`6,449` rows), it achieves `0.7698` F1, `0.8352` ROC-AUC, and `0.7485` accuracy (`0.2515` error rate; `0.7872` precision, `0.7531` recall), showing only a small gap relative to out-of-fold validation (`0.7538` F1, `0.7850` ROC-AUC) and indicating good generalization without severe overfitting.
- **Regression (`Oblique Random Forest`, Tuned):** Leads on `spend_next_90d` among repeat buyers (`min_votes=2`, **13** of **107** transformed features selected), reaching an honest nested CV **RMSE of `1857.2421 ± 158.3820`** (`MAE: 1230.8203 ± 96.5831`, `R² = 0.3970 ± 0.1623`) and **out-of-fold `RMSE: 1862.6369`**, **`MAE: 1230.8203`**, and **`R² = 0.4156`** across `3,000` evaluated repeat-buyer samples (`3,601` repeat buyers total).
  - **Best hyperparameters (30 Optuna trials on `neg_root_mean_squared_error`):** `n_estimators=139`, `n_components=8`, `max_depth=5`, `min_samples_leaf=34`, and `max_features=0.5` (best tuning score `-1855.428`; nested CV optimism check shows `+125.463` optimism relative to inner-fold tuning `-1731.779`, confirming `-1857.2421` as the honest CV estimate).
  - **Training vs. out-of-fold performance:** On the full repeat-buyer training set, it achieves `1528.9694` RMSE, `1036.7398` MAE, and `0.5697` $R^2$, reflecting lower error in-sample while still capturing over 40% of variance (`0.4156` out-of-fold $R^2$) on highly skewed repeat-buyer spending.

## Configuration (`config.yaml`)

Key sections in `config.yaml`:
* **`data` & `preparation`:** File paths (`train.csv`, `test.csv`, `clientes.csv`), target names, date column (`purchase_date`), columns to drop, sentinel thresholds, and winsorization settings.
* **`preprocessing`:** `encoder` (`onehot` / `ordinal`), `scaler` (`robust` / `standard` / `minmax` / `none`), `imputation`, and feature lists (`numeric_features`, `categorical_features`).
* **`cross_validation`:** Validation strategy (`timeseries`, `kfold`, `stratified_kfold`), `n_splits`, and `random_state`.
* **`classification` & `regression`:** Active model `type`, base `params`, and task-level `selection` (`enabled`, `min_votes`).
* **`classification_tuning` & `regression_tuning`:** Independent Optuna settings (`enabled`, `n_trials`, `n_splits`, `n_jobs`, `random_state`, and model-specific `search_spaces`).
- **`explain`:** Global and local explainability settings (`enabled`, `random_state`, `ids`, and SHAP/LIME options), generating outputs under `results/explain_<run_id>/` (with a `regression/` subfolder for stage-2 explanations).
* **`output`:** Paths for `clf_model_path`, `reg_model_path`, `submission_path`, `regression_predictions_path`, and scoreboards.

---
## Explainability Analysis (SHAP & LIME - for ObliqueRandomForest)

To better understand the predictions made by both stages of the two-step pipeline, we integrated two complementary explainability methods directly into `main.py` (`explain.enabled: true` in `config.yaml`). **SHAP** (`TreeExplainer` with fallback to `shap.Explainer`) was used to quantify global feature importance across a background-sampled training subset (`n_rows`, `n_background`, `random_state=42`), while both **SHAP** and **LIME** (`LimeTabularExplainer` over the original input features) were used to explain individual purchases selected by purchase `ID` (`explain.ids`).

All generated visual artifacts are saved under `results/explain_<run_id>/` for classification (`shap_bar.png`, `shap_beeswarm.png`, `shap_waterfall_<id>.png`, `lime_<id>.png`, and side-by-side `person_<id>.png`) and under `results/explain_<run_id>/regression/` for repeat-buyer spend regression, while the classification SHAP/LIME text summaries are appended to the timestamped run report (`results/run_classification_<timestamp>.txt`).

### 1. Classification (`repeat_purchase_90d`) — What Influences the Likelihood of a Customer Returning?

#### Top Global Drivers (SHAP)

| Rank | Feature | Mean SHAP | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `purchase_count_180d` | `~0.037` | Purchase volume over the previous six months is the strongest predictor, capturing medium-term engagement and repeat buying consistency. |
| 2 | `purchase_count_90d` | `~0.024` | Recent purchasing activity over the last 90 days strongly distinguishes active returning buyers from inactive accounts. |
| 3 | `purchase_count_365d` | `~0.024` | Purchase count over the previous year reflects an established, recurring buying habit. |
| 4 | `purchase_frequency_per_year` | `~0.022` | Higher annualized purchase frequency consistently pushes repeat-purchase probability upward. |
| 5 | `prior_total_spend` | `~0.018` | Cumulative historical spending captures long-term customer value and commitment. |
| 6 | `spend_365d` | `~0.018` | Total spending over the previous year reinforces the positive effect of sustained account activity. |
| 7 | `Total Desc_ Linha` | `~0.016` | Discounts applied to the transaction positively contribute when commercial incentives are present. |
| 8 | `prior_purchase_count` | `~0.015` | Total historical order count indicates customer familiarity and experience with placing orders. |
| 9 | `spend_90d` | `~0.012` | Recent 90-day spending provides additional signal on short-term purchasing momentum. |
| 10 | `prior_mean_gap_days` | `~0.012` | Longer average intervals between prior purchases (high values in red on the beeswarm) push repeat likelihood downward, while shorter gaps support return. |

#### Local Insights (SHAP & LIME) & Key Takeaways

- **Low-activity / non-repeat profile (`ID 10006908` — predicted probability `0.25` vs. base `0.60`):** Both SHAP and LIME highlight low recent order volume and long inter-purchase gaps as the main drivers pulling probability down:
  - **SHAP contributions:** `purchase_count_180d = 1.0` (`-0.035`), `purchase_frequency_per_year = 1.48` (`-0.033`), `prior_mean_gap_days = 301.0` (`-0.031`), `purchase_count_90d = 0.0` (`-0.031`), `purchase_count_365d = 1.0` (`-0.031`), `prior_total_spend = 199.33` (`-0.023`), `Total Desc_ Linha = 0.0` (`-0.021`), and `spend_365d = 42.07` (`-0.020`).
  - **LIME rules (`R² = 0.24`):** `purchase_count_180d <= 1.00` (`-0.058`), `purchase_count_90d <= 0.00` (`-0.035`), `purchase_frequency_per_year <= 2.57` (`-0.034`), `days_since_previous_purchase > 112.00` (`-0.032`), and `prior_mean_gap_days > 103.83` (`-0.026`).

- **High-engagement / repeat-buyer profile (`ID 10007582` — predicted probability `0.99` vs. base `0.60`):** Strong order frequency across all historical windows pushes the prediction close to certainty:
  - **SHAP contributions:** `purchase_count_180d = 23.0` (`+0.089`), `purchase_count_90d = 10.0` (`+0.062`), `purchase_frequency_per_year = 51.28` (`+0.055`), `purchase_count_365d = 58.0` (`+0.054`), `prior_purchase_count = 212.0` (`+0.035`), `spend_365d = 15,352.53` (`+0.024`), `prior_total_spend = 45,705.29` (`+0.021`), and `spend_90d = 2,008.28` (`+0.013`), alongside a short `prior_mean_gap_days = 7.10` (`+0.01` on the waterfall plot).
 - **LIME rules (`R² = 0.55`):** `purchase_count_180d > 3.00` (`+0.099`), `purchase_count_365d > 7.00` (`+0.060`), `purchase_count_90d > 2.00` (`+0.059`), `purchase_frequency_per_year > 7.69` (`+0.057`), and `prior_total_spend > 21,469.14` (`+0.044`).

   ![SHAP and LIME Local Explanation — Purchase ID 10007582](images/person_10007582.png)



- **Consistent directional behavior across global and local views:** The `shap_beeswarm.png` confirms that higher order counts (`purchase_count_180d`, `purchase_count_90d`, `purchase_count_365d`), higher `purchase_frequency_per_year`, and higher spend/discounts shift predictions positively, whereas longer intervals (`prior_mean_gap_days` and `days_since_previous_purchase`) reduce repeat likelihood.

![SHAP Beeswarm Plot — Stage 1 Classification](images/shap_beeswarm.png)

---

### 2. Regression (`spend_next_90d` on Repeat Buyers) — What Influences Future Spending?

#### Top Global Drivers (SHAP)

| Rank | Feature | Mean SHAP (€) | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `spend_365d` | `226.36` | Spending over the previous year is the strongest predictor of future spending, reflecting the customer's overall purchasing level. |
| 2 | `purchase_frequency_per_year` | `187.87` | Customers who purchase more frequently tend to generate higher spending over the next 90 days. |
| 3 | `spend_90d` | `177.55` | Spending over the previous three months reflects recent purchasing activity and current demand. |
| 4 | `prior_total_spend` | `163.10` | Total historical spending provides additional information about the customer's overall value. |
| 5 | `prior_mean_purchase_value` | `146.60` | The average value of previous purchases helps estimate how much the customer is likely to spend in future transactions. |
| 6 | `prior_max_purchase_value` | `137.02` | The highest historical purchase value helps distinguish customers who typically place larger orders. |
| 7 | `purchase_count_180d` | `127.29` | The number of purchases over the previous six months complements the spending-related features. |
| 8 | `prior_std_purchase_value` | `96.72` | Variability in previous purchase values helps identify customers with more irregular or less predictable spending patterns. |
| 9 | `prior_purchase_count` | `52.16` | Cumulative prior purchase count captures the customer's broader transaction history. |
| 10 | `spend_velocity_90d` | `42.88` | Recent spending pace indicates how quickly a customer's spend is accumulating over the 90-day window. |

#### Local Insights (SHAP & LIME) & Key Takeaways

- **Evaluated on repeat-buyer purchases:** Because stage-2 regression is trained exclusively on repeat buyers (`repeat_purchase_90d == 1`), local regression plots are generated for those IDs in `explain.ids` that belong to the repeat-buyer training subset (such as repeat-buyer ID `10007582`, with predicted spend `2431.07` from a base of `1853.84`, while non-repeat ID `10006908` is excluded from regression).
- **Historical spending windows, order size, and frequency drive predictions:** High cumulative and recent spend (`spend_365d`, `spend_90d`, `prior_total_spend`) together with purchase frequency and order scale (`purchase_frequency_per_year`, `purchase_count_180d`, `prior_max_purchase_value`, `prior_mean_purchase_value`) strongly shape predicted 90-day spend (for example, pushing row `10007582` upward via `purchase_frequency_per_year` `+369.07`, `purchase_count_180d` `+222.24`, `spend_365d` `+169.80`, and `prior_purchase_count` `+135.45`, while `prior_mean_purchase_value` contributes `-161.77`).
- **Remaining selected drivers add fine-grained adjustments:** Features such as `prior_std_purchase_value` (`96.72`), `prior_purchase_count` (`52.16`), `spend_velocity_90d` (`42.88`), `prior_std_gap_days` (`30.10`), `commercial_region_Region RG24: We Will See Later` (`26.40`), and `customer_tenure_days` (`23.92`) complete the 13 features selected by `RegressionVoteSelector`.



### 3. Overall Findings: Different Factors Drive Each Stage

The explainability results show that the two models rely on different aspects of customer behaviour, which is consistent with the objectives of each stage.

| Stage | Main Behavioural Factors | Most Important Features | Business Implications |
| :--- | :--- | :--- | :--- |
| **Stage 1: Classification** (`repeat_purchase_90d`) | **Purchase Frequency, Recency & Inter-Purchase Cadence** | `purchase_count_180d`, `purchase_count_90d`, `purchase_count_365d`, `purchase_frequency_per_year`, `prior_total_spend `| Retention efforts could focus on customers with low recent order counts, lower purchase frequency, or longer gaps between purchases (`prior_mean_gap_days`), using targeted campaigns to encourage repeat orders. |
| **Stage 2: Regression** (`spend_next_90d`) | **Historical Spending & Purchase Value** | `spend_365d`, `purchase_frequency_per_year`, `spend_90d`, `prior_total_spend`, `prior_max_purchase_value` | Sales teams could prioritise returning customers with higher historical spending and larger average purchases for account management and upselling opportunities. |

Overall, the results suggest that **purchase frequency, recent order activity, and purchase cadence are more relevant when predicting whether a customer will return, while historical spending and order value are more important when estimating how much returning customers will spend**.




---

## Error Analysis by Customer Profile (for ObliqueRandomForest)

### What Was Done (`error_analysis.py`)
To identify which customer segments exhibit the highest prediction errors, we implemented a standalone diagnostic script (`error_analysis.py`) that loads the fitted models (`models/clf_model.joblib` and `models/reg_model.joblib`), applies the `DataPreparation` pipeline to the training records, and evaluates errors across behavioral, lifecycle, and regional segments:
- **Stage 1 — Classification (`repeat_purchase_90d`, threshold `0.50`):** Computes segment sample size (`n`), positive repeat rate (`pos_rate`), overall misclassification rate (`error_rate`), false-positive rate (`fp_rate`), false-negative rate (`fn_rate`), and mean predicted probability (`mean_prob`).
- **Stage 2 — Regression (`spend_next_90d` on repeat buyers, `n = 3,601`):** Computes mean actual spend (`y_mean`), mean predicted spend (`pred_mean`), Mean Absolute Error (`MAE`), and Root Mean Squared Error (`RMSE`).
- **Customer Segments Evaluated:** Cold-start and single-purchase indicators (`is_cold_start_customer`, `is_single_purchase_customer`), lifecycle buckets (`customer_maturity_stage`), `commercial_region`, and quartile bins (`pd.qcut`) for historical spend, spend volatility, and purchase cadence (`spend_365d_q`, `prior_std_purchase_value_q`, `prior_mean_gap_days_q`, `prior_total_spend_q`).

*(Note: Because `error_analysis.py` evaluates the final models refit on the full training set, these segment breakdowns reflect in-sample error —overall `0.2515` classification error rate and `1036.74` MAE / `1528.97` RMSE in regression—and complement the out-of-fold cross-validation metrics reported above.)*


### Conclusions

- **Classification (`repeat_purchase_90d`):**
  - **Cold-start and first-order customers:** Customers with `is_cold_start_customer == 1` (`First_Order`, `n = 607`) show a `0.3147` error rate (vs. `0.2450` for `is_cold_start_customer == 0`), driven primarily by false negatives (`0.3114` FN rate vs. `0.0033` FP rate) as limited prior history pulls predicted probabilities down.
  - **Mid-maturity segments and longer/missing purchase gaps:** Intermediate maturity stages (`Established` at `0.2889` error rate; `Early_Repeat` at `0.2756`) have higher error rates than `High_Frequency` (`0.2140`), and longer or missing `prior_mean_gap_days` buckets (`(68.364, 114.0]` at `0.2973`, `(114.0, 3199.0]` at `0.2932`, and `NaN` at `0.2822`) error more than frequent buyers (`(0.999, 42.706]` at `0.1142`).
  - **Regional variation:** Smaller or more variable commercial regions such as `Region RG9` (`0.3898`, `n = 118`), `Region RG33` (`0.3846`, `n = 39`), `Region RG12` (`0.3684`, `n = 38`), and `Region RG20` (`0.3673`, `n = 49`) exhibit elevated classification error rates.
- **Regression (`spend_next_90d` on repeat buyers):**
  - **High-spend and high-variability repeat buyers:** Error magnitudes scale strongly with historical spend and order volatility—the top `spend_365d` quartile (`(10033.08, 38108.923]`, `n = 900`) reaches `MAE = 1689.83` and `RMSE = 2231.34`, the top `prior_total_spend` quartile (`(33534.37, 158299.744]`, `n = 900`) reaches `MAE = 1589.75` and `RMSE = 2091.42`, and the top `prior_std_purchase_value` quartile (`(1076.702, 5158.562]`, `n = 808`) reaches `MAE = 1729.45` and `RMSE = 2244.99`.
  - **High-frequency buyers and high-spend regions:** Among repeat buyers, `High_Frequency` accounts (`n = 2,255`) have the highest error (`MAE = 1172.15`, `RMSE = 1686.34`) due to higher average spend (`2321.08`), and `Region RG24: We Will See Later` (`n = 218`, mean spend `6007.82`) shows `MAE = 1867.50` and `RMSE = 2425.40`.

## Setup & How to Run

### 1. Environment Setup
```bash
git clone https://github.com/goncalomealha-ds/ETAI-Group92-Project.git
cd <repository-folder>

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

If Windows PowerShell blocks `.venv\Scripts\activate` due to execution policies, run:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 2. Run the Training & Evaluation Pipeline (`main.py`)

Runs the full pipeline: data loading, data preparation and preprocessing, cross-validation and/or Optuna tuning, scoreboard logging, final model fitting, and export test predictions:


```bash
python main.py
```

Generated artifacts after execution:

* **Trained pipelines:** `models/clf_model.joblib` and `models/reg_model.joblib` (refit on the full training set / repeat buyers).

* **Test set predictions:** `results/sample_submission.csv` (ID,repeat_purchase_90d at threshold 0.50) and `results/regression_predictions.csv` (ID,repeat_purchase_90d,spend_next_90d).

* **Reports & scoreboard:** Timestamped run reports (`results/run_classification_<timestamp>.txt` and `results/run_regression_<timestamp>.txt`), `results/runs.csv`, and `results/runs_summary.csv`.

* **Explainability plots** (if `explain.enabled: true`): Saved in `results/explain_<run_id>/` (classification) and `results/explain_<run_id>/regression/` (repeat-buyer regression), including global `shap_bar.png` and `shap_beeswarm.png`, plus per-purchase `shap_waterfall_<id>.png`, `lime_<id>.png`, and side-by-side `person_<id>.png`.


### 3. Run Customer Profile Error Analysis (`error_analysis.py`)


To generate the error breakdown across customer profiles (lifecycle stages, cold-start status, commercial regions, and historical spend/cadence quartiles), run:

```bash
python error_analysis.py
```

This prints the segment-by-segment error summary to the console and saves the full report to `results/error_analysis/error_summary.txt`.

**Prerequisite:** Run python `main.py` first so the fitted .joblib models exist in `models/` (as configured in config.yaml).

### 4. Launch the Streamlit App (`app.py`) 

Opens the interactive UI aimed at predicting whether a customer will make a repeat purchase and how much they will spend over the next 90 days—either by loading existing customer records from the datasets or by manually entering/adjusting customer attributes. Users can:

- **Predict repeat purchase & expected spend from datasets or manual inputs:** Select an existing customer from the datasets or manually fill in/modify customer attributes to test scenarios and inspect the predicted repeat-purchase probability and the estimated 90-day spend.
- **Adjust the classification threshold:** Move the probability threshold to see how repeat-buyer classification changes (`0` vs. `1`) and how that directly impacts **Expected Spend** ($\text{Expected Spend} = \hat{y}_{\text{reg}} \times \hat{y}_{\text{clf}}$).
- **Inspect local LIME explanations for each prediction:** View feature-level rules and positive/negative weights explaining why each specific prediction received its repeat probability or 90-day spend estimate.

```bash
streamlit run app.py
```
**Prerequisite:** Run python `main.py` first so the fitted .joblib models exist in `models/` (as configured in config.yaml).

## Limitations & Future Work


* **Outliers & Extreme Monetary Values:** Despite sentinel masking and 0.99 winsorization on monetary and spend variables, high-value transactions can still introduce skewness and larger error magnitudes in regression (RMSE/MAE).
* **Cold-Start & Low-History Customers:** Predictions for customers with limited or no prior purchase history (`is_cold_start_customer == 1` or `is_single_purchase_customer == 1`) rely more heavily on current transaction and commercial attributes, leading to higher uncertainty in 90-day repeat and spend estimates.
* **Fixed Decision Threshold:** The batch prediction pipeline uses a fixed probability threshold (`0.50`) to classify repeat buyers, whereas the interactive app exposes an adjustable threshold; calibrating the threshold to business margins or precision–recall trade-offs is a promising next step.
* **Tuning & Evaluation Runtime:** Running hyperparameter tuning and cross-validation across multiple models and trials is computationally intensive; adding early pruning, narrowing search spaces, or testing remaining model variants (`tuned` vs. `untuned`) can improve efficiency and coverage.
