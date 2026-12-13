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
2. **Stage 2 — Regression (`spend_next_90d`):** Estimates the conditional spend over the next 90 days, trained exclusively on repeat buyers (`repeat_purchase_90d == 1`) so structural zeros from non-returning customers do not bias spend estimates or error metrics for active repeat buyers. The final expected spend combines both stages (`Expected Spend` = $\hat{y}_{\text{reg}} \times \hat{y}_{\text{clf}}$), ensuring non-repeat predictions yield `0.00 €`.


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
All transformations are fit strictly on the training set and applied consistently to validation and test splits to prevent data leakage:
- **Chronological Ordering:** Training data is sorted chronologically by `purchase_date` so time-series validation splits preserve temporal order.
- **Dropped Columns:** Irrelevant, noisy, or low-variance columns (`random_noise`, `commercial_zone`, `warehouse`) are removed.
- **Ghost-Null Row Removal:** Drop 65 anomalous records with 24 missing/null features.
- **Sentinel & Anomaly Masking:**
  - Billion-scale anomalies (`>= 1e8`, controlled by `billion_threshold`) in `spend_365d` and `prior_mean_purchase_value` are masked so extreme sentinel codes do not distort scaling or splits.
  - Invalid negative intervals (`< 0`) in `days_since_previous_purchase` and `prior_mean_gap_days` are masked.
- **Categorical Consolidation:**
  - Low-frequency categories below configured thresholds (`rare_frequency_thresholds` for `transport_method` and `commercial_region`, default threshold `20`) are grouped.
  - Known rare categories (`fixed_rare_categories` for `payment_type` and `salesperson`) are handled explicitly, alongside default modes (`categorical_modes`).
- **Deterministic History Imputation:** Ordered by `customer_id`, `purchase_date`, and `ID`, missing values in `prior_min_purchase_value`, `prior_max_purchase_value`, standard deviations, purchase gaps, and `spend_365d` (capped at `prior_total_spend`) are reconstructed from prior customer history.
- **Outlier Winsorization:** Monetary and spend features (`Total a Pagar`, `Total Bruto`, `Total Liquido`, `Total Desc_ Linha`, `Custo`, `prior_total_spend`, `prior_max_purchase_value`, `spend_30d`, `spend_90d`, `spend_180d`, `spend_365d`) are winsorized at `upper_quantile: 0.99` to limit extreme tail distortion.
- **Feature Engineering:** Adds annualized purchase rate (`purchase_frequency_per_year`), clipped 90-day spend share (`spend_velocity_90d`), cold-start and single-purchase flags (`is_cold_start_customer`, `is_single_purchase_customer`), and lifecycle buckets (`customer_maturity_stage`).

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
| Logistic Regression | Yes | `min_votes 2` | 0.7428 ± 0.0213 | 0.7768 | 0.7086 | 0.7361 | 0.7525 |
| Decision Tree | No | `min_votes 2` | 0.725 ± 0.026 | 0.752 | 0.697 | 0.739 | 0.713 |
| Decision Tree | Yes | `min_votes 2` | 0.7261 ± 0.0346 | 0.7562 | 0.6993 | 0.7403 | 0.7135 |
| Random Forest | No | `min_votes 2` | 0.747 ± 0.018 | 0.786 | 0.717 | 0.749 | 0.748 |
| Random Forest | Yes | `min_votes 2` | 0.7459 ± 0.0214 | 0.7826 | 0.7108 | 0.7362 | 0.7583 |
| Oblique Random Forest | No | `min_votes 2` |  0.752 ± 0.020 | 0.784 | 0.714 | 0.731 | 0.776 |
| **Oblique Random Forest** | **Yes** | **`min_votes 2`** | **0.7538 ± 0.0200** | **0.7850** | **0.7065** | **0.7130** | **0.8024** |
| AdaBoost | No | `min_votes 2` | 0.738 ± 0.025 | 0.783 | 0.711 | 0.751 | 0.728 |
| AdaBoost | Yes | `min_votes 2` | 0.7392 ± 0.0243 | 0.7829 | 0.7115 | 0.7500 | 0.7308 |
| Gradient Boosting | No | `min_votes 2` | 0.739 ± 0.022 | 0.780 | 0.709 | 0.744 | 0.736 |
| Gradient Boosting | Yes | `min_votes 2` | 0.7427 ± 0.0207 | 0.7841 | 0.7086 | 0.7364 | 0.7519 |
| HistGradientBoosting | No | `min_votes 2` | 0.734 ± 0.021 | 0.773 | 0.703 | 0.739 | 0.731 |
| HistGradientBoosting | Yes | `min_votes 2` | 0.7354 ± 0.0262 | 0.7753 | 0.6989 | 0.7259 | 0.7478 |
| XGBoost | No | `min_votes 2` | 0.738 ± 0.016 | 0.772 | 0.707 | 0.742 | 0.736 |
| XGBoost | Yes | `min_votes 2` | 0.7461 ± 0.0192 | 0.7837 | 0.7112 | 0.7359 | 0.7578 |

### Regression (`spend_next_90d` on Repeat Buyers — Selection Metric: `neg_root_mean_squared_error`)

| Model | Tuned | Feature Selection | CV RMSE (Mean ± Std) | MAE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | No | `min_votes 2` | 1980.553 ± 195.841 | 1315.0520 | 0.3341 |
| Decision Tree | Yes | `min_votes 2` | 1953.7432 ± 153.3460 | 1296.2369 | 0.3539 |
| Random Forest | No | `min_votes 2` | 1862.247 ± 175.362 | 1220.5342 | 0.4117 |
| Random Forest | Yes | `min_votes 2` | 1867.8431 ± 164.1763 | 1224.6553 | 0.4087|
| Oblique Random Forest | No | `min_votes 2` | 1861.488 ± 154.763 | 1235.1754 | 0.4131 |
| **Oblique Random Forest** | **Yes** | **`min_votes 2`** | **1857.2421 ± 158.3820** | **1230.8203** | **0.4156** |
| AdaBoost | No | `min_votes 2` | 2050.57 ± 167.583 | 1599.9934 | 0.2880 |
| AdaBoost | Yes | `min_votes 2` | 2005.0516 ± 165.5480 | 1378.9396 | 0.3192 |
| Gradient Boosting | No | `min_votes 2` | 1941.534 ± 221.531 | 1275.0566 | 0.3585 |
| Gradient Boosting | Yes | `min_votes 2` | 1906.0359 ± 163.5799 | 1252.9380 | 0.3845 |
| HistGradientBoosting | No | `min_votes 2` | 1975.828 ± 267.364| 1265.5559 | 0.3328 |
| HistGradientBoosting | Yes | `min_votes 2` | 1932.4060 ± 179.0305 | 1268.8453 | 0.3667 |
| XGBoost | No | `min_votes 2` | 1985.897 ± 230.413 | 1285.3852 | 0.3286 |
| XGBoost | Yes | `min_votes 2` | 1897.4367 ± 192.7492 | 1239.4740 | 0.3886 |


### Selected Features (`min_votes 2`)

Voting feature selection (`min_votes 2`) runs over the transformed feature space produced by the preprocessing pipeline (`108` transformed features in classification and `107` in regression, from `39` raw input features), retaining **17** features for **classification** and **13** features for **regression** (with **7** shared across both tasks: `prior_purchase_count`, `prior_total_spend`, `prior_std_purchase_value`, `spend_90d`, `purchase_count_180d`, `spend_365d` and `purchase_frequency_per_year`):

- **Classification (17 / 108 transformed):** `Total Imp_`, `Total Desc_ Linha`, `days_since_previous_purchase`, `prior_purchase_count`, `prior_total_spend`, `prior_std_purchase_value`, `prior_mean_gap_days`, `purchase_count_90d`, `spend_90d`, `purchase_count_180d`, `purchase_count_365d`, `spend_365d`, `customer_since_year`, `purchase_frequency_per_year`, `spend_velocity_90d`, `salesperson_VLOOKUP Master 4`, `commercial_region_Region RG17: We Will See Later`.
- **Regression (13 / 107 transformed):** `customer_tenure_days`, `prior_purchase_count`, `prior_total_spend`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `prior_max_purchase_value`, `prior_std_gap_days`, `spend_90d`, `purchase_count_180d`, `spend_365d`, `purchase_frequency_per_year`, `spend_velocity_90d`, `commercial_region_Region RG24: We Will See Later`.

### Best Models Analysis


- **Classification (`Oblique Random Forest`, Tuned):** Achieves **`0.7538 ± 0.0200` CV F1** and **`0.7850 ± 0.0085` ROC-AUC** (`0.7065` accuracy, `0.7130` precision, `0.8024` recall; `min_votes=2`, keeping **17** of **108** features), combining oblique projections with strong recall so returning buyers are rarely missed.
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

## Explainability Analysis (SHAP & LIME)

To better understand the predictions made by both stages of the two-step pipeline, we integrated two complementary explainability methods directly into `main.py` (`explain.enabled: true` in `config.yaml`). **SHAP** (`TreeExplainer` with fallback to `shap.Explainer`) was used to quantify global feature importance across a background-sampled training subset (`n_rows`, `n_background`, `random_state=42`), while both **SHAP** and **LIME** (`LimeTabularExplainer` over the original input features) were used to explain individual purchases selected by purchase `ID` (`explain.ids`).

All generated visual artifacts are saved under `results/explain_<run_id>/` for classification (`shap_bar.png`, `shap_beeswarm.png`, `shap_waterfall_<id>.png`, `lime_<id>.png`, and side-by-side `person_<id>.png`) and under `results/explain_<run_id>/regression/` for repeat-buyer spend regression, while the classification SHAP/LIME text summaries are appended to the timestamped run report (`results/run_classification_<timestamp>.txt`).

### 1. Classification (`repeat_purchase_90d`) — What Influences the Likelihood of a Customer Returning?

#### Top Global Drivers (SHAP)

| Rank | Feature | Mean SHAP | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `purchase_count_180d` | `~0.036` | Purchase volume over the previous six months is the strongest predictor, capturing medium-term engagement and repeat buying consistency. |
| 2 | `purchase_count_90d` | `~0.024` | Recent purchasing activity over the last 90 days strongly distinguishes active returning buyers from inactive accounts. |
| 3 | `purchase_count_365d` | `~0.024` | Purchase count over the previous year reflects an established, recurring buying habit. |
| 4 | `purchase_frequency_per_year` | `~0.022` | Higher annualized purchase frequency consistently pushes repeat-purchase probability upward. |
| 5 | `prior_total_spend` | `~0.018` | Cumulative historical spending captures long-term customer value and commitment. |
| 6 | `spend_365d` | `~0.018` | Total spending over the previous year reinforces the positive effect of sustained account activity. |
| 7 | `Total Desc_ Linha` | `~0.016` | Discounts applied to the transaction positively contribute when commercial incentives are present. |
| 8 | `prior_purchase_count` | `~0.014` | Total historical order count indicates customer familiarity and experience with placing orders. |
| 9 | `spend_90d` | `~0.012` | Recent 90-day spending provides additional signal on short-term purchasing momentum. |
| 10 | `prior_mean_gap_days` | `~0.012` | Longer average intervals between prior purchases (high values in red on the beeswarm) push repeat likelihood downward, while shorter gaps support return. |

#### Local Insights (SHAP & LIME) & Key Takeaways

- **Low-activity / non-repeat profile (`ID 10006908` — predicted probability `0.25` vs. base `0.60`):** Both SHAP and LIME highlight low recent order volume and long inter-purchase gaps as the main drivers pulling probability down:
  - **SHAP contributions:** `purchase_count_180d = 1.0` (`-0.035`), `purchase_frequency_per_year = 1.48` (`-0.033`), `prior_mean_gap_days = 301.0` (`-0.031`), `purchase_count_90d = 0.0` (`-0.031`), `purchase_count_365d = 1.0` (`-0.031`), `prior_total_spend = 199.33` (`-0.023`), `Total Desc_ Linha = 0.0` (`-0.021`), and `spend_365d = 42.07` (`-0.020`).
  - **LIME rules (`R² = 0.21`):** `purchase_count_180d <= 1.00` (`-0.056`), `purchase_frequency_per_year <= 2.57` (`-0.031`), `purchase_count_90d <= 0.00` (`-0.031`), `prior_mean_gap_days > 103.83` (`-0.027`), and `purchase_count_365d <= 1.00` (`-0.027`).

- **High-engagement / repeat-buyer profile (`ID 10007582` — predicted probability `0.99` vs. base `0.60`):** Strong order frequency across all historical windows pushes the prediction close to certainty:
  - **SHAP contributions:** `purchase_count_180d = 23.0` (`+0.089`), `purchase_count_90d = 10.0` (`+0.062`), `purchase_frequency_per_year = 51.28` (`+0.055`), `purchase_count_365d = 58.0` (`+0.054`), `prior_purchase_count = 212.0` (`+0.035`), `spend_365d = 15,352.53` (`+0.024`), `prior_total_spend = 45,705.29` (`+0.021`), and `spend_90d = 2,008.28` (`+0.013`), alongside a short `prior_mean_gap_days = 7.10` (`+0.01` on the waterfall plot).
  - **LIME rules (`R² = 0.53`):** `purchase_count_180d > 3.00` (`+0.095`), `purchase_count_90d > 2.00` (`+0.061`), `purchase_count_365d > 7.00` (`+0.058`), `purchase_frequency_per_year > 7.69` (`+0.055`), and `prior_total_spend > 21,469.14` (`+0.044`).

- **Consistent directional behavior across global and local views:** The `shap_beeswarm.png` confirms that higher order counts (`purchase_count_180d`, `purchase_count_90d`, `purchase_count_365d`), higher `purchase_frequency_per_year`, and higher spend/discounts shift predictions positively, whereas longer intervals (`prior_mean_gap_days` and `days_since_previous_purchase`) reduce repeat likelihood.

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
| **Stage 1: Classification** (`repeat_purchase_90d`) | **Purchase Frequency, Recency & Inter-Purchase Cadence** | `purchase_count_180d`, `purchase_count_90d`, `purchase_count_365d`, `purchase_frequency_per_year`, `prior_mean_gap_days` | Retention efforts could focus on customers with low recent order counts, lower purchase frequency, or longer gaps between purchases (`prior_mean_gap_days`), using targeted campaigns to encourage repeat orders. |
| **Stage 2: Regression** (`spend_next_90d`) | **Historical Spending & Purchase Value** | `spend_365d`, `purchase_frequency_per_year`, `spend_90d`, `prior_total_spend` | Sales teams could prioritise returning customers with higher historical spending and larger average purchases for account management and upselling opportunities. |

Overall, the results suggest that **purchase frequency, recent order activity, and purchase cadence are more relevant when predicting whether a customer will return, while historical spending and order value are more important when estimating how much returning customers will spend**.

---


## Setup & How to Run

### 1. Environment Setup
```bash
git clone <repository-url>
cd <repository-folder>

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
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
