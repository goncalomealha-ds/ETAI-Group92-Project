# Repeat Purchase & 90-Day Customer Spend Prediction

A two-stage machine learning pipeline and interactive Streamlit application designed to predict whether a customer will make a repeat purchase within **90 days** (`repeat_purchase_90d`) and estimate their **expected spend** over that window (`spend_next_90d`).

---

## Group Information

| Member Name | Student ID | Role / Responsibilities |
| :--- | :--- | :--- |
| Darija Avramoska | 20260488 | Data Understanding & Preparation |
| Gonçalo Mealha| 20260565 | Modeling, Tuning & Evaluation |
| Lara Monteiro | 20260496 | Explainability & Streamlit App |
| Lucas Rocha | 20260526 | Explainability & Streamlit App |

---

## Project Overview & Datasets

### Business Problem
Accurately anticipating customer retention and short-term revenue enables targeted commercial actions, better inventory planning, and proactive churn prevention. Rather than treating spend prediction as a single zero-inflated regression problem, this project models customer behavior in two sequential stages:
1. **Stage 1 — Classification (`repeat_purchase_90d`):** Predicts the probability that a customer will purchase again within the next 90 days.
2. **Stage 2 — Regression (`spend_next_90d`):** Estimates the conditional spend over the next 90 days, trained exclusively on repeat buyers (`repeat_purchase_90d == 1`). The final expected spend combines both stages ($\text{Expected Spend} = \hat{y}_{\text{reg}} \times \hat{y}_{\text{clf}}$), ensuring non-repeat predictions yield `0.00 €`.

### Datasets Used
* **`data/train.csv`:** Historical transaction and customer behavioral records used for training, cross-validation, and hyperparameter tuning.
* **`data/test.csv`:** Hold-out transaction records used to generate final classification and expected-spend predictions.
* **`data/clientes.csv`:** Customer-level master metadata (`customer_id`, `customer_since_year`, `commercial_region`) merged during preparation.

---

## Repository Structure

```text
├── config.yaml                  # Central configuration (paths, features, CV, models, tuning)
├── main.py                      # End-to-end training, CV/tuning, evaluation & artifact generation
├── app.py                       # Interactive Streamlit app for simulation & LIME explanations
├── requirements.txt             # Python dependencies
├── data/                        # Raw datasets (train.csv, test.csv, clientes.csv)
├── models/                      # Saved production models (clf_model.joblib, reg_model.joblib)
├── results/                     # Scoreboards (runs.csv, runs_summary.csv) & submission files
└── src/
    ├── data.py                  # Dataset loading and initial merging
    ├── preparation.py           # Business rules, sentinel cleaning, winsorization & feature prep
    ├── preprocessing.py         # Encoding, scaling, imputation & feature/target splitting
    ├── classification.py        # Classification pipeline builder
    ├── regression.py            # Regression pipeline builder
    ├── tuning.py                # Optuna hyperparameter tuning & nested cross-validation
    ├── evaluate.py              # Scorers, CV evaluation & out-of-fold reporting
    ├── results.py               # Scoreboard logging, run summaries & submission export
    └── explainability.py        # Feature importance & local LIME explanations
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
* **Target Separation:** Features and targets are split independently for classification (`repeat_purchase_90d`) and regression (`spend_next_90d`), with regression training restricted to repeat buyers (`y_train_clf == 1`).
* **Missing Value Imputation:** Uses `imputation.strategy: "constant"` with `fill_value: -1` (or `"passthrough"` when configured for models that natively handle missing values).
* **Encoding & Scaling:** Configurable categorical encoding (`onehot` or `ordinal`) and numeric scaling (`robust` by default, or `standard`, `minmax`, `none`) inside the scikit-learn pipeline.
* **Feature Selection:** Supports optional voting-based feature selection (`min_votes: 2` when `enabled: true`) per task so only features with consensus support across selectors are retained.

### 3. Validation Strategy & Hyperparameter Tuning (`src/tuning.py` & `src/evaluate.py`)

* **Time-Series Validation (TimeSeriesSplit):** Evaluation and tuning use chronological splits (`TimeSeriesSplit`) on data ordered by purchase_date to prevent temporal leakage (ensuring future transactions never inform past predictions).

* **Hyperparameter Tuning with Optuna:** Models are tuned independently for classification (optimizing f1-score) and regression (optimizing neg_root_mean_squared_error) using Optuna search spaces and cross-validation, with deterministic seeding (random_state) for reproducible runs.

---

## Model Results

Models are evaluated via out-of-fold cross-validation (`TimeSeriesSplit` across training folds) using task-specific metrics:
- **Classification (`repeat_purchase_90d`):** Selected by **`f1`** (`0.5` decision threshold) and tracked alongside **`roc_auc`**, **`accuracy`**, **`precision`**, and **`recall`**.
- **Regression (`spend_next_90d` on repeat buyers):** Selected by **`neg_root_mean_squared_error`** (reported as positive **RMSE**) and tracked alongside **MAE** and **$R^2$**.

### Classification (`repeat_purchase_90d` — Selection Metric: `f1`)

| Model | Tuned | Feature Selection | CV F1 (Mean ± Std) | ROC-AUC | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | No | `min_votes 2` | 0.7250 ± 0.0370 | 0.7850 | 0.7100 | 0.7710 | 0.6890 |
| Logistic Regression | Yes | `min_votes 2` | 0.7422 ± 0.0206 | 0.7763 | 0.7093 | 0.7382 | 0.7482 |
| Decision Tree | No | `min_votes 2` | 0.6160 ± 0.0360 | 0.5740 | 0.5790 | 0.6300 | 0.6040 |
| Decision Tree | Yes | `min_votes 2` | 0.7333 ± 0.0128 | 0.7589 | 0.7054 | 0.7485 | 0.7230 |
| Random Forest | No | `min_votes 2` | 0.7220 ± 0.0270 | 0.7490 | 0.6890 | 0.7260 | 0.7200 |
| Random Forest | Yes | `min_votes 2` | 0.7500 ± 0.0185 | 0.7835 | 0.7142 | 0.7370 | 0.7656 |
| Oblique Random Forest | No | `min_votes 2` | 0.7370 ± 0.0150 | 0.7650 | 0.6970 | 0.7210 | 0.7550 |
| **Oblique Random Forest** | **Yes** | **`min_votes 2`** | **0.7500 ± 0.0239** | **0.7822** | **0.7000** | **0.7038** | **0.8038** |
| AdaBoost | No | `min_votes 2` | 0.7330 ± 0.0220 | 0.7700 | 0.7040 | 0.7450 | 0.7270 |
| AdaBoost | Yes | `min_votes 2` | 0.7340 ± 0.0171 | 0.7695 | 0.7017 | 0.7387 | 0.7331 |
| Gradient Boosting | No | `min_votes 2` | 0.7070 ± 0.0170 | 0.7510 | 0.6820 | 0.7370 | 0.6850 |
| Gradient Boosting | Yes | `min_votes 2` | 0.7369 ± 0.0174 | 0.7820 | 0.6963 | 0.7213 | 0.7611 |
| HistGradientBoosting | No | `min_votes 2` | 0.7220 ± 0.0240 | 0.7560 | 0.6870 | 0.7220 | 0.7250 |
| HistGradientBoosting | Yes | `min_votes 2` | 0.7405 ± 0.0225 | 0.7821 | 0.7073 | 0.7381 | 0.7468 |
| XGBoost | No | `min_votes 2` | 0.7030 ± 0.0210 | 0.7330 | 0.6680 | 0.7070 | 0.7010 |
| XGBoost | Yes | `min_votes 2` | 0.7382 ± 0.0191 | 0.7827 | 0.7050 | 0.7369 | 0.7431 |

### Regression (`spend_next_90d` on Repeat Buyers — Selection Metric: `neg_root_mean_squared_error`)

| Model | Tuned | Feature Selection | CV RMSE (Mean ± Std) | MAE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | No | `min_votes 2` | 2742.3120 ± 255.8050 | 1792.2003 | -0.2755 |
| Decision Tree | Yes | `min_votes 2` | *NA* | *NA* | *NA* |
| Random Forest | No | `min_votes 2` | 1995.632 ± 173.422 | 1373.0157 | 0.3252 |
| **Random Forest** | **Yes** | **`min_votes 2`** | **1872.2997 ± 160.5926** | **1234.2213** | **0.4061** |
| Oblique Random Forest | No | `min_votes 2` | 1883.8760 ± 157.7880 | 1283.3444 | 0.3989 |
| Oblique Random Forest | Yes | `min_votes 2` | 1899.4082 ± 176.7720 | 1259.8961 | 0.3881 |
| AdaBoost | No | `min_votes 2` | 2291.9540 ± 279.1770 | 1884.0760 | 0.1047 |
| AdaBoost | Yes | `min_votes 2` | 1982.8900 ± 190.9961 | 1389.3218 | 0.3328 |
| Gradient Boosting | No | `min_votes 2` | 2008.9880 ± 212.8670 | 1344.3968 | 0.3141 |
| Gradient Boosting | Yes | `min_votes 2` | 1916.9664 ± 205.9046 | 1267.3163 | 0.3753 |
| HistGradientBoosting | No | `min_votes 2` | 2056.3630 ± 253.5230 | 1331.8281 | 0.2791 |
| HistGradientBoosting | Yes | `min_votes 2` | 1916.8924 ± 184.5497 | 1259.6292 | 0.3765 |
| XGBoost | No | `min_votes 2` | 2121.5470 ± 193.6663 | 1388.3790 | 0.2368 |
| XGBoost | Yes | `min_votes 2` | 1909.2257 ± 182.5730 | 1251.1963 | 0.3816 |

### Best Models Analysis

- **Classification (`Oblique Random Forest`, Tuned):** Achieves `0.7500 ± 0.0239` CV F1 and `0.7822` ROC-AUC, pairing linear combinations of features with strong recall (`0.8038`) so repeat buyers are rarely missed. Across the 5,370 out-of-fold samples evaluated at threshold `0.5` (`1330` TN, `1021` FP, `590` FN, `2429` TP), performance differs noticeably between classes:
  - **Class `1` (repeat buyer, `3019` observations):** Stronger overall detection with **precision `0.70`**, **recall `0.80`**, and **F1-score `0.75`**.
  - **Class `0` (non-repeat buyer, `2351` observations):** Lower recall (`0.57`) and F1 (`0.62`) alongside **precision `0.69`**, reflecting more false positives (`1021`) when predicting non-returning customers at the `0.5` cutoff.
- **Regression (`Random Forest`, Tuned):** Leads on `spend_next_90d` among repeat buyers with **CV RMSE `1872.2997 ± 160.5926`**, **MAE `1234.2213`**, and **$R^2$ `0.4061`**, outperforming untuned Random Forest (`1995.632` RMSE, `0.3252` $R^2$) and both Oblique Random Forest variants (`1883.8760` untuned and `1899.4082` tuned RMSE). Hyperparameter tuning substantially reduces both average error and absolute deviation while explaining over 40% of variance in repeat-buyer spend despite heavy-tailed customer order amounts.

---

## Configuration (`config.yaml`)

Key sections in `config.yaml`:
* **`data` & `preparation`:** File paths (`train.csv`, `test.csv`, `clientes.csv`), target names, date column (`purchase_date`), columns to drop, sentinel thresholds, and winsorization settings.
* **`preprocessing`:** `encoder` (`onehot` / `ordinal`), `scaler` (`robust` / `standard` / `minmax` / `none`), `imputation`, and feature lists (`numeric_features`, `categorical_features`).
* **`cross_validation`:** Validation strategy (`timeseries`, `kfold`, `stratified_kfold`), `n_splits`, and `random_state`.
* **`classification` & `regression`:** Active model `type`, base `params`, and task-level `selection` (`enabled`, `min_votes`).
* **`classification_tuning` & `regression_tuning`:** Independent Optuna settings (`enabled`, `n_trials`, `n_splits`, `n_jobs`, `random_state`, and model-specific `search_spaces`).
* **`output`:** Paths for `clf_model_path`, `reg_model_path`, `submission_path`, `regression_predictions_path`, and scoreboards.

---

## Explainability Analysis (SHAP & LIME)

To better understand the predictions made by both stages of the two-step pipeline, we used two complementary explainability methods. **SHAP** was used to identify the features that have the greatest overall influence on the model's predictions, while **LIME** helped explain individual predictions across randomly sampled observations (`random_state=42`). All the results are available in `results/explainability/explainability_summary.txt`.

### 1. Classification (`repeat_purchase_90d`) — What Influences the Likelihood of a Customer Returning?

#### Top Global Drivers (SHAP)

| Rank | Feature | Mean SHAP | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `purchase_count_180d` | `0.0338` | Purchase volume over the previous six months is the strongest predictor, capturing medium-term engagement and repeat buying consistency. |
| 2 | `purchase_frequency_per_year` | `0.0230` | Customers who purchase more frequently tend to have a higher likelihood of buying again within 90 days. |
| 3 | `purchase_count_90d` | `0.0209` | The number of purchases in the previous 90 days captures recent purchasing activity. |
| 4 | `purchase_count_365d` | `0.0171` | The number of purchases made over the previous year reflects an established purchasing history. |
| 5 | `spend_365d` | `0.0159` | Total spending over the previous year provides an indication of the customer's overall purchasing activity. |
| 6 | `prior_total_spend` | `0.0121` | Cumulative historical spending reflects long-term customer commitment and value. |
| 7 | `prior_purchase_count` | `0.0117` | Total prior purchase count indicates how experienced the customer is with placing orders. |
| 8 | `Total Desc_ Linha` | `0.0106` | Discounts applied to the current transaction also influence the likelihood of a future purchase. |
| 9 | `days_since_previous_purchase` | `0.0085` | The time since the previous purchase helps identify whether the customer is still actively purchasing. |
| 10 | `spend_velocity_90d` | `0.0055` | Recent spending momentum helps distinguish accelerating buyers from slowing accounts. |

#### Local Insights (LIME) & Key Takeaways

- **Clear contrast between low-frequency and high-frequency buyers:** Across the randomly sampled observations (`original_index` 1726, 2963, and 4761), LIME captures both ends of customer behavior. For lower-activity customers (`original_index` 1726 and 2963), low or moderate values of `purchase_count_180d` (`<= -0.50`, weight `-0.0566`; `-0.50 < ... <= 0.00`, weight `-0.0203`), `purchase_frequency_per_year` (`<= -0.38`, weight `-0.0362` to `-0.0377`), `spend_365d` (`<= -0.28`, weight `-0.0211` to `-0.0221`), `purchase_count_90d`, and `purchase_count_365d` consistently lowered predicted repeat probability.

- **High engagement strongly boosts repeat likelihood:** Conversely, for the high-activity customer (`original_index` 4761), strong values across the same core drivers—`purchase_count_180d > 0.50` (`+0.0882`), `purchase_frequency_per_year > 0.62` (`+0.0672`), `purchase_count_90d > 0.50` (`+0.0548`), `purchase_count_365d > 0.67` (`+0.0477`), `spend_365d > 0.72` (`+0.0424`), `prior_total_spend > 0.74` (`+0.0380`), and `prior_purchase_count > 0.65` (`+0.0368`)—strongly pushed the prediction toward repeat purchase.

- **Commercial context reinforces frequency signals:** Line-level discounts (`Total Desc_ Linha`) shifted predictions in line with customer activity (`<= -0.14` contributing `-0.0123` to `-0.0147` for `original_index` 1726 and 2963, while `> 0.86` contributed `+0.0262` for `original_index` 4761), confirming that commercial terms complement order frequency and volume.

---

### 2. Regression (`spend_next_90d` on Repeat Buyers) — What Influences Future Spending?

#### Top Global Drivers (SHAP)

| Rank | Feature | Mean SHAP (€) | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `spend_365d` | `353.00` | Spending over the previous year is the strongest predictor of future spending, reflecting the customer's overall purchasing level. |
| 2 | `prior_max_purchase_value` | `175.05` | The highest historical purchase value helps distinguish customers who typically place larger orders. |
| 3 | `spend_180d` | `159.69` | Spending over the previous six months provides information about the customer's more recent spending patterns. |
| 4 | `spend_90d` | `157.81` | Spending over the previous three months reflects recent purchasing activity and current demand. |
| 5 | `prior_total_spend` | `137.66` | Total historical spending provides additional information about the customer's overall value. |
| 6 | `prior_std_purchase_value` | `83.53` | Variability in previous purchase values helps identify customers with more irregular or less predictable spending patterns. |
| 7 | `purchase_frequency_per_year` | `82.87` | Customers who purchase more frequently may generate higher spending over the next 90 days. |
| 8 | `purchase_count_180d` | `69.52` | The number of purchases over the previous six months complements the spending-related features. |
| 9 | `commercial_region_Region RG24: We Will See Later` | `69.38` | Differences between commercial regions may help explain variations in customer spending. |
| 10 | `prior_mean_purchase_value` | `65.71` | The average value of previous purchases helps estimate how much the customer is likely to spend in future transactions. |

#### Local Insights (LIME) & Key Takeaways

- **Historical spending windows and order ceilings drive upward and downward shifts:** Across the randomly sampled repeat buyers (`original_index` 1515, 2930, and 5857), LIME illustrates how distinct spending profiles are priced:
  - **High-spend repeat buyer (`original_index` 5857):** Elevated `spend_365d > 0.64` (`+1220.03`), `spend_180d > 0.67` (`+606.86`), `prior_max_purchase_value > 0.58` (`+508.51`), `prior_total_spend > 0.71` (`+422.83`), `prior_std_purchase_value > 0.55` (`+193.50`), and `prior_mean_purchase_value > 0.44` (`+144.47`) substantially increased predicted 90-day spend.
  - **Mixed recent-momentum buyer (`original_index` 1515):** Strong recent spend and frequency (`spend_180d > 0.67` with `+610.34`, `spend_90d > 0.70` with `+528.67`, `purchase_frequency_per_year > 0.63` with `+293.18`, `purchase_count_180d > 0.50` with `+233.84`, and `customer_tenure_days <= -0.43` with `+168.73`) offset moderate historical order ceilings (`prior_max_purchase_value <= 0.00` with `-184.25` and `prior_total_spend <= 0.00` with `-181.20`).
  - **Lower-spend repeat buyer (`original_index` 2930):** Low values across `spend_365d <= -0.36` (`-610.68`), `spend_180d <= -0.33` (`-297.02`), `prior_max_purchase_value <= -0.42` (`-221.64`), `-0.30 < spend_90d <= 0.00` (`-198.12`), `prior_total_spend <= -0.29` (`-169.48`), `purchase_count_180d <= 0.00` (`-133.14`), and `purchase_frequency_per_year <= -0.37` (`-116.48`) pulled predicted spend downward.

- **Commercial region acts as a consistent baseline adjustment:** Across all three sampled observations, `commercial_region_Region RG24: We Will See Later <= 0.00` exerted a negative local contribution (`-766.40` to `-802.60`), reflecting regional baseline differences in spend levels.

---

### 3. Overall Findings: Different Factors Drive Each Stage

The explainability results show that the two models rely on different aspects of customer behaviour, which is consistent with the objectives of each stage.

| Stage | Main Behavioural Factors | Most Important Features | Business Implications |
| :--- | :--- | :--- | :--- |
| **Stage 1: Classification** (`repeat_purchase_90d`) | **Purchase Frequency & Recency** | `purchase_count_180d`, `purchase_frequency_per_year`, `purchase_count_90d`, `purchase_count_365d` | Retention efforts could focus on customers with low recent order counts, lower purchase frequency, or longer gaps since their last purchase, using targeted campaigns to encourage them to return. |
| **Stage 2: Regression** (`spend_next_90d`) | **Historical Spending & Purchase Value** | `spend_365d`, `prior_max_purchase_value`, `spend_180d`, `spend_90d` | Sales teams could prioritise customers with higher historical spending and larger peak/average purchases for account management and upselling opportunities. |

Overall, the results suggest that **purchase frequency and recency are more relevant when predicting whether a customer will return, while historical spending and purchase value are more important when estimating how much returning customers will spend**.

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

### 3. Run Explainability (`src/explainability.py`)
Loads the saved `.joblib` models to compute feature importances, SHAP explanations, and local LIME explanations, saving the summary report to `results/explainability/explainability_summary.txt`:

```bash
 python -m src.explainability
```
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
