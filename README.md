# Machine Learning-Based Analysis of Screen Time Effects on Stress and Productivity

Code and results of the engineering thesis of **Maciej Szarpak** (Gdańsk University of Technology, Faculty of Electronics, Telecommunications and Informatics, Data Engineering).
Supervisor: dr inż. Karol Flisikowski.

The project looks for statistical associations between digital habits (screen time, phone unlocks, notifications, social media), lifestyle (sleep, physical activity) and self-reported stress. It trains two models and shows them in an interactive dashboard:

- **regression**: estimates the stress level (scale 1-10),
- **classification**: estimates the probability of *high stress* (stress >= 7).

> **Important:** the dataset is synthetic. The results describe the dataset, not real people. The relations are associations, not causes, and no medical conclusion can be drawn from them. The dashboard is a research tool, not a diagnosis.


## 1. Data

| | |
|---|---|
| Dataset | Digital Lifestyle Benchmark Dataset (Tarek Masryo, 2025), licence CC BY 4.0 |
| Source / access date | *[add the link and the date of access]* |
| Size | 3500 rows, 24 columns (synthetic); 3477 rows after cleaning |
| Target (regression) | `stress_level`, 1-10 |
| Target (classification) | `stress_level >= 7` (about 33% of the people) |

Productivity was also examined, but **no model predicted it better than the mean** (R² about 0), so it is not modelled in the dashboard.

### Cleaning (`src/clean_and_features.py`)
- duplicates and missing values (none in this dataset),
- rows with sleep + screen time longer than 24 h,
- extreme values of the usage variables by the IQR method with factor 3 (22 rows with extreme social media time, 1 row with the 24 h rule: **23 rows removed**). The usual factor 1.5 would remove 13% of the rows, mostly people with high stress, so it was not used,
- removed rows are saved with the reason in `results/cleaning/removed_rows.csv`,
- columns `id` and `high_risk_flag` are dropped (the flag is almost a function of the other columns, i.e. data leakage).

### Features
Derived features: `over_10h_screen_flag` (screen time > 10 h), `hours_over10` (hours above 10 h), plus `social_share`, `digital_load_index` and `short_sleep_flag` (examined, but not used in the final models).

Final feature sets:

| Task | Feature set | Features |
|---|---|---|
| Classification | **D (7)** | `device_hours_per_day`, `phone_unlocks`, `notifications_per_day`, `social_media_mins`, `over_10h_screen_flag`, `sleep_hours`, `physical_activity_days` |
| Regression | **D + hours_over10 (8)** | the same 7 + `hours_over10` |

Psychological scores (anxiety, depression, happiness, focus, digital dependence) are **not** used as inputs. They are consequences of stress rather than causes. They are evaluated only as a reference ceiling (ROC-AUC about 0.86, R² about 0.44).


## 2. Project structure

```
dashboard/
  app.py                      Streamlit dashboard (the interface)
  dashboard_logic.py          predictions, what-if, SHAP, recommendations (no Streamlit inside)
data/
  raw/data.csv                original dataset
  processed/                  cleaned data with the new features
results/
  cleaning/                   removed rows with the reasons
  eda_initial/, eda_plots/    plots and tables of the exploratory analysis
  train_regression/           comparison of feature sets and models, tables for the regression
  train_binary/               the same for the classification
  final_models/
    stress_regression.joblib  model used by the dashboard (stress 1-10)
    stress_binary.joblib      model used by the dashboard (risk of high stress)
src/
  eda_initial.py              first look at the data (types, missing values, distributions)
  clean_and_features.py       cleaning and new features
  eda_main.py                 main exploratory analysis and plots
  train_regression.py         regression: feature sets x models, saves the selected model
  train_binary.py             classification: feature sets x models, saves the selected model
test/
  test_dashboard_logic.py     33 automatic tests of the dashboard logic
```



## 3. How to run

Python 3.12 is recommended.

```bash
python -m pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib streamlit plotly shap
```

Run everything **from the project folder** (the paths in the scripts are relative):

```bash
python src/eda_initial.py            # 1. first look at the raw data
python src/clean_and_features.py     # 2. cleaning + features -> data/processed/
python src/eda_main.py               # 3. exploratory analysis and plots
python src/train_regression.py       # 4. regression: comparison + selected model
python src/train_binary.py           # 5. classification: comparison + selected model
python test/test_dashboard_logic.py  # 6. tests
python -m streamlit run dashboard/app.py   # 7. dashboard
```

Random seeds are fixed (42 for the main split), so the results can be reproduced.


## 4. Method

**Models** (the same settings for every feature set, no hyperparameter tuning, because the differences between models are smaller than the noise between splits):

| Task | Models |
|---|---|
| Regression | Linear Regression, Decision Tree (depth 5), Random Forest, XGBoost |
| Classification | Logistic Regression, Decision Tree (depth 5), Random Forest, XGBoost; `class_weight="balanced"` for all except XGBoost |

**Evaluation**
- Regression: R² and MAE on **10 random 80/20 splits** (mean +/- standard deviation), plus **5-fold cross validation** for the final feature set, compared with the baseline "always predict the mean".
- Classification: **ROC-AUC** on **10 random stratified 80/20 splits** (mean +/- standard deviation) as the main metric; F1, recall of the high-stress class and accuracy are secondary and depend on the 0.5 threshold. The baseline accuracy "nobody has high stress" is 0.67.
- The same splits are used for every feature set and model, so the comparison is fair.

**Choice of the feature set.** Every candidate set (4, 5, 6, 7 and 8 features, plus broader reference sets B and C) is evaluated with every model. The differences between the deployable sets are smaller than one standard error, so the set is chosen by **parsimony and interpretability** (the one-standard-error rule: the simplest set not worse than the best one within noise), not by the highest number. Set D was chosen for classification, because it gives the same ROC-AUC as the 8-feature set, uses fewer features and avoids the collinearity of `hours_over10` with screen time.

**Probability correction.** Classifiers trained with `class_weight="balanced"` overestimate the risk of the rarer class. The dashboard corrects the probability with the prior shift (it adds the log-odds of the real share of high stress, 33%). XGBoost is trained without weights and needs no correction.


## 5. Results

*(the numbers come from `results/train_binary/` and `results/train_regression/`, mean +/- standard deviation over 10 random splits)*

**Classification: high stress (set D (7))**

| Model | ROC-AUC | F1 (high) | Recall (high) | Accuracy |
|---|---|---|---|---|
| Logistic Regression | **0.690 +/- 0.020** | 0.527 | 0.540 | 0.680 |
| XGBoost | 0.684 +/- 0.022 | 0.434 | 0.324 | 0.722 |
| Random Forest | 0.682 +/- 0.023 | 0.512 | 0.482 | 0.697 |
| Decision Tree | 0.676 +/- 0.018 | 0.500 | 0.448 | 0.705 |

ROC-AUC is the main metric. F1, recall and accuracy depend on the 0.5 threshold; the baseline accuracy of "nobody has high stress" is 0.67, so accuracy alone says little (XGBoost has the highest accuracy, but finds only about a third of the high-stress people, because it is trained without class weights).

With logistic regression the sets with 5, 6, 7 and 8 features give ROC-AUC between 0.686 and 0.692, which is within the noise. The reference set with psychological scores reaches about 0.86 (an upper bound, not a usable model: the scores are consequences of stress).

**Regression: stress level 1-10 (set D + hours_over10)**

| Model | R² | MAE |
|---|---|---|
| Linear Regression | **0.163 +/- 0.020** | **2.66 +/- 0.06** |
| XGBoost | 0.149 +/- 0.019 | 2.67 +/- 0.06 |
| Random Forest | 0.141 +/- 0.016 | 2.69 +/- 0.05 |
| Decision Tree | 0.132 +/- 0.025 | 2.70 +/- 0.06 |

The baseline "always predict the mean stress" has MAE = 3.04, so the best model reduces the typical error by about 0.4 points on the 1-10 scale. The 5-fold cross validation of the final set is in `results/train_regression/cv5_regression_D_hours_over10_8.csv`.

**Main findings (associations in a synthetic dataset)**
- Stress is almost flat up to about 8 h of screen time and rises clearly above 10 h.
- Short sleep (under 6 h) is associated with higher stress; the effect flattens after about 8 h.
- Social media time alone is hardly related to stress (see `results/eda_plots/correlations_with_stress.csv`).
- The models are weak: they explain only about 16% of the variation in stress and separate the high-stress group moderately (ROC-AUC about 0.69). They should be read as a hypothesis, not as proof.


## 6. Dashboard

The dashboard (`dashboard/app.py`) has five tabs:

1. **Prediction**: risk of high stress (gauge), estimated stress level with the typical error, SHAP contributions of the features, and the user's position relative to the dataset.
2. **Risk curve and what-if**: how the risk changes with screen time (the other habits are scaled together with it) and a what-if scenario (less screen time, more sleep).
3. **Recommendations**: rules based on patterns in the data.
4. **Data and patterns**: correlations with stress and the scatter plot of screen time against stress.
5. **About the model**: the models used, the comparison tables of the feature sets and the limitations.

The dashboard warns about impossible inputs (for example sleep + screen time over 24 h) and about values outside the range of the data. For extreme inputs the stress estimate is an extrapolation of a linear model (clipped to 1-10), so the risk of high stress is the more reliable number.


## 7. Limitations

- The dataset is synthetic and cross-sectional: the results show associations in this dataset only.
- The relations are correlational: it is not known whether screens raise stress or stressed people use screens more.
- The models explain about 16% of the variation in stress.
- Anxiety scores contain outliers that were kept, because the scale is not documented.
- Rows with social media time longer than the screen time (331) were kept and are a known inconsistency of the data.
- Productivity cannot be predicted from these data.



## 8. Licence and data

The code is part of an engineering thesis. The dataset is distributed under the CC BY 4.0 licence by its author (see Section 1).
