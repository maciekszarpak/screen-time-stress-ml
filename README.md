# Machine Learning-Based Analysis of Screen Time Effects on Stress and Productivity

Code and results of the engineering thesis of **Maciej Szarpak** (Gdańsk University of Technology, Faculty of Electronics, Telecommunications and Informatics, Data Engineering).
Supervisor: dr inż. Karol Flisikowski.

The project looks for statistical associations between digital habits (screen time, phone unlocks, notifications, social media), lifestyle (sleep, physical activity) and self-reported stress. It trains two final models and shows them in an interactive dashboard:

- **regression**: estimates the stress level (scale 1-10),
- **classification**: estimates the probability of *high stress* (stress >= 7).

> **Important:** the dataset is synthetic. The results describe the dataset, not real people. The relations are associations, not causes, and no medical conclusion can be drawn from them. The dashboard is a research tool, not a diagnosis.


## 1. Data

| | |
|---|---|
| Dataset | Digital Lifestyle Benchmark Dataset (Tarek Masryo, 2025), licence CC BY 4.0 |
| Source / access date | https://huggingface.co/datasets/tarekmasryo/digital-lifestyle-benchmark-dataset (accessed 2026-12-10) |
| Size | 3500 rows, 24 columns (synthetic); 3477 rows after cleaning |
| Target (regression) | `stress_level`, 1-10 |
| Target (classification) | `stress_level >= 7` (about 33% of the people) |

Productivity (`productivity_score`) was also examined, but **no model predicted it better than the mean** (linear regression R² 0.006-0.012 on the deployable feature sets, the other models negative), so it is not modelled in the dashboard.

### Cleaning (`src/clean_and_features.py`)
- duplicates and missing values (none in this dataset),
- rows with sleep + screen time longer than 24 h (1 row),
- extreme values of the five usage and study variables (`device_hours_per_day`, `phone_unlocks`, `notifications_per_day`, `social_media_mins`, `study_mins`) by the IQR method with factor 3 (22 rows). The usual factor 1.5 would mark 468 rows (13.4%), including many valid values of heavy users, so it was not used. In total **23 rows are removed**,
- removed rows are saved with the reason in `results/cleaning/removed_rows.csv`,
- rows with social media time longer than the screen time (331 in the raw data, 312 after cleaning) are kept, because it is not known which variable is wrong,
- columns `id` and `high_risk_flag` are dropped. The way the flag was created is not documented, and it is related to several variables, so it could let a model learn how the data were generated (target leakage).

### Features
Derived features: `over_10h_screen_flag` (screen time > 10 h), `hours_over10` (hours above 10 h), `short_sleep_flag` (sleep < 6 h), `social_share` and `digital_load_index`. The last three are used only in the broad comparison set B, not in the final models.

Feature sets compared (the same sets for every model and every task):

| Set | Features | Content |
|---|---|---|
| A | 4 | screen time, phone unlocks, notifications, social media time |
| A + sleep | 5 | A + `sleep_hours` |
| A + sleep + activity | 6 | A + `sleep_hours`, `physical_activity_days` |
| D | 7 | A + `over_10h_screen_flag`, `sleep_hours`, `physical_activity_days` |
| D + hours_over10 | 8 | D + `hours_over10` |
| B | 12 | A + `study_mins`, `physical_activity_days`, `sleep_hours`, `sleep_quality`, `social_share`, `digital_load_index`, `short_sleep_flag`, `over_10h_screen_flag` |
| C (reference only) | 17 | B + anxiety, depression, happiness, focus and digital dependence scores |

Final feature sets:

| Task | Feature set | Features |
|---|---|---|
| Classification | **A + sleep (5)** | `device_hours_per_day`, `phone_unlocks`, `notifications_per_day`, `social_media_mins`, `sleep_hours` |
| Regression | **D + hours_over10 (8)** | `device_hours_per_day`, `phone_unlocks`, `notifications_per_day`, `social_media_mins`, `over_10h_screen_flag`, `sleep_hours`, `physical_activity_days`, `hours_over10` |

Psychological scores (anxiety, depression, happiness, focus, digital dependence) are **not** used as inputs. They are probably consequences of stress rather than causes. They appear only in the reference set C as a ceiling (ROC-AUC about 0.86, R² about 0.44).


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
  interpretation/             coefficients, permutation importance, SHAP, effect of screen time
  final_models/
    stress_regression.joblib  model used by the dashboard (stress 1-10)
    stress_binary.joblib      model used by the dashboard (risk of high stress)
src/
  eda_initial.py              first look at the data (types, missing values, distributions)
  clean_and_features.py       cleaning and new features
  eda_main.py                 main exploratory analysis and plots
  train_regression.py         regression: feature sets x models, saves the selected model
  train_binary.py             classification: feature sets x models, saves the selected model
  interpretation.py           coefficients, permutation importance (10 repeats), SHAP, effect of screen time
test/
  test_dashboard_logic.py     34 automatic tests of the dashboard logic
```


## 3. How to run

Python 3.12 is recommended.

```bash
python -m pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib streamlit plotly shap
```

The library versions used for the thesis are listed in Section 3.1 of the thesis.

Run everything **from the project folder** (the paths in the scripts are relative):

```bash
python src/eda_initial.py            # 1. first look at the raw data
python src/clean_and_features.py     # 2. cleaning + features -> data/processed/
python src/eda_main.py               # 3. exploratory analysis and plots
python src/train_regression.py       # 4. regression: comparison + selected model
python src/train_binary.py           # 5. classification: comparison + selected model
python src/interpretation.py         # 6. coefficients, permutation importance, SHAP
python test/test_dashboard_logic.py  # 7. tests
python -m streamlit run dashboard/app.py   # 8. dashboard
```

Random seeds are fixed (42 for the main split, 42 and 1-9 for the 10 splits), so the results can be reproduced.


## 4. Method

**Models** (the same settings for every feature set, fixed in advance and not tuned):

| Task | Models |
|---|---|
| Regression | Linear Regression, Decision Tree (depth 5), Random Forest (300 trees), XGBoost (200 trees, depth 3) |
| Classification | Logistic Regression, Decision Tree (depth 5), Random Forest (300 trees), XGBoost (200 trees, depth 3); `class_weight="balanced"` for all except XGBoost |

The tree-based models were not tuned, so tuned models could do slightly better than reported.

**Evaluation**
- Regression: R² and MAE on **10 random 80/20 splits** (seeds 42 and 1-9, mean +/- standard deviation), plus **5-fold cross validation** for the final feature set, compared with the baseline "always predict the mean of the training part".
- Classification: **ROC-AUC** on **10 random stratified 80/20 splits** (mean +/- standard deviation) as the main metric; F1, recall of the high-stress class and accuracy are secondary and depend on the 0.5 threshold. The accuracy of "nobody has high stress" is 0.67.
- The same splits are used for every feature set and model, so the comparison is fair.

**Choice of the final model (one-standard-error rule).** Only deployable sets (without the psychological scores) are eligible.
1. Find the combination of feature set and model with the best mean ROC-AUC (classification) or R² (regression).
2. Every combination that is not worse than the best one by more than one standard error (standard deviation over the splits divided by sqrt(10)) is treated as equally good.
3. Among them choose the one with the fewest features.

Classification: the best combination is logistic regression on D + hours_over10 (0.692); five combinations were within one standard error, and **A + sleep** (5 features) was chosen. Regression: **D + hours_over10** (8 features) with linear regression was the best, and no other combination was within one standard error.

The one-standard-error rule was proposed for cross-validation (Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*). Here it is applied to overlapping random splits, so the standard error is somewhat too small. The 10 h threshold was found on the whole dataset, and the same splits are used to choose and to report the results, so the reported values of the chosen models are slightly optimistic.

**Probability correction.** Classifiers trained with `class_weight="balanced"` overestimate the risk of the rarer class. The dashboard corrects the probability with the prior shift (it adds the log-odds of the real share of high stress, 33%). XGBoost is trained without weights and needs no correction. The correction does not change the ROC-AUC.

**Interpretation.** Coefficients of the standardized linear models, permutation importance (10 repeats on the test part), SHAP values (`shap.Explainer`, 300 people, background of 100 people, computed for the corrected risk) and the predicted stress on a grid of screen times.


## 5. Results

*(the numbers come from `results/train_binary/` and `results/train_regression/`, mean +/- standard deviation over 10 random splits)*

**Classification: high stress (set A + sleep, 5 features)**

| Model | ROC-AUC | F1 (high) | Recall (high) | Accuracy |
|---|---|---|---|---|
| Logistic Regression | **0.686 +/- 0.027** | 0.524 | 0.583 | 0.650 |
| XGBoost | 0.682 +/- 0.024 | 0.439 | 0.330 | 0.723 |
| Random Forest | 0.677 +/- 0.024 | 0.506 | 0.485 | 0.688 |
| Decision Tree | 0.676 +/- 0.025 | 0.501 | 0.454 | 0.702 |

ROC-AUC is the main metric. F1, recall and accuracy depend on the 0.5 threshold; the accuracy of "nobody has high stress" is 0.67, so accuracy alone says little (XGBoost has the highest accuracy, but finds only about a third of the high-stress people, because it is trained without class weights).

With logistic regression the sets A + sleep, A + sleep + activity, D, D + hours_over10 and B give ROC-AUC between 0.686 and 0.692, which is within one standard error. The reference set C with psychological scores reaches about 0.86 (an upper bound, not a usable model: the scores are probably consequences of stress).

**Regression: stress level 1-10 (set D + hours_over10, 8 features)**

| Model | R² | MAE |
|---|---|---|
| Linear Regression | **0.163 +/- 0.020** | **2.66 +/- 0.06** |
| XGBoost | 0.149 +/- 0.019 | 2.67 +/- 0.06 |
| Random Forest | 0.141 +/- 0.016 | 2.69 +/- 0.05 |
| Decision Tree | 0.132 +/- 0.025 | 2.70 +/- 0.06 |

The baseline "always predict the mean stress" has MAE = 3.04, so the best model reduces the typical error by about 0.4 points on the 1-10 scale. The 5-fold cross validation of the final set gives the same values for linear regression (R² 0.163, MAE 2.66); see `results/train_regression/cv5_regression_D_hours_over10_8.csv`.

**Main findings (associations in a synthetic dataset)**
- Stress is almost flat up to about 8 h of screen time and rises clearly above 10 h (mean stress 7.3 above 10 h against 4.5 below).
- Short sleep (under 6 h) is associated with higher stress; the effect flattens after about 8 h. Sleep has the strongest correlation with stress among the habits (-0.30).
- Screen time, notifications and sleep are the most important features in both tasks. Notifications are almost unrelated to screen time (correlation 0.01), so they carry extra information.
- Social media time alone is hardly related to stress (see `results/eda_plots/correlations_with_stress.csv`).
- The simple linear models are as good as the tree-based ones, and the broad set B is not better than the small sets.
- The models are weak: they explain only about 16% of the variation in stress and separate the high-stress group moderately (ROC-AUC about 0.69). They should be read as a hypothesis, not as proof.


## 6. Dashboard

The dashboard (`dashboard/app.py`) asks six questions (screen time, phone unlocks, notifications, social media time, sleep, days with physical activity). The classifier uses the first five; physical activity is used only by the stress estimate. It has five tabs:

1. **Prediction**: risk of high stress (gauge), estimated stress level with its typical range (+/- the mean absolute error, about 2.7 points; this is not a confidence interval and contains the real stress for about half of the people), SHAP contributions of the features, and the user's position relative to the dataset.
2. **Risk curve and what-if**: how the risk changes with screen time and a what-if scenario (less screen time, more sleep). Phone unlocks and social media time are scaled together with the screen time; notifications stay unchanged, because in the data they are not related to the screen time.
3. **Recommendations**: rules based on patterns in the data.
4. **Data and patterns**: correlations with stress and the scatter plot of screen time against stress.
5. **About the model**: the models used, the comparison tables of the feature sets and the limitations.

The dashboard warns about impossible inputs (for example sleep + screen time over 24 h) and about values outside the range of the data. For extreme inputs the stress estimate is an extrapolation of a linear model (clipped to 1-10), so the risk of high stress is the more reliable number. The what-if scenario shows how the prediction of the model changes, not the effect of changing the habits of a real person.


## 7. Limitations

- The dataset is synthetic and cross-sectional: the results show associations in this dataset only.
- The relations are correlational: it is not known whether screens raise stress or stressed people use screens more.
- The models explain about 16% of the variation in stress and are not reliable for single people.
- The 10 h threshold was found on the same data on which the models are evaluated, the repeated splits overlap, and the same splits were used to choose and to report the models, so the reported results are slightly optimistic. There is no separate test set.
- The threshold of 7 that defines high stress was not examined, and the hyperparameters of the tree-based models were fixed and not tuned.
- Anxiety scores contain outliers that were kept, because the scale is not documented.
- Rows with social media time longer than the screen time (331 in the raw data) were kept and are a known inconsistency of the data.
- Productivity cannot be predicted from these data.
- The what-if scenario is a simplification: the data do not show how the habits of one person would change.
- The dashboard was tested automatically, but not with users.


## 8. Licence and data

The code is part of an engineering thesis. The dataset is distributed under the CC BY 4.0 licence by its author (see Section 1).