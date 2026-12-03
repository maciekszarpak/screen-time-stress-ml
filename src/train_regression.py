import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor  # a separate package (python -m pip install xgboost)
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

DATA_PATH = "data/processed/data_clean_features.csv"
OUT_DIR = "results/train_regression"      # comparison tables and plots
FINAL_DIR = "results/final_models"        # only the two final models (regression + binary)
FINAL_MODEL = "stress_regression.joblib"
TARGET = "stress_level"
N_SPLITS = 10       
MAIN_SEED = 42       
CV_SET = "D + hours_over10 (8)"   
CV_FOLDS = 5
FORCE_SET = None     
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

# feature sets
A = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins"]
B = A + ["study_mins", "physical_activity_days", "sleep_hours", "sleep_quality",
         "social_share", "digital_load_index", "short_sleep_flag", "over_10h_screen_flag"]
C = B + ["anxiety_score", "depression_score", "happiness_score", "focus_score", "digital_dependence_score"]

# name -> (features, deployable?)
candidate_sets = {
    "A: screen and phone (4)":           (A, True),
    "A + sleep (5)":                     (A + ["sleep_hours"], True),
    "A + sleep + activity (6)":          (A + ["sleep_hours", "physical_activity_days"], True),
    "D (7)":                             (A + ["over_10h_screen_flag", "sleep_hours", "physical_activity_days"], True),
    "D + hours_over10 (8)":              (A + ["over_10h_screen_flag", "hours_over10", "sleep_hours",
                                               "physical_activity_days"], True),
    "B: broad behaviour (12, reference)": (B, False),
    "C: B + psychological (17, reference)": (C, False),
}

df = pd.read_csv(DATA_PATH)
y = df[TARGET]
print(f"Rows: {len(df)}, sets: {len(candidate_sets)}, splits: {N_SPLITS}")
print()


def make_models():
    """Fresh (untrained) models."""
    return {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "DecisionTree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=0),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                                random_state=0, n_jobs=-1),
    }


# the same splits for every set and model; the first one is the main split (seed 42), the others use seeds 1, 2, ...
seeds = [MAIN_SEED] + list(range(1, N_SPLITS))
splits = [train_test_split(df.index, test_size=0.2, random_state=s) for s in seeds]

# 1. every set x every model on all splits
scores = {}   # (set, model, metric) -> list of N_SPLITS values
for set_name, (cols, _) in candidate_sets.items():
    for tr, te in splits:
        # baseline = always predict the mean stress of the training part (R2 = 0 by definition)
        baseline_mae = mean_absolute_error(y[te], np.full(len(te), y[tr].mean()))
        for model_name, model in make_models().items():
            model.fit(df.loc[tr, cols], y[tr])
            pred = model.predict(df.loc[te, cols])
            scores.setdefault((set_name, model_name, "r2"), []).append(r2_score(y[te], pred))
            scores.setdefault((set_name, model_name, "mae"), []).append(mean_absolute_error(y[te], pred))
            scores.setdefault((set_name, model_name, "baseline_mae"), []).append(baseline_mae)
    print("done:", set_name)

rows = []
for set_name, (cols, deployable) in candidate_sets.items():
    for model_name in make_models():
        row = {"set": set_name, "n_features": len(cols), "deployable": deployable, "model": model_name}
        for metric in ["r2", "mae", "baseline_mae"]:
            row[metric + "_mean"] = np.mean(scores[(set_name, model_name, metric)])
            row[metric + "_std"] = np.std(scores[(set_name, model_name, metric)])
        rows.append(row)
table = pd.DataFrame(rows)

# 2. the choice 
eligible = table[table["deployable"]]
if FORCE_SET is not None:
    eligible = eligible[eligible["set"] == FORCE_SET]
best = eligible.loc[eligible["r2_mean"].idxmax()]
limit = best["r2_mean"] - best["r2_std"] / np.sqrt(N_SPLITS)   # best minus one standard error
if FORCE_SET is None:
    equal = eligible[eligible["r2_mean"] >= limit]
    chosen = equal.sort_values(["n_features", "r2_mean"], ascending=[True, False]).iloc[0]
else:
    equal = None
    chosen = best
table["chosen"] = (table["set"] == chosen["set"]) & (table["model"] == chosen["model"])
# label for the file names = the name of the chosen set without special characters: "D (7)" -> "D_7"
FILE_LABEL = re.sub(r"[^A-Za-z0-9]+", "_", chosen["set"]).strip("_")
table.round(4).to_csv(f"{OUT_DIR}/compare_sets_regression.csv", index=False)

# 3. printout: rows = sets, columns = models, values = mean R2
pivot = table.pivot(index="set", columns="model", values="r2_mean")
pivot = pivot.loc[list(candidate_sets.keys()), list(make_models().keys())]
print()
print(f"Mean test R2 over {N_SPLITS} splits (0 = as good as always predicting the mean):")
print(pivot.round(3).to_string())
print()
print(f"Highest mean R2 (deployable): {best['set']} + {best['model']} = {best['r2_mean']:.3f}")
if equal is not None:
    print(f"Equally good (R2 at least {limit:.3f}): {len(equal)} combinations")
print(f"CHOSEN: {chosen['set']} + {chosen['model']}: R2 = {chosen['r2_mean']:.3f} +/- {chosen['r2_std']:.3f}, "
      f"MAE = {chosen['mae_mean']:.2f} (baseline {chosen['baseline_mae_mean']:.2f})"
      + ("  (forced set)" if FORCE_SET else "  (fewest features among the equally good)"))
print()

plt.figure(figsize=(9, 6))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGn", vmin=0)
plt.title("Test R2 for stress: feature sets x models")
plt.ylabel("")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/compare_sets_regression_heatmap.png", dpi=120)
plt.close()

# 4. the chosen set: table for all models 
features = candidate_sets[chosen["set"]][0]
own = table[table["set"] == chosen["set"]].sort_values("r2_mean", ascending=False)
out = own.rename(columns={"r2_mean": "test_r2", "r2_std": "test_r2_std", "mae_mean": "test_mae",
                          "mae_std": "test_mae_std"})
out[["model", "test_r2", "test_r2_std", "test_mae", "test_mae_std", "baseline_mae_mean"]].round(4).to_csv(
    f"{OUT_DIR}/results_regression_{FILE_LABEL}.csv", index=False)
print(f"Metrics of all models on the chosen set ({chosen['set']}):")
print(f"{'model':20s} {'R2':>16s} {'MAE':>16s}")
for _, r in own.iterrows():
    print(f"{r['model']:20s} {r['r2_mean']:.3f} +/- {r['r2_std']:.3f}   {r['mae_mean']:.3f} +/- {r['mae_std']:.3f}")
print(f"Baseline MAE (always the mean) = {chosen['baseline_mae_mean']:.3f}")
print()

# 5. the saved model and the plot 
tr, te = splits[0]
model = make_models()[chosen["model"]]
model.fit(df.loc[tr, features], y[tr])
pred = model.predict(df.loc[te, features])
plt.figure(figsize=(6, 6))
plt.scatter(y[te], pred, alpha=0.3, s=12)
plt.plot([1, 10], [1, 10], "k--", label="perfect prediction")
plt.xlabel("real stress level")
plt.ylabel("predicted stress level")
plt.title(f"{chosen['model']} on {chosen['set']} (main split, R2 = {r2_score(y[te], pred):.2f})")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pred_vs_actual_{FILE_LABEL}.png", dpi=120)
plt.close()


# the final model goes to its own folder, together with the list of features (the dashboard needs the order)
joblib.dump({"model": model, "features": features, "name": chosen["model"], "feature_set": chosen["set"]},
            f"{FINAL_DIR}/{FINAL_MODEL}")
print("Features of the saved model:", features)
print(f"Saved in {OUT_DIR}: results_regression_{FILE_LABEL}.csv, pred_vs_actual_{FILE_LABEL}.png, "
      f"compare_sets_regression.csv, compare_sets_regression_heatmap.png")
print(f"Final model: {FINAL_DIR}/{FINAL_MODEL}")

# 6. extra check: 5-fold cross validation, ONLY for the set CV_SET (D + hours_over10)
cv_cols = candidate_sets[CV_SET][0]
kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=MAIN_SEED)
cv_rows = []
for model_name, model in make_models().items():
    res = cross_validate(model, df[cv_cols], y, cv=kfold,
                         scoring={"r2": "r2", "mae": "neg_mean_absolute_error"})
    cv_rows.append({"model": model_name,
                    "cv_r2_mean": res["test_r2"].mean(), "cv_r2_std": res["test_r2"].std(),
                    "cv_mae_mean": -res["test_mae"].mean(), "cv_mae_std": res["test_mae"].std()})
cv = pd.DataFrame(cv_rows).sort_values("cv_r2_mean", ascending=False)
CV_LABEL = re.sub(r"[^A-Za-z0-9]+", "_", CV_SET).strip("_")
cv.round(4).to_csv(f"{OUT_DIR}/cv5_regression_{CV_LABEL}.csv", index=False)
print()
print(f"{CV_FOLDS}-fold cross validation on {CV_SET}:")
print(f"{'model':20s} {'R2':>16s} {'MAE':>16s}")
for _, r in cv.iterrows():
    print(f"{r['model']:20s} {r['cv_r2_mean']:.3f} +/- {r['cv_r2_std']:.3f}   "
          f"{r['cv_mae_mean']:.3f} +/- {r['cv_mae_std']:.3f}")
print(f"Saved: {OUT_DIR}/cv5_regression_{CV_LABEL}.csv")
