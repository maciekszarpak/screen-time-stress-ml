import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor  
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

DATA_PATH = "data/processed/data_clean_features.csv"
OUT_DIR = "results/train_productivity"
TARGET = "productivity_score"
N_SPLITS = 10        
MAIN_SEED = 42       
MIN_R2 = 0.02      
os.makedirs(OUT_DIR, exist_ok=True)

#  feature sets; B and C are only references
A = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins"]
B = A + ["study_mins", "physical_activity_days", "sleep_hours", "sleep_quality",
         "social_share", "digital_load_index", "short_sleep_flag", "over_10h_screen_flag"]
C = B + ["anxiety_score", "depression_score", "happiness_score", "focus_score", "digital_dependence_score"]
candidate_sets = {
    "A: screen and phone (4)":              A,
    "A + sleep (5)":                        A + ["sleep_hours"],
    "A + sleep + activity (6)":             A + ["sleep_hours", "physical_activity_days"],
    "D (7)":                                A + ["over_10h_screen_flag", "sleep_hours", "physical_activity_days"],
    "D + hours_over10 (8)":                 A + ["over_10h_screen_flag", "hours_over10", "sleep_hours",
                                                 "physical_activity_days"],
    "B: broad behaviour (12, True)":   B,
    "C: B + psychological (17, reference)": C,
}

df = pd.read_csv(DATA_PATH)
y = df[TARGET]
print(f"Rows: {len(df)}, target: {TARGET} (mean {y.mean():.2f}, std {y.std():.2f}), "
      f"sets: {len(candidate_sets)}, splits: {N_SPLITS}")
print()


def make_models():
    return {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "DecisionTree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=0),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                                random_state=0, n_jobs=-1),
    }


# the same splits for every set and model
seeds = [MAIN_SEED] + list(range(1, N_SPLITS))
splits = [train_test_split(df.index, test_size=0.2, random_state=s) for s in seeds]

# every set x every model on all splits
scores = {} 
for set_name, cols in candidate_sets.items():
    for tr, te in splits:
        baseline_mae = mean_absolute_error(y[te], np.full(len(te), y[tr].mean()))
        for model_name, model in make_models().items():
            model.fit(df.loc[tr, cols], y[tr])
            pred = model.predict(df.loc[te, cols])
            scores.setdefault((set_name, model_name, "r2"), []).append(r2_score(y[te], pred))
            scores.setdefault((set_name, model_name, "mae"), []).append(mean_absolute_error(y[te], pred))
            scores.setdefault((set_name, model_name, "baseline_mae"), []).append(baseline_mae)
    print("done:", set_name)

rows = []
for set_name, cols in candidate_sets.items():
    for model_name in make_models():
        r2 = np.array(scores[(set_name, model_name, "r2")])
        se = r2.std() / np.sqrt(N_SPLITS)    # standard error of the mean R2
        mae = np.mean(scores[(set_name, model_name, "mae")])
        base = np.mean(scores[(set_name, model_name, "baseline_mae")])
        rows.append({
            "set": set_name, "n_features": len(cols), "model": model_name,
            "r2_mean": r2.mean(), "r2_std": r2.std(),
            "mae_mean": mae, "baseline_mae_mean": base,
            "above_zero": bool(r2.mean() - se > 0),                                   # statistically above zero
            "useful": bool(r2.mean() - se > 0 and r2.mean() >= MIN_R2 and mae < base),  # and practically useful
        })
table = pd.DataFrame(rows)
table.round(4).to_csv(f"{OUT_DIR}/compare_sets_productivity.csv", index=False)

pivot = table.pivot(index="set", columns="model", values="r2_mean")
pivot = pivot.loc[list(candidate_sets.keys()), list(make_models().keys())]
print()
print(f"Mean test R2 over {N_SPLITS} splits (0 = as good as always predicting the mean, below 0 = worse):")
print(pivot.round(3).to_string())
best = table.loc[table["r2_mean"].idxmax()]
print()
print(f"Highest mean R2: {best['set']} + {best['model']} = {best['r2_mean']:.3f} "
      f"(MAE {best['mae_mean']:.2f}, baseline MAE {best['baseline_mae_mean']:.2f})")
print(f"Practically useful models (R2 >= {MIN_R2}, MAE below the baseline): {int(table['useful'].sum())} of {len(table)}")

plt.figure(figsize=(9, 6))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", center=0)
plt.title("Test R2 for productivity: feature sets x models (0 = the mean)")
plt.ylabel("")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/compare_sets_productivity_heatmap.png", dpi=120)
plt.close()
print(f"Saved: {OUT_DIR}/compare_sets_productivity.csv, compare_sets_productivity_heatmap.png")
