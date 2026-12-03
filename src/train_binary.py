import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # draw to files only (no window)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier  # a separate package (python -m pip install xgboost)
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score, recall_score

warnings.filterwarnings("ignore")

DATA_PATH = "data/processed/data_clean_features.csv"
OUT_DIR = "results/train_binary"          
FINAL_DIR = "results/final_models"        
FINAL_MODEL = "stress_binary.joblib"
TARGET = "stress_level"
HIGH_STRESS = 7      # stress >= 7 means high stress (about 1/3 of the people)
N_SPLITS = 10        
MAIN_SEED = 42       
FORCE_SET = "D (7)"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

# feature sets
A = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins"]
B = A + ["study_mins", "physical_activity_days", "sleep_hours", "sleep_quality",
         "social_share", "digital_load_index", "short_sleep_flag", "over_10h_screen_flag"]
C = B + ["anxiety_score", "depression_score", "happiness_score", "focus_score", "digital_dependence_score"]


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
y = (df[TARGET] >= HIGH_STRESS).astype(int)     # target: 1 = high stress, 0 = the rest
print(f"Rows: {len(df)}, high stress (>= {HIGH_STRESS}): {y.mean():.1%}, sets: {len(candidate_sets)}, splits: {N_SPLITS}")
print()


def make_models():
    return {
        "LogisticRegression": make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20,
                                               class_weight="balanced", random_state=0),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               class_weight="balanced", random_state=0, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                 subsample=0.8, random_state=0, n_jobs=-1),
    }



seeds = [MAIN_SEED] + list(range(1, N_SPLITS))
splits = [train_test_split(df.index, test_size=0.2, random_state=s, stratify=y) for s in seeds]


scores = {}  
for set_name, (cols, _) in candidate_sets.items():
    for tr, te in splits:
        for model_name, model in make_models().items():
            model.fit(df.loc[tr, cols], y[tr])
            proba = model.predict_proba(df.loc[te, cols])[:, 1]   # probability of high stress
            pred = (proba >= 0.5).astype(int)                     # yes/no answer with the border at 0.5
            scores.setdefault((set_name, model_name, "roc_auc"), []).append(roc_auc_score(y[te], proba))
            scores.setdefault((set_name, model_name, "f1_high"), []).append(f1_score(y[te], pred))
            scores.setdefault((set_name, model_name, "recall_high"), []).append(recall_score(y[te], pred))
            scores.setdefault((set_name, model_name, "accuracy"), []).append(accuracy_score(y[te], pred))
    print("done:", set_name)

rows = []
for set_name, (cols, deployable) in candidate_sets.items():
    for model_name in make_models():
        row = {"set": set_name, "n_features": len(cols), "deployable": deployable, "model": model_name}
        for metric in ["roc_auc", "f1_high", "recall_high", "accuracy"]:
            row[metric + "_mean"] = np.mean(scores[(set_name, model_name, metric)])
            row[metric + "_std"] = np.std(scores[(set_name, model_name, metric)])
        rows.append(row)
table = pd.DataFrame(rows)

# 2. the choice 
eligible = table[table["deployable"]]
if FORCE_SET is not None:
    eligible = eligible[eligible["set"] == FORCE_SET]
best = eligible.loc[eligible["roc_auc_mean"].idxmax()]
limit = best["roc_auc_mean"] - best["roc_auc_std"] / np.sqrt(N_SPLITS)   # best minus one standard error
if FORCE_SET is None:
    equal = eligible[eligible["roc_auc_mean"] >= limit]
    chosen = equal.sort_values(["n_features", "roc_auc_mean"], ascending=[True, False]).iloc[0]
else:
    equal = eligible
    chosen = best
table["chosen"] = (table["set"] == chosen["set"]) & (table["model"] == chosen["model"])
# label for the file names = the name of the chosen set without special characters: "D (7)" -> "D_7"
FILE_LABEL = re.sub(r"[^A-Za-z0-9]+", "_", chosen["set"]).strip("_")
table.round(4).to_csv(f"{OUT_DIR}/compare_sets_binary.csv", index=False)

# 3. printout: rows = sets, columns = models, values = mean ROC-AUC
pivot = table.pivot(index="set", columns="model", values="roc_auc_mean")
pivot = pivot.loc[list(candidate_sets.keys()), list(make_models().keys())]
print()
print(f"Mean test ROC-AUC over {N_SPLITS} splits (0.5 = random guessing):")
print(pivot.round(3).to_string())
print()
print(f"Highest mean (deployable): {best['set']} + {best['model']} = {best['roc_auc_mean']:.3f}")
print(f"Equally good (at least {limit:.3f}): {len(equal)} combinations")
print(f"CHOSEN: {chosen['set']} + {chosen['model']} = {chosen['roc_auc_mean']:.3f} +/- {chosen['roc_auc_std']:.3f}"
      + ("  (forced set)" if FORCE_SET else "  (fewest features among the equally good)"))
print()

plt.figure(figsize=(9, 6))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGn", vmin=0.5)
plt.title("Test ROC-AUC for high stress: feature sets x models")
plt.ylabel("")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/compare_sets_binary_heatmap.png", dpi=120)
plt.close()

# 4. the chosen set: full table of metrics for all models
features = candidate_sets[chosen["set"]][0]
own = table[table["set"] == chosen["set"]].sort_values("roc_auc_mean", ascending=False)
own.drop(columns=["n_features", "deployable", "chosen"]).round(4).to_csv(
    f"{OUT_DIR}/results_binary_{FILE_LABEL}.csv", index=False)
print(f"Metrics of all models on the chosen set ({chosen['set']}):")
print(f"{'model':22s} {'ROC-AUC':>14s} {'F1 (high)':>14s} {'recall (high)':>14s} {'accuracy':>14s}")
for _, r in own.iterrows():
    print(f"{r['model']:22s} "
          f"{r['roc_auc_mean']:.3f} +/- {r['roc_auc_std']:.3f}  "
          f"{r['f1_high_mean']:.3f} +/- {r['f1_high_std']:.3f}  "
          f"{r['recall_high_mean']:.3f} +/- {r['recall_high_std']:.3f}  "
          f"{r['accuracy_mean']:.3f} +/- {r['accuracy_std']:.3f}")
print("Baseline accuracy of 'always: not high' =", f"{1 - y.mean():.3f}")
print()

# 5. ROC curves and the saved model
tr, te = splits[0]
final_models = make_models()
plt.figure(figsize=(6.5, 6))
for name, model in final_models.items():
    model.fit(df.loc[tr, features], y[tr])
    p = model.predict_proba(df.loc[te, features])[:, 1]
    fpr, tpr, _ = roc_curve(y[te], p)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y[te], p):.2f})")
plt.plot([0, 1], [0, 1], "k--", label="random guessing")   # the diagonal = a model that guesses
plt.xlabel("false positive rate")
plt.ylabel("true positive rate (recall of high stress)")
plt.title(f"ROC curves: high stress vs the rest, {chosen['set']}")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/roc_{FILE_LABEL}.png", dpi=120)
plt.close()

# only the chosen model is saved, in its own folder, together with the list of features
joblib.dump({"model": final_models[chosen["model"]], "features": features, "name": chosen["model"],
             "feature_set": chosen["set"], "threshold_high_stress": HIGH_STRESS},
            f"{FINAL_DIR}/{FINAL_MODEL}")
print("Features of the saved model:", features)
print(f"Saved in {OUT_DIR}: results_binary_{FILE_LABEL}.csv, roc_{FILE_LABEL}.png, "
      f"compare_sets_binary.csv, compare_sets_binary_heatmap.png")
print(f"Final model: {FINAL_DIR}/{FINAL_MODEL}")
