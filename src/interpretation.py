import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

DATA_PATH = "data/processed/data_clean_features.csv"
OUT_DIR = "results/interpretation"
N_SPLITS = 10
MAIN_SEED = 42
N_REPEATS = 10
HIGH_STRESS = 7
SCREEN_THRESHOLD = 10
os.makedirs(OUT_DIR, exist_ok=True)

A = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins"]
REG_FEATURES = A + ["over_10h_screen_flag", "hours_over10", "sleep_hours", "physical_activity_days"]
CLF_FEATURES = A + ["sleep_hours"]

df = pd.read_csv(DATA_PATH)
y_reg = df["stress_level"]
y_clf = (df["stress_level"] >= HIGH_STRESS).astype(int)
seeds = [MAIN_SEED] + list(range(1, N_SPLITS))

# Same model used in dashboard; random forest added to comparison
def reg_models():
    return {"LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
            "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1)}

# Same model used in dashboard; random forest added to comparison
def clf_models():
    return {"LogisticRegression": make_pipeline(StandardScaler(),
                                                LogisticRegression(max_iter=1000, class_weight="balanced")),
            "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                   random_state=0, n_jobs=-1)}


# coefficients and permutation importance, repeated on the 10 splits
def run(task, features, y, make, scoring, stratify):
    coefs, perms = [], []
    for s in seeds:
        tr, te = train_test_split(df.index, test_size=0.2, random_state=s,
                                  stratify=y if stratify else None)
        for name, model in make().items():
            model.fit(df.loc[tr, features], y[tr])
            if name in ("LinearRegression", "LogisticRegression"):
                lin = model[-1]
                w = lin.coef_.ravel()
                coefs.append(pd.DataFrame({"feature": features, "coef": w, "split": s}))
            imp = permutation_importance(model, df.loc[te, features], y[te], scoring=scoring,
                                         n_repeats=N_REPEATS, random_state=0)
            perms.append(pd.DataFrame({"feature": features, "model": name, "importance": imp.importances_mean,
                                       "split": s}))
    coef = pd.concat(coefs).groupby("feature")["coef"].agg(["mean", "std"]).loc[features]
    perm = pd.concat(perms).groupby(["model", "feature"])["importance"].agg(["mean", "std"]).reset_index()
    coef.round(4).to_csv(f"{OUT_DIR}/coefficients_{task}.csv")
    perm.round(4).to_csv(f"{OUT_DIR}/permutation_importance_{task}.csv", index=False)
    print(f"{task}: standardized coefficients (mean, std over {N_SPLITS} splits)")
    print(coef.round(3).to_string())
    print(f"{task}: permutation importance (drop of {scoring}, mean, std over splits)")
    for name, g in perm.groupby("model"):
        print(name)
        print(g.set_index("feature")[["mean", "std"]].sort_values("mean", ascending=False).round(4).to_string())


run("regression", REG_FEATURES, y_reg, reg_models, "r2", False)
run("binary", CLF_FEATURES, y_clf, clf_models, "roc_auc", True)

typical = {c: float(df[c].median()) for c in set(REG_FEATURES + CLF_FEATURES)}
grid = np.arange(1.0, 16.01, 0.5)
rows = pd.DataFrame([typical] * len(grid))
rows["device_hours_per_day"] = grid
rows["over_10h_screen_flag"] = (grid > SCREEN_THRESHOLD).astype(int)
rows["hours_over10"] = np.maximum(grid - SCREEN_THRESHOLD, 0)

reg = reg_models()["LinearRegression"].fit(df[REG_FEATURES], y_reg)
clf = clf_models()["LogisticRegression"].fit(df[CLF_FEATURES], y_clf)
share = y_clf.mean()
p = np.clip(clf.predict_proba(rows[CLF_FEATURES])[:, 1], 1e-6, 1 - 1e-6)
risk = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + np.log(share / (1 - share)))))
effect = pd.DataFrame({"hours": grid, "stress": np.clip(reg.predict(rows[REG_FEATURES]), 1, 10), "risk": risk})
effect.round(4).to_csv(f"{OUT_DIR}/effect_screen_time.csv", index=False)
print("effect of screen time (other features at medians)")
print(effect.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(effect["hours"], effect["stress"], color="tab:blue")
ax[0].axvline(SCREEN_THRESHOLD, color="grey", linestyle="--")
ax[0].set_xlabel("screen time (hours per day)")
ax[0].set_ylabel("predicted stress (1-10)")
ax[1].plot(effect["hours"], effect["risk"] * 100, color="tab:red")
ax[1].axvline(SCREEN_THRESHOLD, color="grey", linestyle="--")
ax[1].set_xlabel("screen time (hours per day)")
ax[1].set_ylabel("risk of high stress (%)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/effect_screen_time.png", dpi=120)
print(f"Saved in {OUT_DIR}")

try:
    import shap
except ImportError:
    shap = None

if shap is not None:
    # background = 100 records, the contributions are computed for 300 records
    background = df[CLF_FEATURES].sample(100, random_state=0)
    sample = df[CLF_FEATURES].sample(300, random_state=1)

    # correction of risk 
    def risk_fn(X):
        X = pd.DataFrame(X, columns=CLF_FEATURES)
        q = np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(np.log(q / (1 - q)) + np.log(share / (1 - share)))))

    # how the features contribute to the risk of high stress (in percentage points)
    sv_clf = shap.Explainer(risk_fn, background)(sample)
    shap_clf = pd.Series(np.abs(sv_clf.values).mean(axis=0) * 100, index=CLF_FEATURES).sort_values(ascending=False)
    shap_clf.round(3).to_csv(f"{OUT_DIR}/shap_mean_abs_binary.csv", header=["mean_abs_pp"])
    print("SHAP, risk of high stress: mean absolute contribution (percentage points)")
    print(shap_clf.round(2).to_string())

    # how the features contribute to the stress estimate (in points of stress)
    background_r = df[REG_FEATURES].sample(100, random_state=0)
    sample_r = df[REG_FEATURES].sample(300, random_state=1)
    sv_reg = shap.Explainer(reg.predict, background_r)(sample_r)
    shap_reg = pd.Series(np.abs(sv_reg.values).mean(axis=0), index=REG_FEATURES).sort_values(ascending=False)
    shap_reg.round(3).to_csv(f"{OUT_DIR}/shap_mean_abs_regression.csv", header=["mean_abs_stress_points"])
    print("SHAP, stress estimate: mean absolute contribution (points of stress)")
    print(shap_reg.round(3).to_string())