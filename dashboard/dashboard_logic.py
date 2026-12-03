from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# paths 
ROOT = Path(__file__).resolve().parent.parent           # project folder
DATA_FILE = ROOT / "data" / "processed" / "data_clean_features.csv"
MODEL_DIR = ROOT / "results" / "final_models"                       # the two models used by the dashboard
CLASS_MODEL_FILE = MODEL_DIR / "stress_binary.joblib"               # classifier 
REG_MODEL_FILE = MODEL_DIR / "stress_regression.joblib"             # regression 
CLASS_DIR = ROOT / "results" / "train_binary"                       # tables of the classification training
REG_DIR = ROOT / "results" / "train_regression"                     # tables of the regression training

# constants of the dashboard
HIGH_STRESS = 7               # stress >= 7 means "high stress"
SCREEN_THRESHOLD = 10         # hours, stress jumps above this value (EDA)
SLEEP_THRESHOLD = 6           # hours, stress is clearly higher below this value (EDA)
HOUR_BINS = [0, 2, 4, 6, 8, 10, 12, 14, 100]          # borders of the screen time groups (bar chart)
HOUR_LABELS = ["0-2 h", "2-4 h", "4-6 h", "6-8 h", "8-10 h", "10-12 h", "12-14 h", "14+ h"]


# loading
def _label(folder, txt_name, prefix, default):
    f = folder / txt_name
    if f.exists():
        return f.read_text().strip()
    found = sorted(folder.glob(f"{prefix}_*.csv"))
    if len(found) == 1:
        return found[0].stem[len(prefix) + 1:]
    return default


def binary_label():
    """Label of the classifier's feature set (written by train_binary.py)."""
    return _label(CLASS_DIR, "selected_binary.txt", "results_binary", "D_7")


def regression_label():
    """Label of the regression's feature set (written by train_regression_select.py)."""
    return _label(REG_DIR, "selected_regression.txt", "results_regression", "D_hours_over10_8")


def _model_path(task):
    """task: 'regression' or 'binary'"""
    return REG_MODEL_FILE if task == "regression" else CLASS_MODEL_FILE


def load_artifacts():
    """Loads both models and the data. Gives a readable error if something is missing."""
    reg_file, clf_file = _model_path("regression"), _model_path("binary")
    missing = [p for p in (reg_file, clf_file, DATA_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing files: " + ", ".join(str(p.relative_to(ROOT)) for p in missing) +
            ". Run src/clean_and_features.py, src/train_regression_select.py and src/train_binary.py first.")
    # every joblib file is a dictionary: {"model": ..., "features": [...], "name": "..."}
    reg = joblib.load(reg_file)
    clf = joblib.load(clf_file)
    data = pd.read_csv(DATA_FILE)

    mae = 2.7 
    res_file = REG_DIR / f"results_regression_{regression_label()}.csv"
    if res_file.exists():
        res = pd.read_csv(res_file)
        row = res[res["model"] == reg["name"]]
        if len(row):
            mae = float(row["test_mae"].iloc[0])
    return {"reg": reg, "clf": clf, "data": data, "mae": mae}


# input -> model
def build_input(art, inputs, features):
    """Adds the 10 h screen flag and the hours above 10 h (same threshold as in clean_and_features.py)."""
    d = dict(inputs)   # a copy, the answers of the user are not changed
    d["over_10h_screen_flag"] = int(d["device_hours_per_day"] > SCREEN_THRESHOLD)
    d["hours_over10"] = max(float(d["device_hours_per_day"]) - SCREEN_THRESHOLD, 0.0)
    # a one-row table with exactly the columns (and the order) that the model was trained on
    return pd.DataFrame([d])[list(features)]


def predict(art, inputs):
    """Returns the stress estimate (1-10) and the probability of high stress (0-1)."""
    reg, clf = art["reg"], art["clf"]
    # the stress estimate is cut to the scale 1-10 (a linear model can go outside it)
    stress = float(np.clip(reg["model"].predict(build_input(art, inputs, reg["features"]))[0], 1, 10))
    # predict_proba gives [P(not high), P(high)]; [0, 1] is the probability of high stress
    p = float(clf["model"].predict_proba(build_input(art, inputs, clf["features"]))[0, 1])
    return {"stress": stress, "risk": _real_probability(art, p)}


def _real_probability(art, p):
    if art["clf"]["name"].startswith("XGBoost"):
        return p
    p = float(np.clip(p, 1e-6, 1 - 1e-6))   
    base = float((art["data"]["stress_level"] >= HIGH_STRESS).mean())
    # logit = log(p / (1 - p)); 'balanced' weights act like a 50% share (logit 0), so only the real share is added
    logit = np.log(p / (1 - p)) + np.log(base / (1 - base))
    return float(1 / (1 + np.exp(-logit)))   # back from the logit to a probability (sigmoid)


def max_screen_hours(sleep_hours):
    """The day has 24 hours: if you sleep x hours, the screen time can be at most 24 - x."""
    return float(min(18.0, 24.0 - sleep_hours))


def explain_risk(art, inputs, n_background=100):
    """SHAP values for the risk of high stress (in percentage points).
    Returns (Series: feature -> contribution in pp, base value in %).
    The base value is the mean risk in the background sample; base + sum of contributions = the risk.
    Needs the package shap (python -m pip install shap)."""
    import shap

    feats = list(art["clf"]["features"])   # SHAP explains the classifier, so it shows ITS features
    # background = a sample of real people: SHAP compares the user with them
    background = art["data"][feats].sample(min(n_background, len(art["data"])), random_state=0)

    def risk_fn(X):
        # the same risk as in predict(): probability with the prior correction
        X = pd.DataFrame(X, columns=feats)
        p = art["clf"]["model"].predict_proba(X)[:, 1]
        return np.array([_real_probability(art, v) for v in p])

    explainer = shap.Explainer(risk_fn, background)
    sv = explainer(build_input(art, inputs, feats))   # contributions of the features for this one person
    contrib = pd.Series(np.asarray(sv.values)[0] * 100, index=feats)
    return contrib, float(np.asarray(sv.base_values).ravel()[0] * 100)


def scale_usage(inputs, new_hours):
    """Changes screen time and scales unlocks, notifications and social media with it.
    Assumption: 'the same habits, only less (or more) time', so the scenario stays consistent."""
    old_h = max(float(inputs["device_hours_per_day"]), 0.5)
    new_h = max(float(new_hours), 0.5)
    factor = new_h / old_h                 # for example 8 h -> 6 h gives 0.75
    new = dict(inputs)                     # a copy
    new["device_hours_per_day"] = new_h
    for k in ("phone_unlocks", "notifications_per_day", "social_media_mins"):
        new[k] = new[k] * factor
    return new


def what_if(art, inputs, hours_delta=0.0, sleep_delta=0.0):
    """Prediction after changing the habits (less screen time, more sleep)."""
    new = scale_usage(inputs, inputs["device_hours_per_day"] - hours_delta)
    # sleep + screen time cannot be more than 24 hours
    new["sleep_hours"] = float(np.clip(inputs["sleep_hours"] + sleep_delta, 3,
                                       min(11, 24 - new["device_hours_per_day"])))
    return predict(art, new)


def risk_curve(art, inputs, hours_grid=None):
    """Risk of high stress for a grid of screen-time values (other habits scaled with it)."""
    if hours_grid is None:
        # screen time cannot be more than 24 h - sleep
        hours_grid = np.arange(1.0, max_screen_hours(inputs["sleep_hours"]) + 0.01, 0.25)
    risks = [predict(art, scale_usage(inputs, h))["risk"] for h in hours_grid]
    return pd.DataFrame({"hours": hours_grid, "risk": risks})


def consistency_warnings(art, inputs):
    """Warnings when the typed values are unusual or inconsistent (the prediction may be unreliable)."""
    df = art["data"]
    h = max(float(inputs["device_hours_per_day"]), 0.1)
    warns = []
    # intensity of use per hour of screen time: the typical range is from the 1st to the 99th percentile
    # of the data; a value outside it is something the model has hardly seen
    ref = {
        "unlocks per hour": (df["phone_unlocks"] / df["device_hours_per_day"], inputs["phone_unlocks"] / h),
        "notifications per hour": (df["notifications_per_day"] / df["device_hours_per_day"],
                                   inputs["notifications_per_day"] / h),
    }
    for name, (series, value) in ref.items():
        lo, hi = series.quantile(0.01), series.quantile(0.99)
        if value < lo or value > hi:
            warns.append(f"Number of {name} ({value:.0f}) is outside the typical range of the data ({lo:.0f}-{hi:.0f}).")
    # impossible combinations
    if inputs["social_media_mins"] / 60 > h:
        warns.append("Social media time is longer than the total screen time.")
    if inputs["sleep_hours"] + h > 24:
        warns.append("Sleep and screen time together are more than 24 hours.")
    return warns


# statistics from the data
def hours_table(df):
    # mean stress and number of people in every screen time group 
    t = (df.groupby(pd.cut(df["device_hours_per_day"], HOUR_BINS, labels=HOUR_LABELS), observed=True)
           ["stress_level"].agg(["mean", "count"]).reset_index())
    t.columns = ["hours", "mean_stress", "people"]
    return t


def hours_bin(hours):
    # the screen time group of a given number of hours
    return str(pd.cut([hours], HOUR_BINS, labels=HOUR_LABELS)[0])


def percentile(df, col, value):
    # share of people in the data with a lower value than the given one
    return float((df[col] < value).mean() * 100)


def correlations_with_stress(df):
    # Spearman correlation with stress, sorted for the bar chart
    cols = ["device_hours_per_day", "phone_unlocks", "notifications_per_day", "social_media_mins",
            "sleep_hours", "sleep_quality", "physical_activity_days", "study_mins", "age"]
    return df[cols].corrwith(df["stress_level"], method="spearman").sort_values()


# recommendations
def recommendations(art, inputs):
    """Rules based on the thresholds found in the data. Each: {'level', 'title', 'text'}
    level: 'high' | 'medium' | 'info' | 'ok'"""
    df = art["data"]
    out = []
    hours = inputs["device_hours_per_day"]
    sleep = inputs["sleep_hours"]
    unlocks = inputs["phone_unlocks"]
    social = inputs["social_media_mins"]

    # mean stress below and above the screen time threshold, and the share of people above it
    below = df.loc[df.device_hours_per_day <= SCREEN_THRESHOLD, "stress_level"].mean()
    above = df.loc[df.device_hours_per_day > SCREEN_THRESHOLD, "stress_level"].mean()
    share_above = (df.device_hours_per_day > SCREEN_THRESHOLD).mean() * 100

    # 1. screen time
    if hours > SCREEN_THRESHOLD:
        out.append({"level": "high", "title": "Very long screen time",
                    "text": (f"You spend about {hours:.1f} h a day on screens. In the data, people above "
                             f"{SCREEN_THRESHOLD} h ({share_above:.0f}% of the sample) have mean stress {above:.1f}, "
                             f"and people up to {SCREEN_THRESHOLD} h {below:.1f} (scale 1-10). Stress rises mainly "
                             f"above this threshold, so getting under it gives the biggest change.")})
    elif hours > 8:
        out.append({"level": "medium", "title": f"Close to the {SCREEN_THRESHOLD}-hour threshold",
                    "text": (f"At about {hours:.1f} h a day you are still under the threshold where stress rises "
                             f"in the data (mean {above:.1f} above {SCREEN_THRESHOLD} h versus {below:.1f} below). "
                             f"It is worth staying under {SCREEN_THRESHOLD} h.")})
    else:
        out.append({"level": "ok", "title": "Screen time below the threshold",
                    "text": (f"At about {hours:.1f} h a day you are in the range where stress in the data is "
                             f"lower (mean {below:.1f} for people up to {SCREEN_THRESHOLD} h).")})

    # 2. sleep
    if sleep < SLEEP_THRESHOLD:
        short = df.loc[df.sleep_hours < SLEEP_THRESHOLD, "stress_level"].mean()
        enough = df.loc[df.sleep_hours >= 7, "stress_level"].mean()
        out.append({"level": "high", "title": "Short sleep",
                    "text": (f"You sleep about {sleep:.1f} h. In the data, people sleeping under {SLEEP_THRESHOLD} h "
                             f"have mean stress {short:.1f}, and people sleeping 7 h or more {enough:.1f}. "
                             f"Sleep is the second strongest factor after screen time.")})
    elif sleep < 7:
        out.append({"level": "medium", "title": "Sleep slightly below 7 hours",
                    "text": (f"You sleep about {sleep:.1f} h. Stress in the data keeps falling up to about 8 h of "
                             f"sleep and flattens after that, so a little more sleep is still worth it.")})

    # 3. phone unlocks: the top 20% of the sample against the rest
    p80 = df["phone_unlocks"].quantile(0.8)
    if unlocks > p80:
        top = df.loc[df.phone_unlocks > p80, "stress_level"].mean()
        rest = df.loc[df.phone_unlocks <= p80, "stress_level"].mean()
        out.append({"level": "info", "title": "Many phone unlocks",
                    "text": (f"About {unlocks:.0f} unlocks a day (the top 20% of the sample is above {p80:.0f}). "
                             f"These people have mean stress {top:.1f} versus {rest:.1f}. Part of this effect is "
                             f"simply long screen time.")})

    # 4. social media: honest information, it is not a separate factor here
    r_soc = df["social_media_mins"].corr(df["stress_level"], method="spearman")
    if social > df["social_media_mins"].quantile(0.75):
        out.append({"level": "info", "title": "Social media alone is not the driver in this data",
                    "text": (f"About {social:.0f} min a day on social media (top 25% of the sample). In this data "
                             f"the social media time alone is hardly related to stress (rho = {r_soc:.2f}). "
                             f"The total time on screens matters more.")})

    # 5. productivity: no recommendation
    out.append({"level": "info", "title": "Productivity",
                "text": ("The data show no relation between screen time and productivity (all models gave R2 close "
                         "to zero), so the dashboard does not predict productivity or advise on it.")})
    # the most important recommendations first
    order = {"high": 0, "medium": 1, "info": 2, "ok": 3}
    return sorted(out, key=lambda r: order[r["level"]])