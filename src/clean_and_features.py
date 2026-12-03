import os
import sys

import numpy as np
import pandas as pd

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/data.csv"
OUT_FILE = "data/processed/data_clean_features.csv"
REMOVED_FILE = "results/cleaning/removed_rows.csv"
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
os.makedirs(os.path.dirname(REMOVED_FILE), exist_ok=True)

# columns that are NOT used for modelling and are dropped from the output:
# id - only an identifier, high_risk_flag - almost certainly derived from the target (data leakage)
DROP_COLUMNS = ["id", "high_risk_flag"]

# columns used to find extreme values (IQR method)
IQR_COLUMNS = ["device_hours_per_day", "phone_unlocks", "notifications_per_day",
               "social_media_mins", "study_mins"]
IQR_FACTOR = 3  # 3 instead of the usual 1.5 - 1.5 removes ~13% of rows, which is too much for this data

df = pd.read_csv(DATA_PATH)
rows_start = len(df)
print("Rows at start:", rows_start)

# ---- 1. duplicates and NaN (safety check, there are none in this dataset)
df = df.drop_duplicates()
df = df.dropna()
print("Rows after removing duplicates and NaN:", len(df))
print()

# ---- 2. rows removed by the conditions
conditions = {}

# the day has only 24 hours
conditions["sleep + screen > 24h"] = df["sleep_hours"] + df["device_hours_per_day"] > 24
# sleep + screen + study > 24h is NOT used: studying can be done on a computer,
# so the same hour can be counted twice (these rows are mostly people with long screen time and high stress)

# extreme values: outside [Q1 - 3*IQR, Q3 + 3*IQR]
for col in IQR_COLUMNS:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    low = q1 - IQR_FACTOR * (q3 - q1)
    high = q3 + IQR_FACTOR * (q3 - q1)
    conditions[f"{col} outside [{low:.0f}, {high:.0f}]"] = (df[col] < low) | (df[col] > high)

# a row is removed if it meets at least one condition
reasons = pd.Series("", index=df.index)
print("Rows meeting each condition:")
for name, mask in conditions.items():
    print(f"  {name:55s} {mask.sum()}")
    reasons[mask] += name + "; "

remove = reasons != ""
removed = df[remove].copy()
removed["reason"] = reasons[remove]
removed.to_csv(REMOVED_FILE, index=False)  # saved with id, so every removed row can be found

df = df[~remove].copy()
print()
print("Rows removed by the conditions:", remove.sum())
print("Rows left:", len(df), f"({len(df) / rows_start:.1%} of the original data)")
print()

# ---- 3. new features
# share of social media in the total screen time (0 - 1)
# in some rows social media time is longer than the screen time, so the value is cut to 1
df["social_share"] = ((df["social_media_mins"] / 60) / df["device_hours_per_day"]).clip(upper=1)

# digital load index: mean of the z-scores of screen time, unlocks and notifications
# (0 = average user, positive = more digital load than average)
load_cols = ["device_hours_per_day", "phone_unlocks", "notifications_per_day"]
z_scores = (df[load_cols] - df[load_cols].mean()) / df[load_cols].std()
df["digital_load_index"] = z_scores.mean(axis=1)

# flags with fixed thresholds taken from the EDA (they do not depend on the data, so no leakage)
# short sleep: stress rises clearly below 6 h of sleep
df["short_sleep_flag"] = (df["sleep_hours"] < 6).astype(int)
# very long screen time: stress jumps above ~10 h per day
df["over_10h_screen_flag"] = (df["device_hours_per_day"] > 10).astype(int)
# hours above 10 h (0 for 10 h or less): the flag says only IF the limit is exceeded, this says BY HOW MUCH
df["hours_over10"] = (df["device_hours_per_day"] - 10).clip(lower=0)

new_cols = ["social_share", "digital_load_index", "short_sleep_flag", "over_10h_screen_flag", "hours_over10"]
print("New features:")
print(df[new_cols].describe().round(3).to_string())
print("NaN / inf in new features:",
      int(df[new_cols].isna().sum().sum()),
      int(np.isinf(df[new_cols]).sum().sum()))
print()

# ---- 4. drop the columns that must not be used for modelling and save
df = df.drop(columns=DROP_COLUMNS)
df.to_csv(OUT_FILE, index=False)
print("Columns in the output:", df.shape[1])
print("Saved:", OUT_FILE)
print("Removed rows with the reason:", REMOVED_FILE)
