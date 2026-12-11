import os
import sys

import numpy as np
import pandas as pd

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/data.csv"
OUT_FILE = "data/processed/data_clean_features.csv"
REMOVED_FILE = "results/cleaning/removed_rows.csv"
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
os.makedirs(os.path.dirname(REMOVED_FILE), exist_ok=True)

# columns that are not used for modelling and are dropped from the output:
# id - only an identifier, high_risk_flag - derived from the target 
DROP_COLUMNS = ["id", "high_risk_flag"]

# columns used to find extreme values (IQR method)
IQR_COLUMNS = ["device_hours_per_day", "phone_unlocks", "notifications_per_day",
               "social_media_mins", "study_mins"]
IQR_FACTOR = 3  # 3 instead of the usual 1.5 - 1.5 removes 13% of rows, which is too much for this data

df = pd.read_csv(DATA_PATH)
rows_start = len(df)
print("Rows at start:", rows_start)

# 1. duplicates and NaN 
df = df.drop_duplicates()
df = df.dropna()
print("Rows after removing duplicates and NaN:", len(df))
print()

# 2. rows removed by the conditions
# counts for the thesis
print("Consistency checks on the raw data (rows, share):")
checks = {
    "sleep + screen > 24h": df["sleep_hours"] + df["device_hours_per_day"] > 24,
    "sleep + screen + study > 24h": df["sleep_hours"] + df["device_hours_per_day"] + df["study_mins"] / 60 > 24,
    "social media time > screen time": df["social_media_mins"] / 60 > df["device_hours_per_day"],
}
for name, mask in checks.items():
    print(f"  {name:35s} {mask.sum():5d}  ({mask.mean():.2%})")
print()


print("Rows outside the IQR interval (raw data):")
union = {1.5: pd.Series(False, index=df.index), 3: pd.Series(False, index=df.index)}
print(f"  {'column':25s} {'upper k=1.5':>12s} {'rows k=1.5':>11s} {'rows k=3':>9s}")
for col in IQR_COLUMNS:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    row = {}
    for k in (1.5, 3):
        m = (df[col] < q1 - k * (q3 - q1)) | (df[col] > q3 + k * (q3 - q1))
        union[k] |= m
        row[k] = m.sum()
    print(f"  {col:25s} {q3 + 1.5 * (q3 - q1):12.0f} {row[1.5]:11d} {row[3]:9d}")
print(f"  {'all rows (union)':25s} {'':12s} {union[1.5].sum():11d} {union[3].sum():9d}"
      f"   (k=1.5: {union[1.5].mean():.1%} of the rows)")
print()

# the same counts saved as csv (the numbers in Section 2.3.4 of the thesis)
iqr_rows = []
for col in IQR_COLUMNS:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    entry = {"column": col, "q1": q1, "q3": q3}
    for k in (1.5, 3):
        m = (df[col] < q1 - k * (q3 - q1)) | (df[col] > q3 + k * (q3 - q1))
        entry[f"lower_limit_k{k}"] = q1 - k * (q3 - q1)
        entry[f"upper_limit_k{k}"] = q3 + k * (q3 - q1)
        entry[f"rows_k{k}"] = int(m.sum())
    iqr_rows.append(entry)
iqr_rows.append({"column": "all rows (union)", "rows_k1.5": int(union[1.5].sum()), "rows_k3": int(union[3].sum())})
pd.DataFrame(iqr_rows).round(2).to_csv(os.path.dirname(REMOVED_FILE) + "/iqr_counts.csv", index=False)

conditions = {}

# the day has only 24 hours
conditions["sleep + screen > 24h"] = checks["sleep + screen > 24h"]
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

# counts for the thesis
n_sleep = conditions["sleep + screen > 24h"].sum()
iqr_any = pd.Series(False, index=df.index)
for k, m in conditions.items():
    if k != "sleep + screen > 24h":
        iqr_any |= m
print()
print("Removed by the sleep condition:", int(n_sleep))
print("Removed by the IQR conditions (any column):", int(iqr_any.sum()))
print("Rows meeting BOTH (overlap):", int((conditions["sleep + screen > 24h"] & iqr_any).sum()))

df = df[~remove].copy()
print()
print("Rows removed by the conditions:", remove.sum(), f"({remove.mean():.2%} of the rows)")
print("Rows left:", len(df), f"({len(df) / rows_start:.1%} of the original data)")
print()

# summary of the cleaning saved as csv (Section 2.4 of the thesis)
social_before = int(checks["social media time > screen time"].sum())
social_after = int((df["social_media_mins"] / 60 > df["device_hours_per_day"]).sum())
summary = [
    ("rows at start", rows_start),
    ("removed: sleep + screen > 24h", int(n_sleep)),
    ("removed: IQR condition (any column)", int(iqr_any.sum())),
    ("removed: both conditions (overlap)", int((conditions["sleep + screen > 24h"] & iqr_any).sum())),
    ("removed in total", int(remove.sum())),
    ("removed in total (% of rows)", round(remove.mean() * 100, 2)),
    ("rows left", len(df)),
    ("rows left (% of the original data)", round(len(df) / rows_start * 100, 1)),
    ("social media time > screen time, before cleaning", social_before),
    ("social media time > screen time, after cleaning", social_after),
]
pd.DataFrame(summary, columns=["item", "value"]).to_csv(os.path.dirname(REMOVED_FILE) + "/cleaning_summary.csv", index=False)

# 3. new features
# share of social media in the total screen time (0 - 1)
# in some rows social media time is longer than the screen time, so the value is cut to 1
raw_share = (df["social_media_mins"] / 60) / df["device_hours_per_day"]
df["social_share"] = raw_share.clip(upper=1)

# digital load index: mean of the z-scores of screen time, unlocks and notifications
# (0 = average user, positive = more digital load than average)
load_cols = ["device_hours_per_day", "phone_unlocks", "notifications_per_day"]
z_scores = (df[load_cols] - df[load_cols].mean()) / df[load_cols].std()
df["digital_load_index"] = z_scores.mean(axis=1)

# flags with fixed thresholds taken from the EDA
# short sleep: stress rises clearly below 6 h of sleep
df["short_sleep_flag"] = (df["sleep_hours"] < 6).astype(int)
# very long screen time: stress jumps above ~10 h per day
df["over_10h_screen_flag"] = (df["device_hours_per_day"] > 10).astype(int)
# hours above 10 h
df["hours_over10"] = (df["device_hours_per_day"] - 10).clip(lower=0)

new_cols = ["social_share", "digital_load_index", "short_sleep_flag", "over_10h_screen_flag", "hours_over10"]
print("New features:")
print(df[new_cols].describe().round(3).to_string())
print("NaN / inf in new features:",
      int(df[new_cols].isna().sum().sum()),
      int(np.isinf(df[new_cols]).sum().sum()))
print()

# counts for the thesis
n = len(df)
print("Numbers for the thesis (cleaned data, n =", n, ")")
for flag in ["over_10h_screen_flag", "short_sleep_flag"]:
    k = int(df[flag].sum())
    print(f"  {flag}: flag = 1 for {k} rows ({k / n:.1%})")

over = df["hours_over10"] > 0
print(f"  hours_over10 > 0 for {over.sum()} rows; mean among them {df.loc[over, 'hours_over10'].mean():.2f} h, "
      f"max {df['hours_over10'].max():.2f} h")

n_cut = int((raw_share > 1).sum())
print(f"  social_share: {n_cut} rows ({n_cut / n:.1%}) had social media time > screen time and were cut to 1; "
      f"mean share {df['social_share'].mean():.3f}")
print(f"  digital_load_index: mean {df['digital_load_index'].mean():.3f}, std {df['digital_load_index'].std():.3f}")
print()

# 4. drop the columns that must not be used for modelling and save
df = df.drop(columns=DROP_COLUMNS)
df.to_csv(OUT_FILE, index=False)
print("Columns in the output:", df.shape[1])
print("Saved:", OUT_FILE)
print("Removed rows with the reason:", REMOVED_FILE)
