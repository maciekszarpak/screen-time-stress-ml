import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/data.csv"
OUT_DIR = "results/eda_initial"
os.makedirs(OUT_DIR, exist_ok=True)


class Tee:
    """Writes everything printed to the console also to a log file."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


sys.stdout = Tee(OUT_DIR + "/log.txt")

df = pd.read_csv(DATA_PATH)

# overview
print("Rows:", df.shape[0], "Columns:", df.shape[1])
print("Duplicated rows:", df.duplicated().sum())
print()
print(df.dtypes)
print()

# numeric columns without id, binary columns are treated as categorical
numeric_cols = [c for c in df.select_dtypes("number").columns if c != "id" and df[c].nunique() > 2]
categorical_cols = [c for c in df.columns if c not in numeric_cols and c != "id"]
print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)
print()

# missing values
n_missing = df.isna().sum().sum()
if n_missing == 0:
    print("Missing values: none")
else:
    print("Missing values found:", n_missing)
    print(df.isna().sum()[df.isna().sum() > 0])
print()

# additional data quality checks
print("Additional checks:")
# is id unique?
print("  id unique:", df["id"].is_unique)
#  the same person written twice under different ids
print("  Duplicates ignoring id:", df.drop(columns="id").duplicated().sum())

# text columns: spaces, number of categories, normalisation 
for c in df.select_dtypes(exclude="number").columns:
    print("  ", c, "- spaces:", (df[c] != df[c].str.strip()).sum(),
          "categories:", df[c].nunique(), "after normalisation:", df[c].str.lower().str.strip().nunique())
print()

# value ranges
print("Value ranges of numeric columns:")
summary = df[numeric_cols].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
summary["skew"] = df[numeric_cols].skew()
summary["n_zeros"] = (df[numeric_cols] == 0).sum()
print(summary.round(2).to_string())
summary.round(2).to_csv(OUT_DIR + "/numeric_summary.csv")
summary[["mean", "std", "min", "50%", "max"]].round(2).to_csv(OUT_DIR + "/numeric_summary_thesis.csv")
print()

# values that are not physically possible
limits = {
    "age": (13, 100),
    "device_hours_per_day": (0, 24),
    "sleep_hours": (0, 24),
    "social_media_mins": (0, 1440),
    "study_mins": (0, 1440),
    "physical_activity_days": (0, 7),
}
print("Values outside possible range:")
for col, (low, high) in limits.items():
    if col in df.columns:
        n = ((df[col] < low) | (df[col] > high)).sum()
        print(" ", col, "[", low, "-", high, "] ->", n, "rows")
print()

# checks between columns
print("Inconsistencies in data:")
sleep_screen = df["sleep_hours"] + df["device_hours_per_day"] > 24
print("  sleep + screen time > 24h:", sleep_screen.sum())
sleep_screen_study = df["sleep_hours"] + df["device_hours_per_day"] + df["study_mins"] / 60 > 24
print("  sleep + screen time + study > 24h:", sleep_screen_study.sum())
social_over_screen = df["social_media_mins"] / 60 > df["device_hours_per_day"]
print("  social media time > screen time:", social_over_screen.sum())
print()


# Table 2.5: logical consistency checks
consistency = pd.DataFrame({
    "check": ["sleep + screen time > 24h", "sleep + screen time + study > 24h", "social media time > screen time"],
    "rows": [int(sleep_screen.sum()), int(sleep_screen_study.sum()), int(social_over_screen.sum())]})
consistency["share_percent"] = (consistency["rows"] / len(df) * 100).round(2)
consistency.to_csv(OUT_DIR + "/consistency_checks.csv", index=False)

# Table 2.2: assumed and observed ranges
assumed = dict(limits, phone_unlocks=(0, None), notifications_per_day=(0, None))
range_rows = []
for col in numeric_cols:
    low, high = assumed.get(col, (None, None))
    outside = None
    if low is not None:
        too_high = (df[col] > high) if high is not None else False
        outside = int(((df[col] < low) | too_high).sum())
    range_rows.append({"variable": col, "assumed_min": low, "assumed_max": high,
                       "observed_min": df[col].min(), "observed_max": df[col].max(), "rows_outside": outside})
pd.DataFrame(range_rows).to_csv(OUT_DIR + "/value_ranges.csv", index=False)

# categorical columns
for col in categorical_cols:
    print(col)
    print(df[col].value_counts())
    print()

# Table 2.4: counts and shares of the categories
category_rows = []
for col in categorical_cols:
    for category, n in df[col].value_counts().items():
        category_rows.append({"variable": col, "category": category, "count": int(n),
                              "share_percent": round(n / len(df) * 100, 1)})
pd.DataFrame(category_rows).to_csv(OUT_DIR + "/categorical_counts.csv", index=False)

# histograms of all numerical variables 
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.histplot(df[col], bins=30, kde=True, ax=ax)
    ax.axvline(df[col].mean(), color="red", linestyle="--")
    ax.axvline(df[col].median(), color="green", linestyle=":")
    ax.set_title(col)
for ax in axes.ravel()[len(numeric_cols):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR + "/histograms.png", dpi=200)
plt.close()

# boxplots of all numerical variables 
fig, axes = plt.subplots(4, 4, figsize=(18, 12))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.boxplot(x=df[col], ax=ax)
    ax.set_title(col)
for ax in axes.ravel()[len(numeric_cols):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR + "/boxplots.png", dpi=200)
plt.close()

# bar charts of the categorical columns
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.ravel(), categorical_cols):
    sns.countplot(x=df[col], ax=ax)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=30)
for ax in axes.ravel()[len(categorical_cols):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR + "/categorical_counts.png", dpi=200)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axes, ["stress_level", "productivity_score"]):
    sns.histplot(df[col], bins=30, kde=True, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(OUT_DIR + "/targets_hist.png", dpi=200)
plt.close()

# variables used in the IQR rule
iqr_cols = ["device_hours_per_day", "phone_unlocks", "notifications_per_day",
            "social_media_mins", "study_mins"]
colors = sns.color_palette("tab10", len(iqr_cols))
for col, color in zip(iqr_cols, colors):
    fig, ax = plt.subplots(figsize=(6, 2.5))
    # whiskers at 3 * IQR, the same factor as in the cleaning step
    sns.boxplot(x=df[col], ax=ax, color=color, whis=3)
    ax.set_title(col, fontsize=10)
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/iqr_boxplot_" + col + ".png", dpi=200)
    plt.close()

# a) stress in the two groups of the flag
fig, ax = plt.subplots(figsize=(5, 4))
sns.boxplot(x="high_risk_flag", y="stress_level", data=df, ax=ax)
ax.set_xlabel("high_risk_flag")
ax.set_ylabel("stress_level")
plt.tight_layout()
plt.savefig(OUT_DIR + "/flag_a_stress_boxplot.png", dpi=150)
plt.close()

# b) share of flag = 1 by stress
share = df.groupby(pd.cut(df["stress_level"], [0, 2, 4, 6, 8, 10]), observed=True)["high_risk_flag"].mean()
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(range(len(share)), share.values * 100, color="tab:orange")
ax.set_xticks(range(len(share)))
ax.set_xticklabels([str(i) for i in share.index])
ax.set_xlabel("stress_level")
ax.set_ylabel("% with high_risk_flag = 1")
plt.tight_layout()
plt.savefig(OUT_DIR + "/flag_b_share_by_stress.png", dpi=150)
plt.close()

# c) Spearman correlation with the numeric variables
corr_flag = df[numeric_cols + ["high_risk_flag"]].corr(method="spearman")["high_risk_flag"].drop("high_risk_flag").sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(corr_flag.index, corr_flag.values,
        color=["tab:red" if v > 0 else "tab:blue" for v in corr_flag.values])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Spearman correlation")
plt.tight_layout()
plt.savefig(OUT_DIR + "/flag_c_correlations.png", dpi=150)
plt.close()
print("Share of high_risk_flag = 1 by stress bin:\n", (share * 100).round(1).to_string())

print("Figures and tables saved in:", OUT_DIR)