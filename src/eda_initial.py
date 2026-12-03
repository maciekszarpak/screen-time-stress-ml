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

# categorical columns
for col in categorical_cols:
    print(col)
    print(df[col].value_counts())
    print()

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
fig, axes = plt.subplots(1, 5, figsize=(16, 3))
for ax, col in zip(axes, iqr_cols):
    sns.boxplot(x=df[col], ax=ax)
    ax.set_title(col, fontsize=9)
    ax.set_xlabel("")
plt.tight_layout()
plt.savefig(OUT_DIR + "/iqr_boxplots.png", dpi=200)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# a) distribution of stress in the two groups of the flag
sns.boxplot(x="high_risk_flag", y="stress_level", data=df, ax=axes[0])
axes[0].set_title("stress_level by high_risk_flag")

# b) share of flag = 1 in stress bins
share = df.groupby(pd.cut(df["stress_level"], [0, 2, 4, 6, 8, 10]), observed=True)["high_risk_flag"].mean()
axes[1].bar(range(len(share)), share.values * 100, color="tab:orange")
axes[1].set_xticks(range(len(share)))
axes[1].set_xticklabels([str(i) for i in share.index])
axes[1].set_xlabel("stress_level")
axes[1].set_ylabel("% with high_risk_flag = 1")
axes[1].set_title("share of high_risk_flag = 1 by stress")

# c) Spearman correlation of the flag with the numeric variables
corr_flag = df[numeric_cols + ["high_risk_flag"]].corr(method="spearman")["high_risk_flag"].drop("high_risk_flag").sort_values()
axes[2].barh(corr_flag.index, corr_flag.values,
             color=["tab:red" if v > 0 else "tab:blue" for v in corr_flag.values])
axes[2].axvline(0, color="black", linewidth=0.8)
axes[2].set_title("Spearman correlation with high_risk_flag")

plt.tight_layout()
plt.savefig(OUT_DIR + "/high_risk_flag_check.png", dpi=120)
plt.close()
print("Share of high_risk_flag = 1 by stress bin:\n", (share * 100).round(1).to_string())

print("Figures and tables saved in:", OUT_DIR)