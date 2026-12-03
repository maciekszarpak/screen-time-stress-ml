import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/processed/data_clean_features.csv"
OUT_DIR = "results/eda_plots"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print("Rows:", len(df), "Columns:", df.shape[1])

sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{name}.png", dpi=120)
    plt.close()
    print("saved:", name)


def mean_by_bins(x, y, bins, labels=None):
    # mean of y in the bins of x, with the standard error 
    groups = df.groupby(pd.cut(df[x], bins, labels=labels), observed=True)[y]
    out = groups.agg(["mean", "std", "size"])
    out["se"] = out["std"] / np.sqrt(out["size"])
    return out


# 1. distributions of the two target variables
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["stress_level"], bins=30, kde=True, ax=axes[0])
axes[0].set_title("stress_level (peaks at 1 and 10)")
sns.histplot(df["productivity_score"], bins=30, kde=True, ax=axes[1])
axes[1].set_title("productivity_score")
save("01_targets_distribution")

# 2. screen time vs stress
# 2a. mean stress in screen time bins
bins = [0, 2, 4, 6, 8, 10, 12, 14, 24]
res = mean_by_bins("device_hours_per_day", "stress_level", bins)
plt.figure(figsize=(9, 5))
plt.bar(range(len(res)), res["mean"], yerr=res["se"], capsize=4)
plt.xticks(range(len(res)), [str(i) for i in res.index], rotation=30)
for i, n in enumerate(res["size"]):
    plt.text(i, 0.2, f"n={n}", ha="center", color="white", fontsize=8)
plt.xlabel("screen time (hours per day)")
plt.ylabel("mean stress")
plt.title("Mean stress by screen time (threshold effect around 10 h)")
save("02a_stress_by_screen_time")

# 2b. scatter + mean line
plt.figure(figsize=(9, 5))
plt.scatter(df["device_hours_per_day"], df["stress_level"], alpha=0.2, s=10)
mid = [(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])]
plt.plot(mid[:len(res)], res["mean"], color="red", marker="o", label="mean in bin")
plt.xlabel("screen time (hours per day)")
plt.ylabel("stress_level")
plt.title("Screen time vs stress (not a straight line)")
plt.legend()
save("02b_scatter_screen_stress")

# 2c. stress for the over 10 h flag
plt.figure(figsize=(6, 5))
sns.boxplot(x="over_10h_screen_flag", y="stress_level", data=df)
plt.title("Stress: screen time <= 10 h (0) vs > 10 h (1)")
save("02c_box_over_10h_flag")

# 3. sleep vs stress
res = mean_by_bins("sleep_hours", "stress_level", [0, 5, 6, 7, 8, 9, 10, 12])
plt.figure(figsize=(9, 5))
plt.bar(range(len(res)), res["mean"], yerr=res["se"], capsize=4, color="tab:green")
plt.xticks(range(len(res)), [str(i) for i in res.index], rotation=30)
for i, n in enumerate(res["size"]):
    plt.text(i, 0.2, f"n={n}", ha="center", color="white", fontsize=8)
plt.xlabel("sleep (hours)")
plt.ylabel("mean stress")
plt.title("Mean stress by sleep time (decreases, flattens above 8-9 h)")
save("03a_stress_by_sleep")

# 3a2. stress for the short sleep flag
plt.figure(figsize=(6, 5))
sns.boxplot(x="short_sleep_flag", y="stress_level", data=df)
plt.title("Stress: sleep >= 6 h (0) vs < 6 h (1)")
save("03a2_box_short_sleep_flag")

# 3b. sleep and screen time together
screen_bins = pd.cut(df["device_hours_per_day"], [0, 4, 6, 8, 10, 12, 24])
sleep_bins = pd.cut(df["sleep_hours"], [0, 5, 6, 7, 8, 9, 12])
pivot = df.pivot_table(values="stress_level", index=sleep_bins, columns=screen_bins,
                       aggfunc="mean", observed=True)
counts = df.pivot_table(values="stress_level", index=sleep_bins, columns=screen_bins,
                        aggfunc="size", observed=True)
MIN_N = 10  # cells with fewer people are hidden
pivot = pivot.where(counts >= MIN_N)
plt.figure(figsize=(9, 6))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd")
plt.xlabel("screen time (hours per day)")
plt.ylabel("sleep (hours)")
plt.title(f"Mean stress: sleep x screen time")
save("03b_heatmap_sleep_screen")

# 4. productivity (a negative result is also a result)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), ["device_hours_per_day", "sleep_hours", "stress_level",
                                  "focus_score", "happiness_score", "study_mins"]):
    ax.scatter(df[col], df["productivity_score"], alpha=0.15, s=8)
    r = df[col].corr(df["productivity_score"], method="spearman")
    ax.set_title(f"{col} (Spearman = {r:.3f})")
    ax.set_ylabel("productivity_score")
save("04a_productivity_scatter")

res = mean_by_bins("stress_level", "productivity_score", [0, 2, 4, 6, 8, 10])
plt.figure(figsize=(8, 5))
plt.bar(range(len(res)), res["mean"], yerr=res["se"], capsize=4, color="tab:purple")
plt.xticks(range(len(res)), [str(i) for i in res.index])
plt.ylim(0, 100)
plt.xlabel("stress level")
plt.ylabel("mean productivity")
plt.title("Mean productivity by stress level (flat = no relation)")
save("04b_productivity_by_stress")

r, p = stats.spearmanr(df["stress_level"], df["productivity_score"])
print(f"Spearman stress ~ productivity: r = {r:.3f}, p = {p:.3f}")

# 5. correlations
num_cols = [c for c in df.select_dtypes("number").columns if df[c].nunique() > 2]
corr = df[num_cols].corr(method="spearman")

plt.figure(figsize=(14, 11))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
plt.title("Spearman correlation matrix")
save("05a_correlation_matrix")

with_stress = corr["stress_level"].drop("stress_level").sort_values()
with_stress.round(3).to_csv(f"{OUT_DIR}/correlations_with_stress.csv")
plt.figure(figsize=(8, 8))
plt.barh(with_stress.index, with_stress.values,
         color=["tab:red" if v > 0 else "tab:blue" for v in with_stress.values])
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Spearman correlation with stress_level")
plt.title("What goes with stress (correlation is not causation)")
save("05b_correlations_with_stress")

# 6. new features
# social_share, digital_load_index and hours_over10 are created in clean_and_features.py
# hours_over10 = hours of screen time above 10 h (0 for 10 h or less)
fig, axes = plt.subplots(1, 4, figsize=(21, 4.5))
axes[0].scatter(df["social_share"], df["stress_level"], alpha=0.15, s=8)
axes[0].set_title("social_share vs stress (%.3f)" %
                  df["social_share"].corr(df["stress_level"], method="spearman"))
axes[1].scatter(df["digital_load_index"], df["stress_level"], alpha=0.15, s=8)
axes[1].set_title("digital_load_index vs stress (%.3f)" %
                  df["digital_load_index"].corr(df["stress_level"], method="spearman"))
axes[2].scatter(df["device_hours_per_day"], df["stress_level"], alpha=0.15, s=8)
axes[2].set_title("device_hours_per_day vs stress (%.3f)" %
                  df["device_hours_per_day"].corr(df["stress_level"], method="spearman"))
# most points have hours_over10 = 0, so the interesting part is the people above 10 h
axes[3].scatter(df["hours_over10"], df["stress_level"], alpha=0.15, s=8)
axes[3].set_title("hours_over10 vs stress (%.3f)" %
                  df["hours_over10"].corr(df["stress_level"], method="spearman"))
for ax in axes:
    ax.set_ylabel("stress_level")
save("06_new_features_vs_stress")

# 6b. hours_over10 only for the people above 10 h
over = df[df["hours_over10"] > 0]
plt.figure(figsize=(8, 5))
plt.scatter(over["hours_over10"], over["stress_level"], alpha=0.3, s=12)
plt.xlabel("hours above 10 h of screen time")
plt.ylabel("stress_level")
plt.title("Stress among people with more than 10 h (n=%d, Spearman = %.3f)" %
          (len(over), over["hours_over10"].corr(over["stress_level"], method="spearman")))
save("06b_hours_over10_above_threshold")

# 7. categorical groups
cat_cols = [c for c in ["gender", "device_type", "daily_role", "education_level",
                        "income_level", "region"] if c in df.columns]
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for ax, col in zip(axes.ravel(), cat_cols):
    sns.barplot(x=col, y="stress_level", data=df, ax=ax, errorbar="se")
    ax.set_title(f"mean stress by {col}")
    ax.tick_params(axis="x", rotation=30)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
save("07_stress_by_categories")

print("\nAll plots saved in:", OUT_DIR)