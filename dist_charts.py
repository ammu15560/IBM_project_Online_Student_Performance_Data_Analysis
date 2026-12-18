"""
Distribution analysis charts for the Student Performance dataset.
Produces histograms + box plots for numerical columns,
and bar charts for all categorical columns.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json, os, warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load + clean (mirror analyze.py) ─────────────────────────────────────────
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df = df.drop_duplicates().dropna()
df = df.rename(columns={
    "race/ethnicity": "ethnicity",
    "parental_level_of_education": "parent_edu",
    "test_preparation_course": "test_prep"
})
score_cols = ["math_score", "reading_score", "writing_score"]
for c in score_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=score_cols)
df = df[~((df["math_score"] < 1) | (df["reading_score"] < 1) | (df["writing_score"] < 1))].reset_index(drop=True)

GRID  = "#e5e7eb"
BG    = "#f7f8fa"
BLUE  = "#3b82d4"
GREEN = "#0d7a55"
PURP  = "#7c5cd8"
NUM_COLORS = [BLUE, GREEN, PURP]

def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{name}.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  saved {name}.png")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D1 — Histogram + KDE overlay for each score (3 panels)
# ─────────────────────────────────────────────────────────────────────────────
labels = ["Math Score", "Reading Score", "Writing Score"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle("Score Distributions — Histograms with Normal Curve", fontsize=14, fontweight="bold", y=1.02)

for ax, col, lbl, color in zip(axes, score_cols, labels, NUM_COLORS):
    s = df[col]
    n, bins, patches = ax.hist(s, bins=25, color=color, edgecolor="white",
                                linewidth=0.5, alpha=0.85, density=True)
    # Normal curve overlay
    mu, sigma = s.mean(), s.std()
    x = np.linspace(s.min(), s.max(), 300)
    normal_curve = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    ax.plot(x, normal_curve, color="#e85d5d", linewidth=2, linestyle="--", label="Normal curve")
    ax.axvline(mu,     color="#e85d5d", linewidth=1.4, linestyle="-",  alpha=0.8, label=f"Mean {mu:.1f}")
    ax.axvline(s.median(), color="#f4a942", linewidth=1.4, linestyle=":", alpha=0.9, label=f"Median {s.median():.0f}")
    sk = ((s - mu)**3).mean() / sigma**3
    ax.set_title(f"{lbl}\nskew = {sk:+.3f}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Score"); ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.set_facecolor(BG)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)

save("d1_score_histograms")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D2 — Box plots for all three scores side by side
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
data_bp = [df["math_score"], df["reading_score"], df["writing_score"]]
bp = ax.boxplot(data_bp, patch_artist=True, notch=False,
                medianprops=dict(color="#e85d5d", linewidth=2.2),
                whiskerprops=dict(linewidth=1.5),
                capprops=dict(linewidth=1.5),
                flierprops=dict(marker="o", markersize=4, alpha=0.5))
for patch, color in zip(bp["boxes"], NUM_COLORS):
    patch.set_facecolor(color); patch.set_alpha(0.75)
ax.set_xticklabels(["Math", "Reading", "Writing"], fontsize=11)
ax.set_ylabel("Score"); ax.set_title("Box Plots — Score Spread & Outliers", fontsize=13, fontweight="bold")
ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)

# Annotate medians
for i, col in enumerate(score_cols, 1):
    med = df[col].median()
    ax.text(i, med + 1.2, f"{med:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#e85d5d")

save("d2_score_boxplots")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D3 — Gender distribution (bar)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
vc = df["gender"].value_counts()
bars = ax.bar(vc.index, vc.values, color=[BLUE, PURP], edgecolor="white", width=0.5)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
            f"{bar.get_height():,}\n({bar.get_height()/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Gender Distribution", fontsize=13, fontweight="bold")
ax.set_ylabel("Count"); ax.set_ylim(0, max(vc.values) * 1.2)
ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)
save("d3_gender_dist")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D4 — Ethnicity distribution (horizontal bar)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
vc = df["ethnicity"].value_counts().sort_values()
colors_eth = [BLUE, GREEN, PURP, "#f4a942", "#e85d5d"]
bars = ax.barh(vc.index, vc.values, color=colors_eth, edgecolor="white", height=0.6)
for bar in bars:
    ax.text(bar.get_width() + 4, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():,}  ({bar.get_width()/len(df)*100:.1f}%)",
            va="center", fontsize=9)
ax.set_title("Race / Ethnicity Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Count"); ax.set_xlim(0, vc.max() * 1.25)
ax.set_facecolor(BG); ax.xaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)
save("d4_ethnicity_dist")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D5 — Parental education distribution (horizontal bar, ordered)
# ─────────────────────────────────────────────────────────────────────────────
edu_order = ["some high school", "high school", "some college",
             "associate's degree", "bachelor's degree", "master's degree"]
edu_vc = df["parent_edu"].value_counts().reindex(edu_order)
fig, ax = plt.subplots(figsize=(8, 4))
bar_colors = [BLUE]*6
bars = ax.barh(edu_vc.index, edu_vc.values, color=bar_colors, edgecolor="white", height=0.6, alpha=0.85)
for bar in bars:
    ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():,}  ({bar.get_width()/len(df)*100:.1f}%)",
            va="center", fontsize=9)
ax.set_title("Parental Level of Education Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Count"); ax.set_xlim(0, edu_vc.max() * 1.3)
ax.set_facecolor(BG); ax.xaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)
save("d5_parent_edu_dist")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D6 — Lunch + Test Prep distributions (2 panels)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
fig.suptitle("Lunch Type & Test Preparation Distributions", fontsize=13, fontweight="bold", y=1.02)

for ax, col, title, clrs in zip(
    axes,
    ["lunch", "test_prep"],
    ["Lunch Type", "Test Preparation Course"],
    [[GREEN, "#e85d5d"], [BLUE, PURP]]
):
    vc = df[col].value_counts()
    bars = ax.bar(vc.index, vc.values, color=clrs, edgecolor="white", width=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
                f"{bar.get_height():,}\n({bar.get_height()/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Count"); ax.set_ylim(0, max(vc.values) * 1.25)
    ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)

save("d6_lunch_testprep_dist")

# ─────────────────────────────────────────────────────────────────────────────
# CHART D7 — Combined box plot: scores by gender (shows spread per group)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle("Score Distribution by Gender — Box Plots", fontsize=13, fontweight="bold", y=1.02)
genders = ["female", "male"]
g_colors = [PURP, BLUE]

for ax, col, lbl in zip(axes, score_cols, labels):
    data_g = [df[df["gender"] == g][col] for g in genders]
    bp = ax.boxplot(data_g, patch_artist=True, notch=False,
                    medianprops=dict(color="#e85d5d", linewidth=2),
                    whiskerprops=dict(linewidth=1.4),
                    capprops=dict(linewidth=1.4),
                    flierprops=dict(marker="o", markersize=3.5, alpha=0.5))
    for patch, color in zip(bp["boxes"], g_colors):
        patch.set_facecolor(color); patch.set_alpha(0.72)
    ax.set_xticklabels(["Female", "Male"], fontsize=10)
    ax.set_title(lbl, fontsize=11, fontweight="bold")
    ax.set_ylabel("Score"); ax.set_facecolor(BG)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)

save("d7_gender_boxplots")

print("\n✅ Distribution charts saved to ./output/")

# ─────────────────────────────────────────────────────────────────────────────
# Export distribution stats JSON
# ─────────────────────────────────────────────────────────────────────────────
dist_stats = {}
for col in score_cols:
    s = df[col]
    mu, sigma = s.mean(), s.std()
    sk = float(((s - mu)**3).mean() / sigma**3)
    ku = float(((s - mu)**4).mean() / sigma**4 - 3)
    q1, q3 = float(s.quantile(.25)), float(s.quantile(.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    outliers_low  = int((s < lo).sum())
    outliers_high = int((s > hi).sum())
    dist_stats[col] = {
        "mean": round(float(mu), 2), "median": float(s.median()),
        "std": round(float(sigma), 2),
        "skew": round(sk, 3), "kurtosis": round(ku, 3),
        "q1": q1, "q3": q3, "iqr": iqr,
        "fence_low": round(lo, 1), "fence_high": round(hi, 1),
        "outliers_low": outliers_low, "outliers_high": outliers_high,
        "distribution_shape": (
            "Approximately Normal (slight left skew)" if abs(sk) < 0.3
            else "Left-skewed (negative skew)" if sk < 0
            else "Right-skewed (positive skew)"
        )
    }

cat_cols = ["gender", "ethnicity", "parent_edu", "lunch", "test_prep"]
cat_stats = {}
for col in cat_cols:
    vc = df[col].value_counts()
    total = len(df)
    cat_stats[col] = {k: {"count": int(v), "pct": round(v/total*100, 1)} for k, v in vc.items()}

with open(f"{OUT_DIR}/dist_stats.json", "w") as f:
    json.dump({"numerical": dist_stats, "categorical": cat_stats}, f, indent=2)
print("  saved dist_stats.json")
