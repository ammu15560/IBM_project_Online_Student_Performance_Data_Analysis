"""
Correlation analysis charts for the Student Performance dataset.
1. Full heatmap (numerical + encoded categorical)
2. Score-to-score scatter matrix
3. Bar chart: categorical feature correlation strength vs avg_score
4. Scatter: math vs reading, math vs writing, reading vs writing (3 panels)
5. Grouped bar: avg_score by each categorical factor
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, warnings
warnings.filterwarnings("ignore")

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load + clean ──────────────────────────────────────────────────────────────
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df = df.drop_duplicates().dropna()
df = df.rename(columns={"race/ethnicity": "ethnicity",
                         "parental_level_of_education": "parent_edu",
                         "test_preparation_course": "test_prep"})
score_cols = ["math_score", "reading_score", "writing_score"]
for c in score_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=score_cols)
df = df[~((df["math_score"] < 1) | (df["reading_score"] < 1) | (df["writing_score"] < 1))].reset_index(drop=True)
df["avg_score"] = df[score_cols].mean(axis=1).round(2)

# encode categoricals
df["gender_n"]    = (df["gender"] == "female").astype(int)
df["lunch_n"]     = (df["lunch"] == "standard").astype(int)
df["test_prep_n"] = (df["test_prep"] == "completed").astype(int)
edu_map = {"some high school": 1, "high school": 2, "some college": 3,
           "associate's degree": 4, "bachelor's degree": 5, "master's degree": 6}
df["parent_edu_n"] = df["parent_edu"].map(edu_map)
eth_map = {"group A": 1, "group B": 2, "group C": 3, "group D": 4, "group E": 5}
df["ethnicity_n"] = df["ethnicity"].map(eth_map)

GRID  = "#e5e7eb"
BG    = "#f7f8fa"
BLUE  = "#3b82d4"
GREEN = "#0d7a55"
PURP  = "#7c5cd8"
RED   = "#e85d5d"
ORG   = "#f4a942"

def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{name}.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  saved {name}.png")

# ─────────────────────────────────────────────────────────────────────────────
# C1 — Score-to-score correlation heatmap (4×4: 3 scores + avg)
# ─────────────────────────────────────────────────────────────────────────────
score_all = score_cols + ["avg_score"]
corr_s = df[score_all].corr().round(3)
labels_s = ["Math", "Reading", "Writing", "Average"]

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr_s.values, cmap="Blues", vmin=0.75, vmax=1.0)
ax.set_xticks(range(len(labels_s))); ax.set_yticks(range(len(labels_s)))
ax.set_xticklabels(labels_s, fontsize=11); ax.set_yticklabels(labels_s, fontsize=11)
for i in range(len(labels_s)):
    for j in range(len(labels_s)):
        val = corr_s.values[i, j]
        txt_col = "white" if val > 0.93 else "#1f2328"
        strength = "Very Strong" if val > 0.9 else "Strong" if val > 0.8 else "Moderate"
        ax.text(j, i - 0.12, f"{val:.3f}", ha="center", va="center",
                fontsize=11, fontweight="bold", color=txt_col)
        if i != j:
            ax.text(j, i + 0.22, f"({strength})", ha="center", va="center",
                    fontsize=7.5, color=txt_col, alpha=0.85)
ax.set_title("Score Correlation Heatmap", fontsize=13, fontweight="bold", pad=12)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
save("c1_score_heatmap")

# ─────────────────────────────────────────────────────────────────────────────
# C2 — Scatter pair plots: 3 score combinations (3 panels)
# ─────────────────────────────────────────────────────────────────────────────
pairs = [("math_score", "reading_score", "Math", "Reading", BLUE),
         ("math_score", "writing_score", "Math", "Writing", GREEN),
         ("reading_score", "writing_score", "Reading", "Writing", PURP)]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle("Score-to-Score Scatter Plots", fontsize=14, fontweight="bold", y=1.02)

for ax, (xcol, ycol, xl, yl, col) in zip(axes, pairs):
    r = df[xcol].corr(df[ycol])
    ax.scatter(df[xcol], df[ycol], alpha=0.25, s=14, color=col)
    # regression line
    m, b = np.polyfit(df[xcol], df[ycol], 1)
    x_line = np.linspace(df[xcol].min(), df[xcol].max(), 200)
    ax.plot(x_line, m * x_line + b, color=RED, linewidth=2, label=f"r = {r:.3f}")
    ax.set_xlabel(f"{xl} Score", fontsize=10); ax.set_ylabel(f"{yl} Score", fontsize=10)
    ax.set_title(f"{xl} vs {yl}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_facecolor(BG)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)

save("c2_score_scatter_pairs")

# ─────────────────────────────────────────────────────────────────────────────
# C3 — Categorical feature correlation strength (bar chart)
# ─────────────────────────────────────────────────────────────────────────────
cat_labels = ["Lunch Type\n(standard=1)", "Test Prep\n(completed=1)",
              "Parent Education\n(1–6 scale)", "Ethnicity\n(A=1 → E=5)",
              "Gender\n(female=1)"]
cat_r = [0.2872, 0.2559, 0.2018, 0.1861, 0.1361]
bar_colors = [GREEN if r >= 0.25 else BLUE if r >= 0.18 else ORG for r in cat_r]

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.barh(cat_labels, cat_r, color=bar_colors, edgecolor="white", height=0.55)
for bar, r in zip(bars, cat_r):
    ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
            f"r = {r:.4f}", va="center", fontsize=10, fontweight="bold")
ax.axvline(0.25, color=RED, linewidth=1.2, linestyle="--", alpha=0.7, label="r = 0.25 (moderate)")
ax.axvline(0.10, color=ORG, linewidth=1.0, linestyle=":", alpha=0.7, label="r = 0.10 (weak)")
ax.set_xlabel("Pearson r with Average Score", fontsize=11)
ax.set_title("Categorical Feature Correlation with Average Score", fontsize=13, fontweight="bold")
ax.set_xlim(0, 0.38); ax.legend(fontsize=9, loc="lower right")
ax.set_facecolor(BG); ax.xaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)
save("c3_cat_correlation_bar")

# ─────────────────────────────────────────────────────────────────────────────
# C4 — Full 9×9 heatmap (all encoded features + scores)
# ─────────────────────────────────────────────────────────────────────────────
full_cols = ["gender_n", "ethnicity_n", "parent_edu_n", "lunch_n", "test_prep_n",
             "math_score", "reading_score", "writing_score", "avg_score"]
full_labels = ["Gender", "Ethnicity", "Parent\nEdu", "Lunch", "Test\nPrep",
               "Math", "Reading", "Writing", "Average"]
full_corr = df[full_cols].corr().round(3)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(full_corr.values, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
ax.set_xticks(range(9)); ax.set_yticks(range(9))
ax.set_xticklabels(full_labels, fontsize=10, rotation=0)
ax.set_yticklabels(full_labels, fontsize=10)
for i in range(9):
    for j in range(9):
        val = full_corr.values[i, j]
        txt_col = "white" if abs(val) > 0.65 else "#1f2328"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=8.5, color=txt_col)
ax.set_title("Full Correlation Matrix — All Features", fontsize=13, fontweight="bold", pad=12)
cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
cb.set_label("Pearson r", fontsize=10)
# draw grid lines between cells
for x in np.arange(-0.5, 9, 1):
    ax.axhline(x, color="white", linewidth=0.8)
    ax.axvline(x, color="white", linewidth=0.8)
save("c4_full_heatmap")

# ─────────────────────────────────────────────────────────────────────────────
# C5 — Avg score by each categorical factor (4 panels)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Average Score by Each Categorical Factor", fontsize=14, fontweight="bold")

# 5a — Gender
ax = axes[0, 0]
gdf = df.groupby("gender")["avg_score"].mean().round(2)
bars = ax.bar(gdf.index, gdf.values, color=[PURP, BLUE], edgecolor="white", width=0.5)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{b.get_height():.2f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("by Gender", fontsize=11, fontweight="bold")
ax.set_ylabel("Avg Score"); ax.set_ylim(60, 76)
ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)

# 5b — Lunch
ax = axes[0, 1]
ldf = df.groupby("lunch")["avg_score"].mean().round(2)
bars = ax.bar(ldf.index, ldf.values, color=[RED, GREEN], edgecolor="white", width=0.5)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{b.get_height():.2f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("by Lunch Type", fontsize=11, fontweight="bold")
ax.set_ylabel("Avg Score"); ax.set_ylim(55, 78)
ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)

# 5c — Test Prep
ax = axes[1, 0]
tdf = df.groupby("test_prep")["avg_score"].mean().round(2)
bars = ax.bar(tdf.index, tdf.values, color=[BLUE, PURP], edgecolor="white", width=0.5)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{b.get_height():.2f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("by Test Preparation", fontsize=11, fontweight="bold")
ax.set_ylabel("Avg Score"); ax.set_ylim(60, 78)
ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)

# 5d — Parent edu
ax = axes[1, 1]
edu_order = ["some high school","high school","some college",
             "associate's degree","bachelor's degree","master's degree"]
short_edu  = ["Some HS","High Sch","Some Col","Assoc","Bach","Master"]
edf = df.groupby("parent_edu")["avg_score"].mean().reindex(edu_order).round(2)
bars = ax.bar(short_edu, edf.values, color=BLUE, edgecolor="white", alpha=0.85)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{b.get_height():.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_title("by Parental Education", fontsize=11, fontweight="bold")
ax.set_ylabel("Avg Score"); ax.set_ylim(58, 78)
ax.tick_params(axis="x", labelsize=8)
ax.set_facecolor(BG); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)

plt.tight_layout()
save("c5_avg_by_factor")

# ─────────────────────────────────────────────────────────────────────────────
# C6 — Scatter: avg_score vs each encoded categorical (2×3 panels)
# ─────────────────────────────────────────────────────────────────────────────
cat_pairs = [
    ("lunch_n",     "Lunch (0=free, 1=standard)", ORG),
    ("test_prep_n", "Test Prep (0=none, 1=done)", BLUE),
    ("parent_edu_n","Parent Education (1–6)",     GREEN),
    ("ethnicity_n", "Ethnicity (A=1 → E=5)",      PURP),
    ("gender_n",    "Gender (0=male, 1=female)",  RED),
]
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
fig.suptitle("Average Score vs Each Feature — Scatter with Trend Line", fontsize=13, fontweight="bold", y=1.02)

for ax, (xcol, xl, col) in zip(axes, cat_pairs):
    r = df[xcol].corr(df["avg_score"])
    # jitter x for binary vars
    jitter = np.random.default_rng(42).uniform(-0.1, 0.1, size=len(df))
    ax.scatter(df[xcol] + jitter, df["avg_score"], alpha=0.18, s=10, color=col)
    m, b = np.polyfit(df[xcol], df["avg_score"], 1)
    xs = np.linspace(df[xcol].min(), df[xcol].max(), 100)
    ax.plot(xs, m*xs+b, color=RED, linewidth=2.2, label=f"r={r:.3f}")
    ax.set_xlabel(xl, fontsize=8.5); ax.set_ylabel("Avg Score", fontsize=9)
    ax.legend(fontsize=9); ax.set_facecolor(BG)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)

save("c6_scatter_vs_avg")

print("\n✅ Correlation charts saved to ./output/")
