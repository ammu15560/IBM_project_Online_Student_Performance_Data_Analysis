# 🎓 Online Student Performance — Data Analysis

A complete end-to-end data analysis project exploring how demographic and socioeconomic factors influence student academic performance, using the **Students Performance in Exams** dataset from Kaggle.

---

## 👩‍💻 Project Details

| Field | Details |
|---|---|
| **Student Name** | Amritha Varshini |
| **Roll Number** | 26250111 |
| **Branch** | MCA |
| **Year** | 1st Year |
| **College** | St. Aloysius |
| **Date** | 19/12/2026 |

---

## 📌 Project Overview

This project analyzes the academic performance of **1,000 students** across three subjects — **Mathematics**, **Reading**, and **Writing** — alongside five background attributes: gender, race/ethnicity, parental level of education, lunch plan, and test preparation course status.

The goal is to identify patterns, relationships, and significant factors that influence student outcomes.

**Data Source:** [Kaggle — Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

---

## 📁 Project Structure

```
IBM_Project/
│
├── data.csv                  # Raw dataset (1,000 student records, 8 columns)
│
├── analyze.py                # Main pipeline: load → clean → stats → 9 charts → stats.json
├── dist_charts.py            # Distribution analysis: histograms, box plots, categorical bar charts
├── corr_charts.py            # Correlation analysis: heatmaps, scatter plots, feature vs score bars
├── corr_check.py             # Quick console correlation check script
│
└── output/
    ├── report.html           # 📊 Full interactive HTML report (open in browser)
    ├── dashboard.html        # Dashboard view
    ├── stats.json            # Descriptive statistics export
    ├── dist_stats.json       # Distribution statistics export
    ├── img_b64.json          # Base64 image exports
    │
    ├── 01_score_distribution.png
    ├── 02_gender_scores.png
    ├── 03_test_prep_impact.png
    ├── 04_parent_edu_scores.png
    ├── 05_ethnicity_scores.png
    ├── 06_lunch_scores.png
    ├── 07_pass_fail_pie.png
    ├── 08_correlation_heatmap.png
    ├── 09_math_vs_reading_scatter.png
    │
    ├── d1_score_histograms.png       # Distribution charts (dist_charts.py)
    ├── d2_score_boxplots.png
    ├── d3_gender_dist.png
    ├── d4_ethnicity_dist.png
    ├── d5_parent_edu_dist.png
    ├── d6_lunch_testprep_dist.png
    ├── d7_gender_boxplots.png
    │
    ├── c1_score_heatmap.png          # Correlation charts (corr_charts.py)
    ├── c2_score_scatter_pairs.png
    ├── c3_cat_correlation_bar.png
    ├── c4_full_heatmap.png
    ├── c5_avg_by_factor.png
    └── c6_scatter_vs_avg.png
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | Kaggle — Students Performance in Exams |
| **Records** | 1,000 students |
| **Columns** | 8 |
| **Categorical columns** | gender, race/ethnicity, parental level of education, lunch, test preparation course |
| **Numerical columns** | math score, reading score, writing score (range: 0–100) |
| **Missing values** | None |
| **Duplicates** | None |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Python 3** | Core programming language |
| **pandas** | Data loading, cleaning, and aggregation |
| **NumPy** | Numerical computations and statistical calculations |
| **Matplotlib** | All chart and visualization generation |
| **HTML / CSS / JavaScript** | Interactive report with built-in AI Assistant |
| **Groq API (LLaMA 3)** | AI Assistant powering the Q&A chat in the report |

---

## ⚙️ How to Run

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib
```

### 2. Run the full analysis pipeline

```bash
python analyze.py
```

Outputs: 9 chart PNGs + `stats.json` saved to `output/`

### 3. Run distribution analysis

```bash
python dist_charts.py
```

Outputs: 7 distribution chart PNGs + `dist_stats.json` saved to `output/`

### 4. Run correlation analysis

```bash
python corr_charts.py
```

Outputs: 6 correlation chart PNGs saved to `output/`

### 5. Quick correlation check (console output only)

```bash
python corr_check.py
```

### 6. View the report

Open `output/report.html` in any web browser — no server required.

---

## 📈 Key Findings

### 🏆 Overall Performance
- **71.5%** of students passed (average score ≥ 60)
- Average scores: Math **66.1** · Reading **69.2** · Writing **68.1**
- Reading is the strongest subject on average

### ⚧ Gender
- Males score **+5 pts** higher in Math
- Females score **+7 pts** higher in Reading and **+9 pts** higher in Writing

### 📚 Test Preparation
- Completing the test prep course boosts scores by **+5.6 pts** (Math), **+7.4 pts** (Reading), **+9.9 pts** (Writing)
- Strongest single *actionable* factor (Pearson r = 0.256)

### 🍱 Lunch Type (Socioeconomic Signal)
- Students on standard lunch score **+11.1 pts** more in Math than free/reduced lunch students
- **Strongest single predictor** of average score (Pearson r = 0.287)

### 🎓 Parental Education
- Clear upward trend: higher parental education → higher scores
- Master's degree students score **+10.3 pts** above High School-level parents

### 🌍 Ethnicity
- Group E scores highest (avg ~72.75), Group A scores lowest (avg ~63.0)
- 12-point Math gap between top and bottom groups

### 🔗 Correlations
| Pair | Pearson r | Strength |
|---|---|---|
| Reading ↔ Writing | 0.954 | Very Strong |
| Math ↔ Reading | 0.815 | Strong |
| Math ↔ Writing | 0.799 | Strong |
| Lunch ↔ Avg Score | 0.287 | Moderate |
| Test Prep ↔ Avg Score | 0.256 | Moderate |

---

## 🧹 Data Cleaning

| Check | Found | Action |
|---|---|---|
| Missing values | 0 | None required |
| Duplicate rows | 0 | None required |
| Whitespace in categories | 0 | None required |
| Case inconsistency | 0 | None required |
| Out-of-range score (Math = 0) | 1 row | Row removed |

One row (Row #59) was removed — it had Math=0, Reading=17, Writing=10. The only zero math score in the entire dataset, combined with extreme low values across all three subjects, indicated a data entry error or absent/invalid record. Final dataset: **999 valid rows**.

---

## 🤖 AI Assistant (in report)

The HTML report includes a built-in **AI chat assistant** powered by [Groq](https://console.groq.com) (LLaMA 3 8B model).

**How to use:**
1. Open `output/report.html` in a browser
2. Scroll to the **AI Assistant** section at the bottom
3. Enter your free [Groq API key](https://console.groq.com) (`gsk_...`)
4. Ask any question about the data, analysis, or findings

> Your API key is used only in your browser and is never stored or transmitted anywhere except directly to the Groq API.

---

## 📄 License

This project is submitted as an academic assignment. Dataset credit: [Kaggle — Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams).
