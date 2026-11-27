# BIT 4131: Statistical Computing and Reporting — Topics 3 & 6

Group work implementation covering **Topic 3 (Probability Distributions)** and **Topic 6 (Hypothesis Testing)** with theoretical explanations, mathematical formulations, worked examples, real-world open dataset analyses, expected statistical outputs, interpretations, and publication-grade visualizations in **Python** and **R**.

---

## Topics Covered

| # | Presentation Concept | Python Libraries | R Libraries | Report & Code |
| :---: | :--- | :--- | :--- | :--- |
| **3** | **Probability Distributions** | `scipy.stats`, `numpy`, `pandas`, `matplotlib` | `stats`, `MASS`, `fitdistrplus` | [`topic_03_probability_distributions/README.md`](topic_03_probability_distributions/README.md) |
| **6** | **Hypothesis Testing** | `scipy.stats`, `statsmodels`, `pandas`, `matplotlib` | `stats`, `car`, `rstatix` | [`topic_06_hypothesis_testing/README.md`](topic_06_hypothesis_testing/README.md) |

---

## Repository Structure

```text
bit4131-statistical-computing/
├── README.md
├── requirements.txt
├── data/
│   ├── prepare_datasets.py
│   ├── breast_cancer_diagnostic.csv       # Real UCI Breast Cancer Wisconsin dataset (n = 569)
│   ├── diabetes_clinical.csv              # Real UCI Diabetes clinical dataset (n = 442)
│   ├── network_monitoring_counts.csv      # Synthetic discrete monitoring counts (n = 200, seed = 4131)
│   └── paired_workshop_scores.csv         # Synthetic paired pre/post scores (n = 36, seed = 4132)
├── topic_03_probability_distributions/
│   ├── README.md                          # Deliverables 1–6 (Theory, Math, Examples, Results, Plots)
│   ├── python/
│   │   ├── topic3_probability_distributions.py
│   │   └── outputs/                       # Generated tables, summary text, and PNG figures
│   └── r/
│       └── topic3_probability_distributions.R
└── topic_06_hypothesis_testing/
    ├── README.md                          # Deliverables 1–6 (Theory, Math, Examples, Results, Plots)
    ├── python/
    │   ├── topic6_hypothesis_testing.py
    │   └── outputs/                       # Generated tables, summary text, and PNG figures
    └── r/
        └── topic6_hypothesis_testing.R
```

---

## Quick Start (Reproducing All Results)

### 1. Python Setup & Execution
```bash
pip install -r requirements.txt
python data/prepare_datasets.py
python topic_03_probability_distributions/python/topic3_probability_distributions.py
python topic_06_hypothesis_testing/python/topic6_hypothesis_testing.py
```

### 2. R Setup & Execution
```r
install.packages(c("MASS", "fitdistrplus", "car", "rstatix"))
```
```bash
Rscript topic_03_probability_distributions/r/topic3_probability_distributions.R
Rscript topic_06_hypothesis_testing/r/topic6_hypothesis_testing.R
```

---

## Visual Highlights (Deliverables 3–6)

### Topic 3: Continuous & Discrete Distribution Fitting
![Topic 3 Histograms and Fitted Curves](topic_03_probability_distributions/python/outputs/fig3_distribution_fitting_histogram.png)

### Topic 6: Statistical Significance vs. Effect Size Summary
![Topic 6 Summary Dashboard](topic_06_hypothesis_testing/python/outputs/fig4_pvalue_effect_size_summary.png)
