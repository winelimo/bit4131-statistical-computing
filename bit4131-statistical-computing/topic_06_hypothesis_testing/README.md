# Topic 6: Hypothesis Testing

**Course:** BIT 4131 — Statistical Computing and Reporting  
**Libraries Used:**  
- **Python:** `scipy.stats`, `statsmodels`, `numpy`, `pandas`, `matplotlib`  
- **R:** `stats`, `car`, `rstatix`  

---

## 1. Theoretical Explanation

**Statistical hypothesis testing** provides a formal decision framework for evaluating claims about population parameters using sample evidence:

1. **Formulate Hypotheses:**
   - **Null Hypothesis ($H_0$):** The baseline / no-effect / status-quo statement (always contains equality, e.g., $\mu = \mu_0$ or $\mu_1 - \mu_2 = 0$).
   - **Alternative Hypothesis ($H_1$):** The research claim, specified as **two-sided** ($\mu \ne \mu_0$), **right-tailed** ($\mu > \mu_0$), or **left-tailed** ($\mu < \mu_0$).
2. **Choose Significance Level ($\alpha$) & Understand Error Trade-offs:**
   - **Type I Error ($\alpha$):** Rejecting $H_0$ when $H_0$ is true (false positive; fixed here at $\alpha = 0.05$).
   - **Type II Error ($\beta$):** Failing to reject $H_0$ when $H_1$ is true (false negative); **Statistical Power** $= 1 - \beta$.
3. **Verify Assumptions Before Selecting the Test:**
   - **Normality:** Checked via Shapiro–Wilk test ($W$ statistic) or large-sample CLT ($n \ge 30$).
   - **Homogeneity of Variance:** Checked via **Levene's test** ($H_0: \sigma_1^2 = \sigma_2^2$). When equal variances are rejected, **Welch's $t$-test** is preferred over Student's $t$-test because it does not assume $\sigma_1^2 = \sigma_2^2$.
   - **Non-parametric Sensitivity Check:** When distributions are skewed or contain outliers, the **Mann–Whitney $U$** test evaluates rank-order shifts without normality assumptions.
4. **Compute Test Statistic, $p$-value, Confidence Interval & Effect Size:**
   - The **$p$-value** is the probability, assuming $H_0$ is true, of observing a test statistic at least as extreme as the observed value.
   - **Decision Rule:** Reject $H_0$ if $p < \alpha$; otherwise fail to reject $H_0$.
   - **Practical Significance:** Report **Cohen's $d$** (or $d_z$ for paired designs) and **95% confidence intervals**, because large samples can yield tiny $p$-values for trivially small effects.

---

## 2. Mathematical Formulation

| Hypothesis Test | Test Statistic Formula | Degrees of Freedom / Distribution | Effect Size / Interval |
| :--- | :--- | :--- | :--- |
| **One-Sample $Z$-test** (known $\sigma$) | $Z = \dfrac{\bar{x} - \mu_0}{\sigma / \sqrt{n}}$ | $Z \sim \mathcal{N}(0, 1)$ under $H_0$ | $d = \dfrac{\bar{x} - \mu_0}{\sigma}$, $\bar{x} \pm z_{\alpha/2}\dfrac{\sigma}{\sqrt{n}}$ |
| **One-Sample $t$-test** (unknown $\sigma$) | $t = \dfrac{\bar{x} - \mu_0}{s / \sqrt{n}}$ | $t \sim t_{\nu},\; \nu = n - 1$ | $d = \dfrac{\bar{x} - \mu_0}{s}$, $\bar{x} \pm t_{\alpha/2,\nu}\dfrac{s}{\sqrt{n}}$ |
| **Welch's Two-Sample $t$-test** ($\sigma_1^2 \ne \sigma_2^2$) | $t = \dfrac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}$ | $\nu \approx \dfrac{\left(\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}\right)^2}{\frac{(s_1^2/n_1)^2}{n_1-1} + \frac{(s_2^2/n_2)^2}{n_2-1}}$ | $d = \dfrac{\bar{x}_1 - \bar{x}_2}{s_{\text{pooled}}}$, $s_{\text{pooled}} = \sqrt{\dfrac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}}$ |
| **Paired-Sample $t$-test** ($d_i = y_i - x_i$) | $t = \dfrac{\bar{d} - 0}{s_d / \sqrt{n}}$ | $t \sim t_{n-1}$ | $d_z = \dfrac{\bar{d}}{s_d}$, $\bar{d} \pm t_{\alpha/2,n-1}\dfrac{s_d}{\sqrt{n}}$ |
| **One-Sample Proportion $Z$-test** | $Z = \dfrac{\hat{p} - p_0}{\sqrt{p_0(1-p_0)/n}}$ | $Z \sim \mathcal{N}(0, 1)$ | Wilson 95% CI, diff $\hat{p} - p_0$ |
| **Two-Sample Proportion $Z$-test** | $Z = \dfrac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}}$ | $\hat{p} = \dfrac{x_1 + x_2}{n_1 + n_2}$, $Z \sim \mathcal{N}(0, 1)$ | $\hat{p}_1 - \hat{p}_2$, separate Wilson 95% CIs |

---

## 3. Worked Examples & Implementation

- **Python Script:** [`python/topic6_hypothesis_testing.py`](python/topic6_hypothesis_testing.py)
- **R Script:** [`r/topic6_hypothesis_testing.R`](r/topic6_hypothesis_testing.R)

### Worked Example Problems
1. **One-Sample $Z$-test (Two-Sided):** Delivery times have known population $\sigma = 4.5$ min. In $n = 36$ deliveries, $\bar{x} = 31.8$ min. Test $H_0: \mu = 30.0$ vs. $H_1: \mu \ne 30.0$ at $\alpha = 0.05$.
2. **One-Sample $t$-test (Right-Tailed):** Network latency measurements (ms) across $n = 12$ probes are `[18.4, 21.2, 19.8, 22.5, 20.1, 23.0, 19.5, 21.8, 20.7, 22.1, 19.9, 21.4]`. Test $H_0: \mu = 20.0$ vs. $H_1: \mu > 20.0$ at $\alpha = 0.05$.
3. **One-Sample Proportion $Z$-test (Right-Tailed):** Out of $n = 250$ transactions, $x = 38$ failed ($\hat{p} = 0.152$). Test against the $10\%$ SLA ceiling: $H_0: p = 0.10$ vs. $H_1: p > 0.10$.

Run locally from repository root:
```bash
python topic_06_hypothesis_testing/python/topic6_hypothesis_testing.py
# Or in R:
Rscript topic_06_hypothesis_testing/r/topic6_hypothesis_testing.R
```

---

## 4. Dataset Analysis

Three datasets in [`../data/`](../data/) are evaluated at $\alpha = 0.05$:
1. **UCI Diabetes (`diabetes_clinical.csv`, $n = 442$):**
   - **Analysis A:** One-sample $t$-test & large-sample $Z$-test testing whether cohort mean BMI differs from the WHO overweight threshold $\mu_0 = 25.0\text{ kg/m}^2$.
   - **Analysis C:** Two-sample Welch's $t$-test comparing 1-year disease progression (`target`) between Male ($n=207$) and Female ($n=235$) patients — demonstrating a **non-significant** outcome (`Fail to reject H0`).
2. **UCI Breast Cancer Wisconsin (`breast_cancer_diagnostic.csv`, $n = 569$):**
   - **Analysis B:** Full assumption-checked two-sample workflow comparing `mean_radius` across Malignant ($n=212$) vs. Benign ($n=357$) tumors (Shapiro–Wilk $\rightarrow$ Levene's test $\rightarrow$ Welch's $t$-test + Student's $t$-test + Mann–Whitney $U$ + Cohen's $d$ + statistical power).
   - **Analysis E:** Two-sample proportion $Z$-test comparing malignancy prevalence between High-Texture (`mean_texture > 18.84`, $n=284$) and Low-Texture (`mean_texture <= 18.84`, $n=285$) cohorts.
3. **Paired Workshop Scores (`paired_workshop_scores.csv`, $n = 36$, synthetic seed `4132`):**
   - **Analysis D:** Paired-sample $t$-test evaluating post-workshop vs. pre-workshop assessment gains (`score_gain = post - pre`), after checking Shapiro–Wilk normality of the paired differences.

---

## 5. Expected Statistical Output

Full outputs are saved in [`python/outputs/topic6_summary.txt`](python/outputs/topic6_summary.txt) and [`python/outputs/hypothesis_test_results.csv`](python/outputs/hypothesis_test_results.csv).

| Category | Test | Statistic | df | $p$-value | 95% CI | Effect Size | Decision ($\alpha=0.05$) |
| :--- | :--- | ---: | :---: | ---: | :---: | ---: | :--- |
| Worked Ex. 1 | One-sample $Z$-test (Delivery Time) | $Z = 2.4000$ | $\infty$ | `0.016395` | `[30.330, 33.270]` | $d = 0.4000$ | **Reject $H_0$** |
| Worked Ex. 2 | One-sample $t$-test (Latency $> 20$ ms) | $t = 2.1914$ | 11 | `0.025424` | `[19.996, 21.737]` | $d = 0.6326$ | **Reject $H_0$** |
| Worked Ex. 3 | One-sample Prop. $Z$-test ($p > 0.10$) | $Z = 2.7406$ | $\infty$ | `0.003066` | `[0.113, 0.202]` | $\Delta p = 0.0520$ | **Reject $H_0$** |
| UCI Diabetes | One-sample $t$-test: BMI vs. 25.0 | $t = 6.5468$ | 441 | `1.64e-10` | `[25.963, 26.789]` | $d = 0.3114$ | **Reject $H_0$** |
| UCI Breast Cancer | Levene's test: `mean_radius` variance | $F = 90.4771$ | 1, 567 | `5.28e-20` | — | — | **Reject $H_0$** (unequal var) |
| UCI Breast Cancer | Welch's $t$-test: `mean_radius` (Mal vs Ben) | $t = 22.2088$ | 289.71 | `1.68e-64` | `[4.845, 5.787]` | $d = 2.2055$ | **Reject $H_0$** |
| UCI Breast Cancer | Mann–Whitney $U$: `mean_radius` | $U = 70955.0$ | — | `2.69e-68` | — | $d = 2.2055$ | **Reject $H_0$** |
| UCI Diabetes | Welch's $t$-test: Progression (M vs F) | $t = 0.9022$ | 429.00 | `0.367445` | `[-7.832, 21.123]` | $d = 0.0862$ | **Fail to reject $H_0$** |
| Paired Workshop | Paired $t$-test: Post vs. Pre Score | $t = 10.1118$ | 35 | `6.33e-12` | `[5.919, 8.892]` | $d_z = 1.6853$ | **Reject $H_0$** |
| UCI Breast Cancer | Two-proportion $Z$-test (Texture cohorts) | $Z = 10.4372$ | $\infty$ | `1.68e-25` | $\Delta \hat{p} = 0.4231$ | $\Delta \hat{p} = 0.4231$ | **Reject $H_0$** |

---

## 6. Interpretation of Results & Visualizations

### Rejection Regions & Two-Sample Comparisons
![Rejection Regions for Worked Examples](python/outputs/fig1_ttest_rejection_region.png)

![Two-Sample Independent Tests Comparison](python/outputs/fig2_group_comparison_diagnostics.png)

### Paired-Sample, Proportion & Effect Size Summary
![Paired t-test and Two-Proportion Z-test](python/outputs/fig3_paired_and_proportion_tests.png)

![Statistical Significance vs Effect Size Dashboard](python/outputs/fig4_pvalue_effect_size_summary.png)

### Key Statistical Interpretations
1. **Why Assumption Diagnostics Matter (`mean_radius`):** Levene's test strongly rejects equal variances between Malignant ($\text{SD}=3.204$) and Benign ($\text{SD}=1.781$) tumors ($F = 90.48, p = 5.28 \times 10^{-20}$). Using Welch's $t$-test properly adjusts degrees of freedom from $567$ down to $289.71$. Malignant tumors have an average radius $5.316$ units larger (95% CI $[4.845, 5.787]$, $t=22.21, p=1.68\times 10^{-64}$), with a very large effect size ($d = 2.21$) and achieved power $\approx 1.00$. The non-parametric Mann–Whitney $U$ test ($p = 2.69 \times 10^{-68}$) confirms this conclusion is robust to mild non-normality in the malignant group.
2. **Contrasting a Non-Significant Test (`UCI Diabetes Progression by Sex`):** Male patients ($155.67 \pm 78.45$) and Female patients ($149.02 \pm 75.91$) show a difference whose 95% CI $[-7.83, 21.12]$ spans zero ($t = 0.9022, p = 0.3674$). We **fail to reject $H_0$** — there is insufficient evidence of a sex-based difference in 1-year diabetes progression (and small effect size $d = 0.086$, post-hoc power $= 0.147$).
3. **Paired Design Sensitivity (`Workshop Scores`):** Differences satisfy normality (Shapiro–Wilk $W = 0.9466, p = 0.0820$). Removing between-student baseline variability yields a highly significant mean improvement of $+7.41$ points (95% CI $[5.92, 8.89], t = 10.11, p = 6.33 \times 10^{-12}, d_z = 1.69$).
4. **Categorical Risk Difference (`Malignancy by Texture`):** Splitting tumors at median `mean_texture` ($18.84$) reveals malignancy prevalence of $58.5\%$ (95% Wilson CI $[52.6\%, 64.0\%]$) in high-texture masses vs. $16.1\%$ ($[12.3\%, 20.9\%]$) in low-texture masses ($Z = 10.44, p = 1.68 \times 10^{-25}$).
5. **Statistical vs. Practical Significance (`fig4`):** Notice how `BMI vs. 25.0` has an extreme $p$-value ($1.64 \times 10^{-10}$) due to large sample size ($n=442$) despite a modest Cohen's $d = 0.31$, whereas `mean_radius` and `Paired Workshop` show both extreme statistical significance and large practical effect sizes ($d > 1.6$).
