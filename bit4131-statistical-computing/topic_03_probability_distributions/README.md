# Topic 3: Probability Distributions

**Course:** BIT 4131 — Statistical Computing and Reporting  
**Libraries Used:**  
- **Python:** `scipy.stats`, `numpy`, `pandas`, `matplotlib`  
- **R:** `stats`, `MASS`, `fitdistrplus`  

---

## 1. Theoretical Explanation

A **probability distribution** characterizes how total probability mass or density is allocated across the possible outcomes of a random variable $X$:

- **Discrete random variables** take countable values $x \in \mathcal{X}$ and are governed by a **Probability Mass Function (PMF)** $p(x) = P(X = x) \ge 0$ with $\sum_{x \in \mathcal{X}} p(x) = 1$:
  - **Binomial Distribution** $\operatorname{Binomial}(n, p)$: Models the number of successes in $n$ independent Bernoulli trials, each with success probability $p \in (0, 1)$.
  - **Poisson Distribution** $\operatorname{Poisson}(\lambda)$: Models the count of independent events occurring in a fixed time or space interval at average rate $\lambda > 0$. It arises as the rare-event limit of $\operatorname{Binomial}(n, p)$ as $n \to \infty$, $p \to 0$ with $np = \lambda$.
- **Continuous random variables** take values on uncountable intervals and are governed by a **Probability Density Function (PDF)** $f(x) \ge 0$ with $\int_{-\infty}^{\infty} f(x)\,dx = 1$:
  - **Normal (Gaussian) Distribution** $\mathcal{N}(\mu, \sigma^2)$: Symmetric bell-shaped distribution centered at $\mu$ with spread $\sigma > 0$, central to the Central Limit Theorem.
  - **Exponential Distribution** $\operatorname{Exp}(\lambda)$: Models waiting times between Poisson events at rate $\lambda > 0$, uniquely possessing the **memoryless property**.
  - **Gamma Distribution** $\operatorname{Gamma}(k, \theta)$: Two-parameter positive skewed distribution generalizing the Exponential ($k=1$).
  - **Log-Normal Distribution** $\operatorname{LogNormal}(\mu_{\log}, \sigma_{\log}^2)$: Positive right-skewed distribution where $\ln(X) \sim \mathcal{N}(\mu_{\log}, \sigma_{\log}^2)$, common in biological size/area measurements and multiplicative growth processes.

For **parameter estimation and model selection**, **Maximum Likelihood Estimation (MLE)** finds $\hat{\theta} = \arg\max_\theta \sum_{i=1}^n \ln f(x_i \mid \theta)$. Competing distributions are evaluated using:
1. **AIC** $= 2k - 2\ell$ and **BIC** $= k\ln(n) - 2\ell$ (lower is better; penalizes extra parameters $k$).
2. **Kolmogorov–Smirnov (KS) goodness-of-fit test** for continuous models: $D = \sup_x |F_n(x) - \hat{F}(x)|$.
3. **Chi-square ($\chi^2$) goodness-of-fit test** for discrete models (pooling tail bins where expected counts $E_i < 5$).
4. **Q-Q plots** comparing empirical quantiles against theoretical model quantiles.

---

## 2. Mathematical Formulation

| Distribution | Support | PMF / PDF | Mean $\mathbb{E}[X]$ | Variance $\operatorname{Var}(X)$ | MLE Estimator(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Binomial**$(n, p)$ | $\{0, 1, \dots, n\}$ | $P(X=x) = \binom{n}{x} p^x (1-p)^{n-x}$ | $np$ | $np(1-p)$ | $\hat{p} = \bar{x} / n$ |
| **Poisson**$(\lambda)$ | $\{0, 1, 2, \dots\}$ | $P(X=x) = \dfrac{\lambda^x e^{-\lambda}}{x!}$ | $\lambda$ | $\lambda$ | $\hat{\lambda} = \bar{x}$ |
| **Normal**$(\mu, \sigma^2)$ | $(-\infty, \infty)$ | $f(x) = \dfrac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\dfrac{(x-\mu)^2}{2\sigma^2}\right)$ | $\mu$ | $\sigma^2$ | $\hat{\mu}=\bar{x},\; \hat{\sigma}^2=\dfrac{1}{n}\sum (x_i-\bar{x})^2$ |
| **Exponential**$(\lambda)$ | $[0, \infty)$ | $f(x) = \lambda e^{-\lambda x}$ | $\dfrac{1}{\lambda}$ | $\dfrac{1}{\lambda^2}$ | $\hat{\lambda} = \dfrac{1}{\bar{x}}$ |
| **Gamma**$(k, \theta)$ | $(0, \infty)$ | $f(x) = \dfrac{x^{k-1} e^{-x/\theta}}{\Gamma(k)\theta^k}$ | $k\theta$ | $k\theta^2$ | Numerical MLE for $(k, \theta)$ |
| **Log-Normal**$(\mu_{\log}, \sigma_{\log}^2)$ | $(0, \infty)$ | $f(x) = \dfrac{1}{x\sigma_{\log}\sqrt{2\pi}}\exp\!\left(-\dfrac{(\ln x - \mu_{\log})^2}{2\sigma_{\log}^2}\right)$ | $e^{\mu_{\log}+\sigma_{\log}^2/2}$ | $(e^{\sigma_{\log}^2}-1)e^{2\mu_{\log}+\sigma_{\log}^2}$ | $\hat{\mu}_{\log}=\overline{\ln x},\; \hat{\sigma}_{\log}^2=\dfrac{1}{n}\sum(\ln x_i-\hat{\mu}_{\log})^2$ |

The **Cumulative Distribution Function (CDF)** is $F(x) = P(X \le x)$, and the **survival function** is $S(x) = 1 - F(x) = P(X > x)$.

---

## 3. Worked Examples & Implementation

- **Python Script:** [`python/topic3_probability_distributions.py`](python/topic3_probability_distributions.py)
- **R Script:** [`r/topic3_probability_distributions.R`](r/topic3_probability_distributions.R)

### Worked Example Problems
1. **Binomial ($n = 20, p = 0.12$):** A network link transmits batches of 20 packets with independent drop probability $0.12$. Compute $\mathbb{E}[X]$, $\operatorname{Var}(X)$, $P(X=3)$, $P(X \le 2)$, $P(X \ge 5)$, and the 95th percentile.
2. **Poisson ($\lambda = 4.6$):** An IT helpdesk receives an average of $4.6$ tickets per hour. Compute $P(X=5)$, $P(X \le 3)$, $P(X > 7)$, and the 90th percentile.
3. **Normal ($\mu = 72.0, \sigma = 8.5$):** Assessment scores follow $\mathcal{N}(72, 8.5^2)$. Compute the $z$-score for $x=85$, $P(X > 85)$, $P(65 \le X \le 80)$, and the top-10% score cutoff.
4. **Exponential ($\lambda = 0.25\text{ min}^{-1}$):** Mean service time is $1/\lambda = 4.0$ min. Compute $P(T \le 3)$, $P(T > 5)$, median service time $t_{0.5} = \ln(2)/\lambda$, and verify the memoryless property $P(T > 7 \mid T > 2) = P(T > 5)$.

Run locally from repository root:
```bash
python topic_03_probability_distributions/python/topic3_probability_distributions.py
# Or in R:
Rscript topic_03_probability_distributions/r/topic3_probability_distributions.R
```

---

## 4. Dataset Analysis

Three datasets in [`../data/`](../data/) are analyzed:
1. **UCI Breast Cancer Wisconsin (Diagnostic)** (`breast_cancer_diagnostic.csv`, $n = 569$): Real clinical morphometric measurements. We model `mean_area` (sample mean $= 654.89$, median $= 551.10$, SD $= 351.91$, skewness $= 1.6414$) across Normal, Log-Normal, Gamma, and Exponential MLE fits.
2. **UCI Diabetes Clinical Cohort** (`diabetes_clinical.csv`, $n = 442$): Real clinical baseline measurements. We model `bmi` (sample mean $= 26.38\text{ kg/m}^2$, median $= 25.70$, SD $= 4.42$, skewness $= 0.5961$) across the same four candidate distributions.
3. **Network Monitoring Counts** (`network_monitoring_counts.csv`, $n = 200$ hourly windows, synthetic seed `4131`):
   - `dropped_packets` out of $n = 25$ inspected packets per batch (fit Binomial MLE $\hat{p}$).
   - `ticket_arrivals` per hour (fit Poisson MLE $\hat{\lambda}$ and check dispersion ratio $s^2 / \bar{x}$).

---

## 5. Expected Statistical Output

Full raw console output and tables are saved in [`python/outputs/topic3_summary.txt`](python/outputs/topic3_summary.txt) and [`python/outputs/fit_comparison.csv`](python/outputs/fit_comparison.csv).

### Worked Examples Summary

| Distribution | Parameters | Moments | Computed Probabilities & Quantiles |
| :--- | :--- | :--- | :--- |
| **Binomial** | $n=20,\; p=0.12$ | $\mathbb{E}[X]=2.4000$, $\operatorname{SD}=1.4533$ | $P(X=3)=0.224210$, $P(X\le 2)=0.563132$, $P(X\ge 5)=0.082719$, $Q_{0.95}=5$ |
| **Poisson** | $\lambda=4.6$ | $\mathbb{E}[X]=4.6000$, $\operatorname{SD}=2.1448$ | $P(X=5)=0.172526$, $P(X\le 3)=0.325706$, $P(X>7)=0.095051$, $Q_{0.90}=7$ |
| **Normal** | $\mu=72.0,\; \sigma=8.5$ | $z(85)=1.5294$ | $P(X>85)=0.063081$, $P(65\le X\le 80)=0.621589$, $Q_{0.90}=82.8932$ |
| **Exponential** | $\lambda=0.25\text{ min}^{-1}$ | $\mathbb{E}[T]=4.0000$, $\operatorname{SD}=4.0000$ | $P(T\le 3)=0.527633$, $P(T>5)=0.286505$, Median $=2.7726\text{ min}$, $P(T>7\mid T>2)=0.286505$ |

### Continuous Distribution Fitting Comparison (MLE)

| Dataset (Feature) | Model | MLE Parameters | Log-Likelihood | AIC | BIC | KS $D$ | KS $p$-value |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **UCI Breast Cancer** (`mean_area`, $n=569$) | **Log-Normal** | $\hat{\sigma}_{\log}=0.4827,\; \hat{\mu}_{\log}=6.3632$ | **-4013.61** | **8031.22** | **8039.90** | **0.0633** | `2.01e-02` |
| UCI Breast Cancer (`mean_area`, $n=569$) | Gamma | $k=4.2823,\; \theta=152.9307$ | -4036.30 | 8076.59 | 8085.28 | 0.0975 | `3.71e-05` |
| UCI Breast Cancer (`mean_area`, $n=569$) | Normal | $\hat{\mu}=654.89,\; \hat{\sigma}=351.60$ | -4143.14 | 8290.29 | 8298.97 | 0.1560 | `1.49e-12` |
| UCI Breast Cancer (`mean_area`, $n=569$) | Exponential | $\hat{\lambda}=0.001527$ | -4258.66 | 8519.32 | 8523.67 | 0.2973 | `4.40e-45` |
| **UCI Diabetes** (`bmi`, $n=442$) | **Log-Normal** | $\hat{\sigma}_{\log}=0.1640,\; \hat{\mu}_{\log}=3.2589$ | **-1268.51** | **2541.01** | **2549.19** | **0.0381** | **0.5313** |
| UCI Diabetes (`bmi`, $n=442$) | Gamma | $k=36.9682,\; \theta=0.7135$ | -1271.76 | 2547.51 | 2555.70 | 0.0490 | 0.2312 |
| UCI Diabetes (`bmi`, $n=442$) | Normal | $\hat{\mu}=26.38,\; \hat{\sigma}=4.41$ | -1283.36 | 2570.71 | 2578.89 | 0.0701 | 0.0246 |
| UCI Diabetes (`bmi`, $n=442$) | Exponential | $\hat{\lambda}=0.037914$ | -1888.42 | 3778.84 | 3782.93 | 0.5007 | `5.36e-103` |

### Discrete Goodness-of-Fit Results ($n = 200$ hours)

| Variable | Fitted Model | MLE Estimate | Sample Mean / Var | $\chi^2$ Statistic | df | $p$-value | Decision ($\alpha=0.05$) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `dropped_packets` ($m=25$) | Binomial$(25, \hat{p})$ | $\hat{p} = 0.1112$ | $\bar{x}=2.7800,\; s^2=2.7654$ | 8.6159 | 5 | **0.1254** | Fail to reject Binomial fit |
| `ticket_arrivals` | Poisson$(\hat{\lambda})$ | $\hat{\lambda} = 4.7700$ | $\bar{x}=4.7700,\; s^2=4.2885$ | 5.4642 | 7 | **0.6035** | Fail to reject Poisson fit |

---

## 6. Interpretation of Results & Visualizations

### Worked Example Visualizations
![Worked Discrete PMF and CDF](python/outputs/fig1_discrete_pmf_cdf.png)

![Worked Continuous PDFs](python/outputs/fig2_continuous_pdf_cdf.png)

### Dataset Histograms, Fitted Probability Curves & Q-Q Diagnostics
![Dataset Histograms and Fitted Curves](python/outputs/fig3_distribution_fitting_histogram.png)

![Q-Q Plot Diagnostics for Breast Cancer Mean Area](python/outputs/fig4_qq_plots.png)

### Key Statistical Interpretations
1. **Skewed Physical Measurements vs. Normal Assumption (`mean_area`):** Tumor area (`mean_area`) is strictly positive and strongly right-skewed ($\text{skewness}=1.64$). Consequently, the symmetric Normal distribution exhibits the worst two-parameter AIC ($8290.29$) and assigns implausible density below zero (clearly visible in the Normal Q-Q plot). The **Log-Normal distribution** achieves the lowest AIC ($8031.22$, $\Delta\text{AIC} = 259.07$ better than Normal) and closely matches empirical tail risk: $P(\text{mean\_area} > 800) = 0.2527$ under Log-Normal vs. $0.2408$ empirically, whereas Normal overestimates it at $0.3399$. (The slight residual KS significance $p = 0.020$ reflects the bimodal mixture of benign and malignant sub-populations.)
2. **Moderate Right-Skew in Clinical BMI (`bmi`):** For UCI Diabetes `bmi`, skewness is mild ($0.5961$). Both **Log-Normal** ($\text{KS } p = 0.5313$) and **Gamma** ($\text{KS } p = 0.2312$) pass the goodness-of-fit check comfortably at $\alpha = 0.05$, while the Normal model is marginally rejected ($p = 0.0246$) due to the right tail of higher-BMI patients.
3. **Discrete Count Adequacy:** For hourly ticket arrivals, the sample dispersion ratio is $s^2 / \bar{x} = 4.2885 / 4.7700 = 0.8991 \approx 1$, consistent with Poisson equi-dispersion, and the pooled $\chi^2$ test ($\chi^2 = 5.4642, \text{df}=7, p=0.6035$) confirms strong agreement with $\operatorname{Poisson}(4.77)$. Similarly, dropped packets align well with $\operatorname{Binomial}(25, 0.1112)$ ($\chi^2 = 8.6159, \text{df}=5, p=0.1254$).
