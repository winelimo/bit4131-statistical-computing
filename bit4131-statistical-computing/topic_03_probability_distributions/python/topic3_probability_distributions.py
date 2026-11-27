"""BIT 4131 - Topic 3: Probability Distributions (Python Implementation).

Covers:
1. Worked examples for Binomial, Poisson, Normal, and Exponential distributions.
2. Continuous distribution fitting (Normal, Log-Normal, Gamma, Exponential) via MLE
   on real UCI datasets (Breast Cancer mean_area & Diabetes bmi), evaluated using
   log-likelihood, AIC, BIC, Kolmogorov-Smirnov tests, and Q-Q plots.
3. Discrete distribution fitting (Binomial & Poisson) on hourly monitoring counts
   evaluated via Chi-square goodness-of-fit tests (with tail-bin pooling).
4. Publication-grade visualizations saved to outputs/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def run_worked_examples() -> list[str]:
    """Compute theoretical moments, probabilities, and quantiles for worked examples."""
    lines = ["=" * 76, "PART 1: WORKED EXAMPLES (THEORETICAL DISTRIBUTIONS)", "=" * 76]

    # 1. Binomial worked example
    n_binom, p_binom = 20, 0.12
    binom_dist = stats.binom(n=n_binom, p=p_binom)
    lines.extend(
        [
            f"\n1. Binomial Example: X ~ Binomial(n={n_binom}, p={p_binom})",
            f"   Mean E[X] = {binom_dist.mean():.4f}, Var(X) = {binom_dist.var():.4f}, SD = {binom_dist.std():.4f}",
            f"   P(X = 3)  = {binom_dist.pmf(3):.6f}",
            f"   P(X <= 2) = {binom_dist.cdf(2):.6f}",
            f"   P(X >= 5) = {binom_dist.sf(4):.6f}",
            f"   95th percentile (quantile) = {int(binom_dist.ppf(0.95))}",
        ]
    )

    # 2. Poisson worked example
    lam_pois = 4.6
    pois_dist = stats.poisson(mu=lam_pois)
    lines.extend(
        [
            f"\n2. Poisson Example: X ~ Poisson(lambda={lam_pois})",
            f"   Mean E[X] = {pois_dist.mean():.4f}, Var(X) = {pois_dist.var():.4f}, SD = {pois_dist.std():.4f}",
            f"   P(X = 5)  = {pois_dist.pmf(5):.6f}",
            f"   P(X <= 3) = {pois_dist.cdf(3):.6f}",
            f"   P(X > 7)  = {pois_dist.sf(7):.6f}",
            f"   90th percentile (quantile) = {int(pois_dist.ppf(0.90))}",
        ]
    )

    # 3. Normal worked example
    mu_norm, sigma_norm = 72.0, 8.5
    norm_dist = stats.norm(loc=mu_norm, scale=sigma_norm)
    z_85 = (85.0 - mu_norm) / sigma_norm
    lines.extend(
        [
            f"\n3. Normal Example: X ~ Normal(mu={mu_norm}, sigma={sigma_norm})",
            f"   Z-score for x=85: z = {z_85:.4f}",
            f"   P(X > 85)         = {norm_dist.sf(85.0):.6f}",
            f"   P(65 <= X <= 80)  = {norm_dist.cdf(80.0) - norm_dist.cdf(65.0):.6f}",
            f"   Top 10% cutoff (90th pct) = {norm_dist.ppf(0.90):.4f}",
        ]
    )

    # 4. Exponential worked example
    rate_exp = 0.25
    scale_exp = 1.0 / rate_exp
    exp_dist = stats.expon(scale=scale_exp)
    lines.extend(
        [
            f"\n4. Exponential Example: T ~ Exponential(lambda={rate_exp}, scale={scale_exp:.2f} min)",
            f"   Mean E[T] = {exp_dist.mean():.4f} min, SD = {exp_dist.std():.4f} min",
            f"   P(T <= 3)  = {exp_dist.cdf(3.0):.6f}",
            f"   P(T > 5)   = {exp_dist.sf(5.0):.6f}",
            f"   Median time t_0.5 = {exp_dist.median():.4f} min",
            f"   Memoryless check P(T > 7 | T > 2) = {exp_dist.sf(7.0) / exp_dist.sf(2.0):.6f} (equals P(T > 5))",
        ]
    )
    return lines


def fit_continuous_models(values: np.ndarray, dataset_label: str) -> tuple[pd.DataFrame, dict]:
    """Fit Normal, Log-Normal, Gamma, and Exponential distributions via MLE."""
    n = len(values)
    candidates = {
        "Normal": (stats.norm, stats.norm.fit(values), 2),
        "Log-Normal": (stats.lognorm, stats.lognorm.fit(values, floc=0), 2),
        "Gamma": (stats.gamma, stats.gamma.fit(values, floc=0), 2),
        "Exponential": (stats.expon, stats.expon.fit(values, floc=0), 1),
    }

    rows = []
    fitted_dists = {}
    for name, (dist_cls, params, k_params) in candidates.items():
        frozen = dist_cls(*params)
        fitted_dists[name] = frozen
        log_lik = float(np.sum(frozen.logpdf(values)))
        aic = 2 * k_params - 2 * log_lik
        bic = k_params * np.log(n) - 2 * log_lik
        ks_stat, ks_p = stats.kstest(values, frozen.cdf)

        if name == "Normal":
            param_str = f"mu={params[0]:.4f}, sigma={params[1]:.4f}"
        elif name == "Log-Normal":
            param_str = f"s(sigma_log)={params[0]:.4f}, mu_log={np.log(params[2]):.4f}, scale={params[2]:.4f}"
        elif name == "Gamma":
            param_str = f"shape(k)={params[0]:.4f}, scale(theta)={params[2]:.4f}"
        else:
            param_str = f"rate(lambda)={1.0 / params[1]:.6f}, scale={params[1]:.4f}"

        rows.append(
            {
                "dataset": dataset_label,
                "distribution": name,
                "n": n,
                "k_params": k_params,
                "parameters": param_str,
                "log_likelihood": round(log_lik, 4),
                "aic": round(aic, 4),
                "bic": round(bic, 4),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": float(ks_p),
            }
        )

    df_res = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    return df_res, fitted_dists


def chi_square_gof_pooled(
    observed_values: np.ndarray, pmf_func, k_range: np.ndarray, n_estimated_params: int
) -> tuple[float, float, int, pd.DataFrame]:
    """Perform Chi-square GOF test by pooling adjacent categories with expected count < 5."""
    n_total = len(observed_values)
    obs_counts = np.array([np.sum(observed_values == k) for k in k_range], dtype=float)
    probs = np.array([pmf_func(k) for k in k_range], dtype=float)
    # Fold remaining tail probability beyond max(k_range) into the last bin
    tail_obs = float(np.sum(observed_values > k_range[-1]))
    obs_counts[-1] += tail_obs
    probs[-1] += max(0.0, 1.0 - float(np.sum(probs)))
    exp_counts = probs * n_total

    labels = [str(k) for k in k_range]
    labels[-1] = f">={k_range[-1]}"

    # Pool adjacent bins from left/right until all expected counts >= 5
    pooled_obs, pooled_exp, pooled_labels = [], [], []
    acc_obs, acc_exp, acc_start = 0.0, 0.0, None
    for lbl, o, e in zip(labels, obs_counts, exp_counts):
        if acc_start is None:
            acc_start = lbl
        acc_obs += o
        acc_exp += e
        if acc_exp >= 5.0:
            pooled_obs.append(acc_obs)
            pooled_exp.append(acc_exp)
            pooled_labels.append(acc_start if acc_start == lbl else f"{acc_start}..{lbl}")
            acc_obs, acc_exp, acc_start = 0.0, 0.0, None

    if acc_exp > 0 and pooled_exp:
        pooled_obs[-1] += acc_obs
        pooled_exp[-1] += acc_exp
        pooled_labels[-1] = f"{pooled_labels[-1].split('..')[0]}..{labels[-1]}"

    pooled_obs_arr = np.array(pooled_obs)
    pooled_exp_arr = np.array(pooled_exp)
    chi2_stat, p_val = stats.chisquare(
        f_obs=pooled_obs_arr, f_exp=pooled_exp_arr, ddof=n_estimated_params
    )
    dof = len(pooled_obs_arr) - 1 - n_estimated_params
    table = pd.DataFrame(
        {
            "bin": pooled_labels,
            "observed": pooled_obs_arr.astype(int),
            "expected": np.round(pooled_exp_arr, 2),
        }
    )
    return float(chi2_stat), float(p_val), dof, table


def plot_worked_discrete(out_path: Path) -> None:
    """Plot worked-example Binomial and Poisson PMFs and CDFs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # Binomial(20, 0.12)
    k_b = np.arange(0, 11)
    pmf_b = stats.binom.pmf(k_b, 20, 0.12)
    cdf_b = stats.binom.cdf(k_b, 20, 0.12)
    colors_b = ["#d95f02" if k >= 5 else "#2b6cb0" for k in k_b]
    axes[0].bar(k_b, pmf_b, color=colors_b, alpha=0.85, edgecolor="black", linewidth=0.6, label="PMF P(X=k)")
    ax0_cdf = axes[0].twinx()
    ax0_cdf.step(k_b, cdf_b, where="post", color="#1b9e77", linewidth=2.0, label="CDF P(X<=k)")
    axes[0].set_title("Binomial(n=20, p=0.12): Packet Drops\n(Orange: Tail Event X >= 5)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Dropped Packets (k)")
    axes[0].set_ylabel("PMF Probability")
    ax0_cdf.set_ylabel("Cumulative Probability", color="#1b9e77")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Poisson(4.6)
    k_p = np.arange(0, 14)
    pmf_p = stats.poisson.pmf(k_p, 4.6)
    cdf_p = stats.poisson.cdf(k_p, 4.6)
    colors_p = ["#d95f02" if k > 7 else "#2b6cb0" for k in k_p]
    axes[1].bar(k_p, pmf_p, color=colors_p, alpha=0.85, edgecolor="black", linewidth=0.6, label="PMF P(X=k)")
    ax1_cdf = axes[1].twinx()
    ax1_cdf.step(k_p, cdf_p, where="post", color="#1b9e77", linewidth=2.0, label="CDF P(X<=k)")
    axes[1].set_title("Poisson(lambda=4.6): Hourly Ticket Arrivals\n(Orange: Tail Event X > 7)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Arrivals per Hour (k)")
    axes[1].set_ylabel("PMF Probability")
    ax1_cdf.set_ylabel("Cumulative Probability", color="#1b9e77")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Worked Examples: Discrete Probability Distributions (PMF & CDF)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_worked_continuous(out_path: Path) -> None:
    """Plot worked-example Normal and Exponential PDFs with shaded probability regions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # Normal(72, 8.5)
    norm_d = stats.norm(loc=72.0, scale=8.5)
    p_mid = norm_d.cdf(80.0) - norm_d.cdf(65.0)
    p_tail = norm_d.sf(85.0)
    x_n = np.linspace(42, 102, 500)
    y_n = norm_d.pdf(x_n)
    axes[0].plot(x_n, y_n, color="#1a365d", linewidth=2.2, label="N(72, 8.5^2) PDF")
    mask_mid = (x_n >= 65) & (x_n <= 80)
    mask_tail = x_n >= 85
    axes[0].fill_between(x_n[mask_mid], y_n[mask_mid], color="#4299e1", alpha=0.35, label=f"P(65 <= X <= 80) = {p_mid:.4f}")
    axes[0].fill_between(x_n[mask_tail], y_n[mask_tail], color="#e53e3e", alpha=0.45, label=f"P(X > 85) = {p_tail:.4f}")
    axes[0].axvline(72.0, color="black", linestyle="--", linewidth=1.1, label="Mean mu = 72")
    axes[0].set_title("Normal Distribution: Assessment Scores", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Score (x)")
    axes[0].set_ylabel("Probability Density f(x)")
    axes[0].legend(fontsize=8.5, loc="upper left")
    axes[0].grid(alpha=0.35)

    # Exponential(lambda=0.25)
    exp_d = stats.expon(scale=4.0)
    p_e_left = exp_d.cdf(3.0)
    p_e_right = exp_d.sf(5.0)
    x_e = np.linspace(0, 18, 500)
    y_e = exp_d.pdf(x_e)
    axes[1].plot(x_e, y_e, color="#1a365d", linewidth=2.2, label="Exp(lambda=0.25) PDF")
    mask_e_left = x_e <= 3.0
    mask_e_right = x_e >= 5.0
    axes[1].fill_between(x_e[mask_e_left], y_e[mask_e_left], color="#38a169", alpha=0.35, label=f"P(T <= 3) = {p_e_left:.4f}")
    axes[1].fill_between(x_e[mask_e_right], y_e[mask_e_right], color="#e53e3e", alpha=0.40, label=f"P(T > 5) = {p_e_right:.4f}")
    axes[1].axvline(4.0, color="black", linestyle="--", linewidth=1.1, label="Mean E[T] = 4.0 min")
    axes[1].set_title("Exponential Distribution: Service Time", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Time T (minutes)")
    axes[1].set_ylabel("Probability Density f(t)")
    axes[1].legend(fontsize=8.5, loc="upper right")
    axes[1].grid(alpha=0.35)

    fig.suptitle("Worked Examples: Continuous Probability Distributions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_fits(
    area_vals: np.ndarray,
    area_dists: dict,
    bmi_vals: np.ndarray,
    bmi_dists: dict,
    dropped_vals: np.ndarray,
    p_hat: float,
    arrivals_vals: np.ndarray,
    lam_hat: float,
    out_path: Path,
) -> None:
    """Create 2x2 visualization of fitted curves against histograms and empirical PMFs."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)

    # Top-left: UCI Breast Cancer mean_area
    ax = axes[0, 0]
    ax.hist(area_vals, bins=32, density=True, color="#cbd5e0", edgecolor="#4a5568", alpha=0.75, label="Observed Histogram")
    x_grid = np.linspace(area_vals.min() * 0.9, area_vals.max() * 1.02, 400)
    styles = [("Normal", "#e53e3e", "--"), ("Gamma", "#38a169", "-."), ("Log-Normal", "#2b6cb0", "-")]
    for name, color, ls in styles:
        ax.plot(x_grid, area_dists[name].pdf(x_grid), color=color, linestyle=ls, linewidth=2.1, label=f"{name} MLE")
    ax.set_title("UCI Breast Cancer: mean_area (n=569)\nContinuous Distribution Fitting", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Mean Tumor Area")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Top-right: UCI Diabetes BMI
    ax = axes[0, 1]
    ax.hist(bmi_vals, bins=26, density=True, color="#cbd5e0", edgecolor="#4a5568", alpha=0.75, label="Observed Histogram")
    x_grid_b = np.linspace(bmi_vals.min() * 0.95, bmi_vals.max() * 1.03, 400)
    for name, color, ls in styles:
        ax.plot(x_grid_b, bmi_dists[name].pdf(x_grid_b), color=color, linestyle=ls, linewidth=2.1, label=f"{name} MLE")
    ax.set_title("UCI Diabetes: BMI (n=442)\nContinuous Distribution Fitting", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Body Mass Index (kg/m^2)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Bottom-left: Binomial fit on dropped_packets
    ax = axes[1, 0]
    k_vals = np.arange(0, int(dropped_vals.max()) + 2)
    emp_freq = np.array([np.mean(dropped_vals == k) for k in k_vals])
    fit_pmf = stats.binom.pmf(k_vals, n=25, p=p_hat)
    ax.bar(k_vals, emp_freq, color="#90cdf4", edgecolor="#2b6cb0", alpha=0.8, label="Empirical Relative Freq")
    ax.plot(k_vals, fit_pmf, "o-", color="#c53030", linewidth=2.0, markersize=6, label=f"Fitted Binomial(25, p={p_hat:.4f})")
    ax.set_title("Monitoring Counts: Dropped Packets (n_hours=200)\nBinomial MLE Fit", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Dropped Packets per Batch of 25")
    ax.set_ylabel("Probability / Relative Frequency")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    # Bottom-right: Poisson fit on ticket_arrivals
    ax = axes[1, 1]
    k_a = np.arange(0, int(arrivals_vals.max()) + 2)
    emp_freq_a = np.array([np.mean(arrivals_vals == k) for k in k_a])
    fit_pmf_a = stats.poisson.pmf(k_a, mu=lam_hat)
    ax.bar(k_a, emp_freq_a, color="#9ae6b4", edgecolor="#276749", alpha=0.8, label="Empirical Relative Freq")
    ax.plot(k_a, fit_pmf_a, "s-", color="#9b2c2c", linewidth=2.0, markersize=6, label=f"Fitted Poisson(lambda={lam_hat:.4f})")
    ax.set_title("Monitoring Counts: Ticket Arrivals (n_hours=200)\nPoisson MLE Fit", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Arrivals per Hour")
    ax.set_ylabel("Probability / Relative Frequency")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Dataset Analysis: Histograms & Fitted Probability Curves (Topic 3)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_qq_comparison(area_vals: np.ndarray, area_dists: dict, out_path: Path) -> None:
    """Create Q-Q plots comparing Normal, Gamma, and Log-Normal fits on mean_area."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)
    models = ["Normal", "Gamma", "Log-Normal"]

    for ax, name in zip(axes, models):
        dist = area_dists[name]
        stats.probplot(area_vals, dist=dist, plot=ax)
        ax.get_lines()[0].set_markerfacecolor("#2b6cb0")
        ax.get_lines()[0].set_markeredgecolor("#2b6cb0")
        ax.get_lines()[0].set_markersize(4.0)
        ax.get_lines()[0].set_alpha(0.7)
        ax.get_lines()[1].set_color("#e53e3e")
        ax.get_lines()[1].set_linewidth(1.8)
        ax.set_title(f"{name} Q-Q Plot (mean_area)", fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.3)

    fig.suptitle("Goodness-of-Fit Diagnostics: Q-Q Plots for UCI Breast Cancer mean_area", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_lines = run_worked_examples()

    # Load datasets
    bc_df = pd.read_csv(DATA_DIR / "breast_cancer_diagnostic.csv")
    diab_df = pd.read_csv(DATA_DIR / "diabetes_clinical.csv")
    cnt_df = pd.read_csv(DATA_DIR / "network_monitoring_counts.csv")

    area_vals = bc_df["mean_area"].to_numpy(dtype=float)
    bmi_vals = diab_df["bmi"].to_numpy(dtype=float)

    df_area_fit, area_dists = fit_continuous_models(area_vals, "UCI Breast Cancer (mean_area)")
    df_bmi_fit, bmi_dists = fit_continuous_models(bmi_vals, "UCI Diabetes (bmi)")
    all_fits = pd.concat([df_area_fit, df_bmi_fit], ignore_index=True)
    all_fits.to_csv(OUTPUT_DIR / "fit_comparison.csv", index=False)

    # Fitted probability queries on UCI Breast Cancer mean_area
    emp_gt_800 = float(np.mean(area_vals > 800.0))
    logn_gt_800 = float(area_dists["Log-Normal"].sf(800.0))
    norm_gt_800 = float(area_dists["Normal"].sf(800.0))
    emp_q90 = float(np.quantile(area_vals, 0.90))
    logn_q90 = float(area_dists["Log-Normal"].ppf(0.90))

    # Discrete dataset analysis
    dropped = cnt_df["dropped_packets"].to_numpy(dtype=int)
    arrivals = cnt_df["ticket_arrivals"].to_numpy(dtype=int)
    p_hat = float(np.mean(dropped) / 25.0)
    lam_hat = float(np.mean(arrivals))

    chi2_b, p_b, dof_b, tbl_b = chi_square_gof_pooled(
        dropped, lambda k: stats.binom.pmf(k, n=25, p=p_hat), np.arange(0, 9), n_estimated_params=1
    )
    chi2_p, p_p, dof_p, tbl_p = chi_square_gof_pooled(
        arrivals, lambda k: stats.poisson.pmf(k, mu=lam_hat), np.arange(0, 11), n_estimated_params=1
    )

    report_lines.extend(
        [
            "\n" + "=" * 76,
            "PART 2: CONTINUOUS DATASET ANALYSIS (UCI BREAST CANCER & UCI DIABETES)",
            "=" * 76,
            f"\nUCI Breast Cancer mean_area (n={len(area_vals)}): "
            f"mean={area_vals.mean():.2f}, median={np.median(area_vals):.2f}, "
            f"sd={area_vals.std(ddof=1):.2f}, skewness={stats.skew(area_vals):.4f}",
            df_area_fit.to_string(index=False),
            f"\nTail probability comparison P(mean_area > 800):",
            f"   Empirical proportion = {emp_gt_800:.4f}",
            f"   Log-Normal MLE       = {logn_gt_800:.4f}",
            f"   Normal MLE           = {norm_gt_800:.4f}",
            f"   90th percentile: Empirical={emp_q90:.2f}, Log-Normal={logn_q90:.2f}",
            f"\nUCI Diabetes bmi (n={len(bmi_vals)}): "
            f"mean={bmi_vals.mean():.2f}, median={np.median(bmi_vals):.2f}, "
            f"sd={bmi_vals.std(ddof=1):.2f}, skewness={stats.skew(bmi_vals):.4f}",
            df_bmi_fit.to_string(index=False),
            "\n" + "=" * 76,
            "PART 3: DISCRETE DATASET ANALYSIS (NETWORK MONITORING COUNTS, n=200)",
            "=" * 76,
            f"\n1. Dropped Packets per batch of 25: sample mean={dropped.mean():.4f}, var={dropped.var(ddof=1):.4f}",
            f"   MLE Binomial p_hat = {p_hat:.4f}",
            f"   Chi-square GOF: chi2 = {chi2_b:.4f}, df = {dof_b}, p-value = {p_b:.4f}",
            tbl_b.to_string(index=False),
            f"\n2. Ticket Arrivals per hour: sample mean={arrivals.mean():.4f}, var={arrivals.var(ddof=1):.4f} (dispersion ratio var/mean={arrivals.var(ddof=1)/arrivals.mean():.4f})",
            f"   MLE Poisson lambda_hat = {lam_hat:.4f}",
            f"   Chi-square GOF: chi2 = {chi2_p:.4f}, df = {dof_p}, p-value = {p_p:.4f}",
            tbl_p.to_string(index=False),
        ]
    )

    summary_text = "\n".join(report_lines)
    (OUTPUT_DIR / "topic3_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)

    # Generate all figures
    plot_worked_discrete(OUTPUT_DIR / "fig1_discrete_pmf_cdf.png")
    plot_worked_continuous(OUTPUT_DIR / "fig2_continuous_pdf_cdf.png")
    plot_dataset_fits(
        area_vals,
        area_dists,
        bmi_vals,
        bmi_dists,
        dropped,
        p_hat,
        arrivals,
        lam_hat,
        OUTPUT_DIR / "fig3_distribution_fitting_histogram.png",
    )
    plot_qq_comparison(area_vals, area_dists, OUTPUT_DIR / "fig4_qq_plots.png")
    print(f"\nSaved plots and tables to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
