"""BIT 4131 - Topic 6: Hypothesis Testing (Python Implementation).

Covers:
1. Worked examples: One-sample Z-test, One-sample t-test, One-sample proportion Z-test.
2. Dataset analyses on UCI Breast Cancer, UCI Diabetes, and Paired Workshop Scores:
   - One-sample t-test & Z-test
   - Normality (Shapiro-Wilk) and Homogeneity of Variance (Levene's test)
   - Two-sample Student's t-test, Welch's t-test, Mann-Whitney U, and Cohen's d
   - Paired-sample t-test with 95% CI and paired Cohen's d_z
   - Two-sample proportion Z-test with Wilson 95% CIs
   - Statistical power analysis using statsmodels
3. Publication-grade visualizations and CSV/TXT summary outputs saved to outputs/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.weightstats import ztest, DescrStatsW, CompareMeans
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import TTestIndPower


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
ALPHA = 0.05


def decision_str(p_value: float, alpha: float = ALPHA) -> str:
    """Return formal hypothesis test decision at significance level alpha."""
    return f"Reject H0 (p < {alpha})" if p_value < alpha else f"Fail to reject H0 (p >= {alpha})"


def cohens_d_ind(g1: np.ndarray, g2: np.ndarray) -> float:
    """Compute pooled-SD Cohen's d for independent samples (g1 - g2)."""
    n1, n2 = len(g1), len(g2)
    s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    return float((np.mean(g1) - np.mean(g2)) / s_pooled)


def run_worked_examples() -> tuple[list[str], list[dict]]:
    """Run worked hypothesis-testing examples and collect structured rows."""
    lines = ["=" * 78, "PART 1: WORKED EXAMPLES (HYPOTHESIS TESTING)", "=" * 78]
    rows = []

    # 1. One-sample Z-test (known sigma)
    mu0, sigma, n, xbar = 30.0, 4.5, 36, 31.8
    se = sigma / np.sqrt(n)
    z_stat = (xbar - mu0) / se
    p_val_z = float(2.0 * stats.norm.sf(abs(z_stat)))
    z_crit = float(stats.norm.ppf(1 - ALPHA / 2))
    ci_low, ci_high = xbar - z_crit * se, xbar + z_crit * se
    lines.extend(
        [
            "\n1. Worked Example — One-Sample Z-test (Delivery Time, Two-Sided):",
            f"   H0: mu = {mu0} vs H1: mu != {mu0} (sigma={sigma}, n={n}, xbar={xbar})",
            f"   z = {z_stat:.4f} (critical +/-{z_crit:.4f}), p-value = {p_val_z:.6f}",
            f"   95% CI = [{ci_low:.4f}, {ci_high:.4f}] -> {decision_str(p_val_z)}",
        ]
    )
    rows.append(
        {
            "category": "Worked Example",
            "test_name": "One-sample Z-test (Delivery Time)",
            "statistic_name": "Z",
            "statistic": round(z_stat, 4),
            "df": "Inf",
            "p_value": p_val_z,
            "ci_95": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "effect_size": round((xbar - mu0) / sigma, 4),
            "decision": decision_str(p_val_z),
        }
    )

    # 2. One-sample t-test (right-tailed)
    latencies = np.array([18.4, 21.2, 19.8, 22.5, 20.1, 23.0, 19.5, 21.8, 20.7, 22.1, 19.9, 21.4])
    mu0_t = 20.0
    t_res = stats.ttest_1samp(latencies, popmean=mu0_t, alternative="greater")
    dsw = DescrStatsW(latencies)
    ci_t = dsw.tconfint_mean(alpha=ALPHA)
    t_crit = float(stats.t.ppf(1 - ALPHA, df=len(latencies) - 1))
    d_one = float((latencies.mean() - mu0_t) / latencies.std(ddof=1))
    lines.extend(
        [
            "\n2. Worked Example — One-Sample t-test (Network Latency, Right-Tailed):",
            f"   H0: mu = {mu0_t} vs H1: mu > {mu0_t} (n={len(latencies)}, mean={latencies.mean():.4f}, sd={latencies.std(ddof=1):.4f})",
            f"   t = {t_res.statistic:.4f} (df={len(latencies)-1}, critical={t_crit:.4f}), p-value = {t_res.pvalue:.6f}",
            f"   Two-sided 95% CI = [{ci_t[0]:.4f}, {ci_t[1]:.4f}], Cohen's d = {d_one:.4f} -> {decision_str(float(t_res.pvalue))}",
        ]
    )
    rows.append(
        {
            "category": "Worked Example",
            "test_name": "One-sample t-test (Network Latency > 20 ms)",
            "statistic_name": "t",
            "statistic": round(float(t_res.statistic), 4),
            "df": str(len(latencies) - 1),
            "p_value": float(t_res.pvalue),
            "ci_95": f"[{ci_t[0]:.3f}, {ci_t[1]:.3f}]",
            "effect_size": round(d_one, 4),
            "decision": decision_str(float(t_res.pvalue)),
        }
    )

    # 3. One-sample proportion Z-test
    count_fail, n_tx, p0 = 38, 250, 0.10
    z_prop, p_prop = proportions_ztest(count=count_fail, nobs=n_tx, value=p0, alternative="larger", prop_var=p0)
    ci_p_low, ci_p_high = proportion_confint(count_fail, n_tx, alpha=ALPHA, method="wilson")
    lines.extend(
        [
            "\n3. Worked Example — One-Sample Proportion Z-test (Transaction Failures, Right-Tailed):",
            f"   H0: p = {p0} vs H1: p > {p0} (x={count_fail}, n={n_tx}, p_hat={count_fail/n_tx:.4f})",
            f"   z = {z_prop:.4f}, p-value = {p_prop:.6f}",
            f"   Wilson 95% CI = [{ci_p_low:.4f}, {ci_p_high:.4f}] -> {decision_str(float(p_prop))}",
        ]
    )
    rows.append(
        {
            "category": "Worked Example",
            "test_name": "One-sample Proportion Z-test (Failure Rate > 0.10)",
            "statistic_name": "Z",
            "statistic": round(float(z_prop), 4),
            "df": "Inf",
            "p_value": float(p_prop),
            "ci_95": f"[{ci_p_low:.3f}, {ci_p_high:.3f}]",
            "effect_size": round(count_fail / n_tx - p0, 4),
            "decision": decision_str(float(p_prop)),
        }
    )

    return lines, rows


def run_dataset_analyses() -> tuple[list[str], pd.DataFrame, dict]:
    """Run full hypothesis testing workflow on real and paired datasets."""
    bc_df = pd.read_csv(DATA_DIR / "breast_cancer_diagnostic.csv")
    diab_df = pd.read_csv(DATA_DIR / "diabetes_clinical.csv")
    paired_df = pd.read_csv(DATA_DIR / "paired_workshop_scores.csv")

    lines = ["\n" + "=" * 78, "PART 2: DATASET HYPOTHESIS TESTING ANALYSES", "=" * 78]
    rows = []

    # A. UCI Diabetes BMI vs WHO Overweight Threshold (25.0 kg/m^2)
    bmi = diab_df["bmi"].to_numpy(dtype=float)
    t_bmi = stats.ttest_1samp(bmi, popmean=25.0, alternative="two-sided")
    z_bmi, pz_bmi = ztest(bmi, value=25.0, alternative="two-sided")
    ci_bmi = DescrStatsW(bmi).tconfint_mean(alpha=ALPHA)
    d_bmi = float((bmi.mean() - 25.0) / bmi.std(ddof=1))
    lines.extend(
        [
            "\nA. UCI Diabetes Cohort BMI vs WHO Threshold (25.0 kg/m^2), n=442:",
            f"   Sample mean = {bmi.mean():.4f}, SD = {bmi.std(ddof=1):.4f}, 95% CI = [{ci_bmi[0]:.4f}, {ci_bmi[1]:.4f}]",
            f"   One-sample t-test: t = {t_bmi.statistic:.4f} (df=441), p = {t_bmi.pvalue:.4e}",
            f"   Large-sample Z-test (statsmodels): z = {z_bmi:.4f}, p = {pz_bmi:.4e}",
            f"   Cohen's d = {d_bmi:.4f} -> {decision_str(float(t_bmi.pvalue))}",
        ]
    )
    rows.append(
        {
            "category": "Dataset: UCI Diabetes",
            "test_name": "One-sample t-test: BMI vs 25.0",
            "statistic_name": "t",
            "statistic": round(float(t_bmi.statistic), 4),
            "df": "441",
            "p_value": float(t_bmi.pvalue),
            "ci_95": f"[{ci_bmi[0]:.3f}, {ci_bmi[1]:.3f}]",
            "effect_size": round(d_bmi, 4),
            "decision": decision_str(float(t_bmi.pvalue)),
        }
    )

    # B. UCI Breast Cancer: Malignant vs Benign mean_radius
    mal_rad = bc_df.loc[bc_df["diagnosis"] == "malignant", "mean_radius"].to_numpy(dtype=float)
    ben_rad = bc_df.loc[bc_df["diagnosis"] == "benign", "mean_radius"].to_numpy(dtype=float)
    sw_mal = stats.shapiro(mal_rad)
    sw_ben = stats.shapiro(ben_rad)
    lev_rad = stats.levene(mal_rad, ben_rad)

    cm_rad = CompareMeans(DescrStatsW(mal_rad), DescrStatsW(ben_rad))
    t_welch, p_welch, df_welch = cm_rad.ttest_ind(usevar="unequal")
    ci_welch = cm_rad.tconfint_diff(alpha=ALPHA, usevar="unequal")
    t_stud, p_stud = stats.ttest_ind(mal_rad, ben_rad, equal_var=True)
    mw_u, p_mw = stats.mannwhitneyu(mal_rad, ben_rad, alternative="two-sided")
    d_rad = cohens_d_ind(mal_rad, ben_rad)
    power_rad = TTestIndPower().power(
        effect_size=abs(d_rad), nobs1=len(mal_rad), ratio=len(ben_rad) / len(mal_rad), alpha=ALPHA
    )

    lines.extend(
        [
            "\nB. UCI Breast Cancer mean_radius (Malignant n=212 vs Benign n=357):",
            f"   Malignant: mean={mal_rad.mean():.4f}, sd={mal_rad.std(ddof=1):.4f}, Shapiro-Wilk W={sw_mal.statistic:.4f} (p={sw_mal.pvalue:.4e})",
            f"   Benign:    mean={ben_rad.mean():.4f}, sd={ben_rad.std(ddof=1):.4f}, Shapiro-Wilk W={sw_ben.statistic:.4f} (p={sw_ben.pvalue:.4e})",
            f"   Levene's Test for Equal Variances: F = {lev_rad.statistic:.4f}, p = {lev_rad.pvalue:.4e} -> {decision_str(float(lev_rad.pvalue))}",
            f"   Welch's t-test (recommended): t = {t_welch:.4f} (df={df_welch:.2f}), p = {p_welch:.4e}",
            f"   95% CI for diff (Mal - Ben) = [{ci_welch[0]:.4f}, {ci_welch[1]:.4f}]",
            f"   Student's t-test (reference): t = {t_stud:.4f}, p = {p_stud:.4e}",
            f"   Mann-Whitney U (non-parametric check): U = {mw_u:.1f}, p = {p_mw:.4e}",
            f"   Cohen's d = {d_rad:.4f}, Achieved Power = {power_rad:.4f} -> {decision_str(float(p_welch))}",
        ]
    )
    rows.extend(
        [
            {
                "category": "Dataset: UCI Breast Cancer",
                "test_name": "Levene's test: mean_radius variance",
                "statistic_name": "F",
                "statistic": round(float(lev_rad.statistic), 4),
                "df": f"1, {len(mal_rad)+len(ben_rad)-2}",
                "p_value": float(lev_rad.pvalue),
                "ci_95": "N/A",
                "effect_size": float("nan"),
                "decision": decision_str(float(lev_rad.pvalue)),
            },
            {
                "category": "Dataset: UCI Breast Cancer",
                "test_name": "Welch's t-test: mean_radius (Mal vs Ben)",
                "statistic_name": "t",
                "statistic": round(float(t_welch), 4),
                "df": f"{df_welch:.2f}",
                "p_value": float(p_welch),
                "ci_95": f"[{ci_welch[0]:.3f}, {ci_welch[1]:.3f}]",
                "effect_size": round(d_rad, 4),
                "decision": decision_str(float(p_welch)),
            },
            {
                "category": "Dataset: UCI Breast Cancer",
                "test_name": "Mann-Whitney U: mean_radius (Mal vs Ben)",
                "statistic_name": "U",
                "statistic": round(float(mw_u), 2),
                "df": "N/A",
                "p_value": float(p_mw),
                "ci_95": "N/A",
                "effect_size": round(d_rad, 4),
                "decision": decision_str(float(p_mw)),
            },
        ]
    )

    # C. UCI Diabetes: Disease Progression by Sex (Female vs Male) — illustrates Fail to Reject H0
    fem_y = diab_df.loc[diab_df["sex_label"] == "female", "target"].to_numpy(dtype=float)
    male_y = diab_df.loc[diab_df["sex_label"] == "male", "target"].to_numpy(dtype=float)
    lev_diab = stats.levene(fem_y, male_y)
    cm_diab = CompareMeans(DescrStatsW(male_y), DescrStatsW(fem_y))
    t_diab, p_diab, df_diab = cm_diab.ttest_ind(usevar="unequal")
    ci_diab = cm_diab.tconfint_diff(alpha=ALPHA, usevar="unequal")
    d_diab = cohens_d_ind(male_y, fem_y)
    power_diab = TTestIndPower().power(
        effect_size=abs(d_diab), nobs1=len(male_y), ratio=len(fem_y) / len(male_y), alpha=ALPHA
    )
    lines.extend(
        [
            "\nC. UCI Diabetes Disease Progression by Sex (Male n=207 vs Female n=235):",
            f"   Male: mean={male_y.mean():.2f}, sd={male_y.std(ddof=1):.2f} | Female: mean={fem_y.mean():.2f}, sd={fem_y.std(ddof=1):.2f}",
            f"   Levene's Test: F = {lev_diab.statistic:.4f}, p = {lev_diab.pvalue:.4f}",
            f"   Welch's t-test: t = {t_diab:.4f} (df={df_diab:.2f}), p = {p_diab:.4f}",
            f"   95% CI for diff (Male - Female) = [{ci_diab[0]:.3f}, {ci_diab[1]:.3f}]",
            f"   Cohen's d = {d_diab:.4f}, Post-hoc Power = {power_diab:.4f} -> {decision_str(float(p_diab))}",
        ]
    )
    rows.append(
        {
            "category": "Dataset: UCI Diabetes",
            "test_name": "Welch's t-test: Disease Progression (Male vs Female)",
            "statistic_name": "t",
            "statistic": round(float(t_diab), 4),
            "df": f"{df_diab:.2f}",
            "p_value": float(p_diab),
            "ci_95": f"[{ci_diab[0]:.3f}, {ci_diab[1]:.3f}]",
            "effect_size": round(d_diab, 4),
            "decision": decision_str(float(p_diab)),
        }
    )

    # D. Paired-Sample t-test on Pre/Post Workshop Scores (n=36)
    pre = paired_df["pre_test_score"].to_numpy(dtype=float)
    post = paired_df["post_test_score"].to_numpy(dtype=float)
    diff = post - pre
    sw_diff = stats.shapiro(diff)
    t_pair = stats.ttest_rel(post, pre, alternative="two-sided")
    ci_pair = DescrStatsW(diff).tconfint_mean(alpha=ALPHA)
    dz_pair = float(diff.mean() / diff.std(ddof=1))
    lines.extend(
        [
            f"\nD. Paired Workshop Assessment Scores (Post vs Pre, n={len(diff)}):",
            f"   Pre mean={pre.mean():.2f} (sd={pre.std(ddof=1):.2f}), Post mean={post.mean():.2f} (sd={post.std(ddof=1):.2f})",
            f"   Mean gain = {diff.mean():.3f} (sd_diff={diff.std(ddof=1):.3f}), Shapiro-Wilk on diff W={sw_diff.statistic:.4f} (p={sw_diff.pvalue:.4f})",
            f"   Paired t-test (two-sided): t = {t_pair.statistic:.4f} (df={len(diff)-1}), p = {t_pair.pvalue:.4e}",
            f"   95% CI for mean gain = [{ci_pair[0]:.3f}, {ci_pair[1]:.3f}], Cohen's d_z = {dz_pair:.4f} -> {decision_str(float(t_pair.pvalue))}",
        ]
    )
    rows.append(
        {
            "category": "Dataset: Paired Workshop",
            "test_name": "Paired t-test: Post vs Pre Score",
            "statistic_name": "t",
            "statistic": round(float(t_pair.statistic), 4),
            "df": str(len(diff) - 1),
            "p_value": float(t_pair.pvalue),
            "ci_95": f"[{ci_pair[0]:.3f}, {ci_pair[1]:.3f}]",
            "effect_size": round(dz_pair, 4),
            "decision": decision_str(float(t_pair.pvalue)),
        }
    )

    # E. Two-Sample Proportion Z-test on UCI Breast Cancer (High vs Low mean_texture)
    med_tex = bc_df["mean_texture"].median()
    high_tex = bc_df[bc_df["mean_texture"] > med_tex]
    low_tex = bc_df[bc_df["mean_texture"] <= med_tex]
    c_high = int((high_tex["diagnosis"] == "malignant").sum())
    c_low = int((low_tex["diagnosis"] == "malignant").sum())
    n_high, n_low = len(high_tex), len(low_tex)
    z_p2, p_p2 = proportions_ztest([c_high, c_low], [n_high, n_low], alternative="two-sided")
    ci_h = proportion_confint(c_high, n_high, alpha=ALPHA, method="wilson")
    ci_l = proportion_confint(c_low, n_low, alpha=ALPHA, method="wilson")
    p_h_hat, p_l_hat = c_high / n_high, c_low / n_low
    lines.extend(
        [
            f"\nE. Two-Sample Proportion Z-test: Malignancy Rate by Texture Cohort (median={med_tex:.2f}):",
            f"   High texture (> {med_tex:.2f}): {c_high}/{n_high} = {p_h_hat:.4f} (95% Wilson CI [{ci_h[0]:.4f}, {ci_h[1]:.4f}])",
            f"   Low texture (<= {med_tex:.2f}): {c_low}/{n_low} = {p_l_hat:.4f} (95% Wilson CI [{ci_l[0]:.4f}, {ci_l[1]:.4f}])",
            f"   Two-proportion Z-test: z = {z_p2:.4f}, p = {p_p2:.4e}, Diff = {p_h_hat - p_l_hat:.4f} -> {decision_str(float(p_p2))}",
        ]
    )
    rows.append(
        {
            "category": "Dataset: UCI Breast Cancer",
            "test_name": "Two-proportion Z-test: Malignancy (High vs Low Texture)",
            "statistic_name": "Z",
            "statistic": round(float(z_p2), 4),
            "df": "Inf",
            "p_value": float(p_p2),
            "ci_95": f"Diff={p_h_hat - p_l_hat:.3f}",
            "effect_size": round(p_h_hat - p_l_hat, 4),
            "decision": decision_str(float(p_p2)),
        }
    )

    df_out = pd.DataFrame(rows)
    plot_data = {
        "mal_rad": mal_rad,
        "ben_rad": ben_rad,
        "rad_stats": {"t": float(t_welch), "p": float(p_welch), "d": float(d_rad)},
        "male_y": male_y,
        "fem_y": fem_y,
        "diab_stats": {"t": float(t_diab), "p": float(p_diab), "d": float(d_diab)},
        "pre": pre,
        "post": post,
        "diff": diff,
        "prop_stats": {
            "labels": [f"Low Texture\n(n={n_low})", f"High Texture\n(n={n_high})"],
            "props": [p_l_hat, p_h_hat],
            "cis": [ci_l, ci_h],
            "p_val": float(p_p2),
        },
        "summary_df": df_out,
    }
    return lines, df_out, plot_data


def plot_rejection_regions(out_path: Path) -> None:
    """Visualize rejection regions and test statistics for Worked Examples 1 & 2."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel 1: Two-sided Z-test
    z_obs = (31.8 - 30.0) / (4.5 / np.sqrt(36))
    pz_obs = float(2.0 * stats.norm.sf(abs(z_obs)))
    z_crit = float(stats.norm.ppf(1 - ALPHA / 2))
    z_grid = np.linspace(-4, 4, 600)
    z_pdf = stats.norm.pdf(z_grid)
    axes[0].plot(z_grid, z_pdf, color="#1a365d", linewidth=2.0)
    axes[0].fill_between(z_grid[z_grid <= -z_crit], z_pdf[z_grid <= -z_crit], color="#e53e3e", alpha=0.45, label="Rejection region (alpha/2=0.025)")
    axes[0].fill_between(z_grid[z_grid >= z_crit], z_pdf[z_grid >= z_crit], color="#e53e3e", alpha=0.45)
    axes[0].axvline(z_obs, color="#dd6b20", linestyle="--", linewidth=2.2, label=f"Observed Z = {z_obs:.2f} (p = {pz_obs:.4f})")
    axes[0].axvline(-z_crit, color="#9b2c2c", linestyle=":", linewidth=1.3)
    axes[0].axvline(z_crit, color="#9b2c2c", linestyle=":", linewidth=1.3, label=f"Critical +/-{z_crit:.2f}")
    axes[0].set_ylim(0, 0.47)
    axes[0].set_title("Worked Ex. 1: Two-Sided One-Sample Z-test\n(Delivery Time: Reject H0)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Z Statistic")
    axes[0].set_ylabel("Standard Normal Density")
    axes[0].legend(fontsize=8.3, loc="upper left")
    axes[0].grid(alpha=0.3)

    # Panel 2: Right-tailed t-test (df=11)
    t_grid = np.linspace(-4.2, 4.2, 600)
    df_t = 11
    t_pdf = stats.t.pdf(t_grid, df=df_t)
    t_crit = float(stats.t.ppf(0.95, df=df_t))
    latencies = np.array([18.4, 21.2, 19.8, 22.5, 20.1, 23.0, 19.5, 21.8, 20.7, 22.1, 19.9, 21.4])
    t_obs, p_obs = stats.ttest_1samp(latencies, 20.0, alternative="greater")
    axes[1].plot(t_grid, t_pdf, color="#1a365d", linewidth=2.0)
    axes[1].fill_between(t_grid[t_grid >= t_crit], t_pdf[t_grid >= t_crit], color="#e53e3e", alpha=0.45, label=f"Rejection region (alpha=0.05, t>={t_crit:.2f})")
    axes[1].axvline(t_obs, color="#dd6b20", linestyle="--", linewidth=2.2, label=f"Observed t = {t_obs:.3f} (p = {p_obs:.4f})")
    axes[1].set_ylim(0, 0.47)
    axes[1].set_title("Worked Ex. 2: Right-Tailed One-Sample t-test (df=11)\n(Network Latency: Reject H0)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("t Statistic (df=11)")
    axes[1].set_ylabel("Student-t Density")
    axes[1].legend(fontsize=8.3, loc="upper left")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Hypothesis Testing: Critical Regions and Observed Test Statistics", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_group_comparisons(plot_data: dict, out_path: Path) -> None:
    """Plot group comparison boxplots with jitter and means for Breast Cancer & Diabetes."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)
    rng = np.random.default_rng(4131)

    # Panel 1: Breast Cancer mean_radius
    ben, mal = plot_data["ben_rad"], plot_data["mal_rad"]
    rs = plot_data["rad_stats"]
    bp1 = axes[0].boxplot([ben, mal], tick_labels=[f"Benign\n(n={len(ben)})", f"Malignant\n(n={len(mal)})"], patch_artist=True, widths=0.45)
    for patch, col in zip(bp1["boxes"], ["#90cdf4", "#feb2b2"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for idx, (arr, col) in enumerate([(ben, "#2b6cb0"), (mal, "#c53030")], start=1):
        jitter = rng.normal(idx, 0.05, size=len(arr))
        axes[0].scatter(jitter, arr, color=col, alpha=0.35, s=12)
        axes[0].plot(idx, np.mean(arr), marker="D", color="black", markersize=6)
    axes[0].set_title(
        f"UCI Breast Cancer: mean_radius\nWelch t = {rs['t']:.2f}, p = {rs['p']:.2e}, d = {rs['d']:.2f} (Reject H0)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_ylabel("Mean Tumor Radius")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Diabetes progression by sex
    fem, male = plot_data["fem_y"], plot_data["male_y"]
    ds = plot_data["diab_stats"]
    bp2 = axes[1].boxplot([fem, male], tick_labels=[f"Female\n(n={len(fem)})", f"Male\n(n={len(male)})"], patch_artist=True, widths=0.45)
    for patch, col in zip(bp2["boxes"], ["#c6f6d5", "#bee3f8"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for idx, (arr, col) in enumerate([(fem, "#2f855a"), (male, "#2b6cb0")], start=1):
        jitter = rng.normal(idx, 0.05, size=len(arr))
        axes[1].scatter(jitter, arr, color=col, alpha=0.35, s=12)
        axes[1].plot(idx, np.mean(arr), marker="D", color="black", markersize=6)
    axes[1].set_title(
        f"UCI Diabetes: Disease Progression by Sex\nWelch t = {ds['t']:.2f}, p = {ds['p']:.3f}, d = {ds['d']:.2f} (Fail to reject H0)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1].set_ylabel("1-Year Disease Progression Score")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Two-Sample Independent Hypothesis Tests: Significant vs Non-Significant Contrast", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_and_proportions(plot_data: dict, out_path: Path) -> None:
    """Plot paired before/after lines and two-sample proportion comparison with Wilson CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)

    # Panel 1: Paired before/after slope plot
    pre, post = plot_data["pre"], plot_data["post"]
    for p0, p1 in zip(pre, post):
        col = "#2f855a" if p1 >= p0 else "#c53030"
        axes[0].plot([0, 1], [p0, p1], color=col, alpha=0.45, linewidth=1.1)
    axes[0].plot([0, 1], [pre.mean(), post.mean()], "o-", color="#1a365d", linewidth=3.0, markersize=8, label=f"Mean: {pre.mean():.1f} -> {post.mean():.1f}")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Pre-Workshop", "Post-Workshop"])
    axes[0].set_xlim(-0.25, 1.25)
    axes[0].set_ylabel("Assessment Score")
    axes[0].set_title(f"Paired t-test (n=36): Mean Gain = +{(post - pre).mean():.2f}\nt = {stats.ttest_rel(post, pre).statistic:.2f}, p < 1e-10 (Reject H0)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Two-sample proportion Z-test with 95% Wilson CI
    ps = plot_data["prop_stats"]
    props = np.array(ps["props"]) * 100.0
    lows = [props[i] - ps["cis"][i][0] * 100.0 for i in range(2)]
    highs = [ps["cis"][i][1] * 100.0 - props[i] for i in range(2)]
    bars = axes[1].bar(ps["labels"], props, yerr=[lows, highs], capsize=7, color=["#63b3ed", "#fc8181"], edgecolor="black", alpha=0.85, width=0.5)
    for bar, val, hi in zip(bars, props, highs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + hi + 2.0, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].set_ylim(0, 76)
    axes[1].set_ylabel("Malignancy Prevalence (%) with 95% Wilson CI")
    axes[1].set_title(f"Two-Proportion Z-test (UCI Breast Cancer)\np = {ps['p_val']:.2e} (Reject H0)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Paired-Sample t-test & Two-Proportion Z-test Results", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_summary_dashboard(df_all: pd.DataFrame, out_path: Path) -> None:
    """Plot -log10(p) significance and standardized effect size summary across tests."""
    df_plot = df_all[df_all["effect_size"].notna()].copy()
    df_plot["neg_log10_p"] = -np.log10(np.clip(df_plot["p_value"], 1e-50, 1.0))
    df_plot["abs_effect"] = df_plot["effect_size"].abs()
    df_plot = df_plot.iloc[::-1].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    y_pos = np.arange(len(df_plot))
    colors = ["#2f855a" if p < ALPHA else "#a0aec0" for p in df_plot["p_value"]]

    axes[0].barh(y_pos, df_plot["neg_log10_p"], color=colors, edgecolor="black", alpha=0.85)
    axes[0].axvline(-np.log10(ALPHA), color="#e53e3e", linestyle="--", linewidth=1.6, label="alpha = 0.05 threshold (-log10 = 1.30)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["test_name"], fontsize=8.8)
    axes[0].set_xlabel("-log10(p-value) [capped at 50]")
    axes[0].set_title("Statistical Significance Across Hypothesis Tests", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.3, loc="upper right")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(y_pos, df_plot["abs_effect"], color="#3182ce", edgecolor="black", alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(df_plot))
    axes[1].set_xlabel("|Effect Size| (Cohen's d / d_z or Proportion Diff)")
    axes[1].set_title("Magnitude of Observed Effect Size", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("Topic 6 Summary: Statistical Significance vs Practical Effect Size", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    worked_lines, worked_rows = run_worked_examples()
    ds_lines, ds_df, plot_data = run_dataset_analyses()

    all_df = pd.concat([pd.DataFrame(worked_rows), ds_df], ignore_index=True)
    all_df.to_csv(OUTPUT_DIR / "hypothesis_test_results.csv", index=False)

    full_text = "\n".join(worked_lines + ds_lines + ["\n" + "=" * 78, "CONSOLIDATED RESULTS TABLE", "=" * 78, all_df.to_string(index=False)])
    (OUTPUT_DIR / "topic6_summary.txt").write_text(full_text, encoding="utf-8")
    print(full_text)

    plot_rejection_regions(OUTPUT_DIR / "fig1_ttest_rejection_region.png")
    plot_group_comparisons(plot_data, OUTPUT_DIR / "fig2_group_comparison_diagnostics.png")
    plot_paired_and_proportions(plot_data, OUTPUT_DIR / "fig3_paired_and_proportion_tests.png")
    plot_summary_dashboard(all_df, OUTPUT_DIR / "fig4_pvalue_effect_size_summary.png")
    print(f"\nSaved plots and tables to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
