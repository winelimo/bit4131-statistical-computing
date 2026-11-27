# BIT 4131 - Topic 6: Hypothesis Testing (R Implementation)
# Libraries from assignment specification: stats, car, rstatix (plus ggplot2)

suppressPackageStartupMessages({
  library(stats)
  library(car)
  library(rstatix)
})

get_repo_root <- function() {
  if (file.exists("data/breast_cancer_diagnostic.csv")) return(normalizePath("."))
  if (file.exists("../../data/breast_cancer_diagnostic.csv")) return(normalizePath("../.."))
  stop("Run this script from the repository root or topic_06_hypothesis_testing/r/")
}

repo_root <- get_repo_root()
data_dir <- file.path(repo_root, "data")
out_dir <- file.path(repo_root, "topic_06_hypothesis_testing", "r", "outputs")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
alpha <- 0.05

decide <- function(p_val, a = alpha) {
  if (p_val < a) sprintf("Reject H0 (p < %.2f)", a) else sprintf("Fail to reject H0 (p >= %.2f)", a)
}

cat("============================================================================\n")
cat("PART 1: WORKED EXAMPLES (HYPOTHESIS TESTING IN R)\n")
cat("============================================================================\n")

# 1. One-sample Z-test (Delivery Time)
mu0 <- 30.0; sigma <- 4.5; n <- 36; xbar <- 31.8
z_stat <- (xbar - mu0) / (sigma / sqrt(n))
p_z <- 2 * pnorm(abs(z_stat), lower.tail = FALSE)
cat(sprintf("\n1. One-Sample Z-test: Z = %.4f, p = %.6f -> %s\n", z_stat, p_z, decide(p_z)))

# 2. One-sample t-test (Right-tailed Network Latency)
latencies <- c(18.4, 21.2, 19.8, 22.5, 20.1, 23.0, 19.5, 21.8, 20.7, 22.1, 19.9, 21.4)
res_t1 <- t.test(latencies, mu = 20.0, alternative = "greater")
print(res_t1)

# 3. One-sample Proportion Z-test (score test without Yates continuity correction)
res_p1 <- prop.test(x = 38, n = 250, p = 0.10, alternative = "greater", correct = FALSE)
print(res_p1)

cat("\n============================================================================\n")
cat("PART 2: DATASET HYPOTHESIS TESTING ANALYSES\n")
cat("============================================================================\n")

bc_df <- read.csv(file.path(data_dir, "breast_cancer_diagnostic.csv"))
diab_df <- read.csv(file.path(data_dir, "diabetes_clinical.csv"))
paired_df <- read.csv(file.path(data_dir, "paired_workshop_scores.csv"))

bc_df$diagnosis <- factor(bc_df$diagnosis, levels = c("malignant", "benign"))
diab_df$sex_label <- factor(diab_df$sex_label)

# A. One-sample t-test: UCI Diabetes BMI vs 25.0 kg/m^2
cat("\nA. UCI Diabetes BMI vs 25.0 kg/m^2:\n")
print(t.test(diab_df$bmi, mu = 25.0))

# B. UCI Breast Cancer mean_radius (Malignant vs Benign)
cat("\nB. UCI Breast Cancer mean_radius (Malignant vs Benign):\n")
cat("Shapiro-Wilk by diagnosis:\n")
print(by(bc_df$mean_radius, bc_df$diagnosis, shapiro.test))

cat("Levene's Test for Homogeneity of Variance (car::leveneTest):\n")
print(car::leveneTest(mean_radius ~ diagnosis, data = bc_df))

cat("Welch Two-Sample t-test (stats::t.test):\n")
print(t.test(mean_radius ~ diagnosis, data = bc_df, var.equal = FALSE))

cat("rstatix t_test and Cohen's d:\n")
print(rstatix::t_test(bc_df, mean_radius ~ diagnosis, var.equal = FALSE))
print(rstatix::cohens_d(bc_df, mean_radius ~ diagnosis, var.equal = FALSE))

cat("Mann-Whitney U / Wilcoxon Rank-Sum check:\n")
print(wilcox.test(mean_radius ~ diagnosis, data = bc_df))

# C. UCI Diabetes Disease Progression by Sex
cat("\nC. UCI Diabetes Disease Progression by Sex:\n")
print(car::leveneTest(target ~ sex_label, data = diab_df))
print(t.test(target ~ sex_label, data = diab_df, var.equal = FALSE))
print(rstatix::cohens_d(diab_df, target ~ sex_label, var.equal = FALSE))

# D. Paired-Sample t-test (Workshop Pre vs Post Scores)
cat("\nD. Paired Workshop Assessment Scores (Post vs Pre):\n")
diff_scores <- paired_df$post_test_score - paired_df$pre_test_score
print(shapiro.test(diff_scores))
print(t.test(paired_df$post_test_score, paired_df$pre_test_score, paired = TRUE))

# E. Two-Sample Proportion Z-test (Malignancy Rate: High vs Low Texture)
cat("\nE. Two-Sample Proportion Z-test (Malignancy Rate by Texture Cohort):\n")
med_tex <- median(bc_df$mean_texture)
bc_df$texture_group <- ifelse(bc_df$mean_texture > med_tex, "High", "Low")
tab <- table(bc_df$texture_group, bc_df$diagnosis)
print(tab)
print(prop.test(x = tab[, "malignant"], n = rowSums(tab), correct = FALSE))

# Save R diagnostic boxplot
png(file.path(out_dir, "r_group_comparison_boxplot.png"), width = 1000, height = 520, res = 150)
par(mfrow = c(1, 2))
boxplot(mean_radius ~ diagnosis, data = bc_df, col = c("#fc8181", "#90cdf4"),
        main = "UCI Breast Cancer: mean_radius", ylab = "Mean Tumor Radius")
boxplot(target ~ sex_label, data = diab_df, col = c("#9ae6b4", "#90cdf4"),
        main = "UCI Diabetes: Progression by Sex", ylab = "Disease Progression")
dev.off()
cat(sprintf("\nSaved R boxplot to %s\n", out_dir))
