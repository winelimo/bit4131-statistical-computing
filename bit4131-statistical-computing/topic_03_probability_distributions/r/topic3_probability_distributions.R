# BIT 4131 - Topic 3: Probability Distributions (R Implementation)
# Libraries from assignment specification: stats, MASS, fitdistrplus (plus ggplot2)

suppressPackageStartupMessages({
  library(stats)
  library(MASS)
  library(fitdistrplus)
})

# Resolve repository root reliably whether invoked from repo root or script directory
get_repo_root <- function() {
  if (file.exists("data/breast_cancer_diagnostic.csv")) return(normalizePath("."))
  if (file.exists("../../data/breast_cancer_diagnostic.csv")) return(normalizePath("../.."))
  stop("Run this script from the repository root or topic_03_probability_distributions/r/")
}

repo_root <- get_repo_root()
data_dir <- file.path(repo_root, "data")
out_dir <- file.path(repo_root, "topic_03_probability_distributions", "r", "outputs")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cat("============================================================================\n")
cat("PART 1: WORKED EXAMPLES (THEORETICAL DISTRIBUTIONS IN R)\n")
cat("============================================================================\n")

# 1. Binomial(n = 20, p = 0.12)
n_b <- 20; p_b <- 0.12
cat(sprintf("\n1. Binomial(n=%d, p=%.2f):\n", n_b, p_b))
cat(sprintf("   E[X] = %.4f, Var(X) = %.4f, SD = %.4f\n", n_b * p_b, n_b * p_b * (1 - p_b), sqrt(n_b * p_b * (1 - p_b))))
cat(sprintf("   P(X = 3)  = %.6f\n", dbinom(3, size = n_b, prob = p_b)))
cat(sprintf("   P(X <= 2) = %.6f\n", pbinom(2, size = n_b, prob = p_b)))
cat(sprintf("   P(X >= 5) = %.6f\n", 1 - pbinom(4, size = n_b, prob = p_b)))
cat(sprintf("   95th percentile = %d\n", qbinom(0.95, size = n_b, prob = p_b)))

# 2. Poisson(lambda = 4.6)
lam <- 4.6
cat(sprintf("\n2. Poisson(lambda=%.2f):\n", lam))
cat(sprintf("   E[X] = %.4f, Var(X) = %.4f, SD = %.4f\n", lam, lam, sqrt(lam)))
cat(sprintf("   P(X = 5)  = %.6f\n", dpois(5, lambda = lam)))
cat(sprintf("   P(X <= 3) = %.6f\n", ppois(3, lambda = lam)))
cat(sprintf("   P(X > 7)  = %.6f\n", ppois(7, lambda = lam, lower.tail = FALSE)))
cat(sprintf("   90th percentile = %d\n", qpois(0.90, lambda = lam)))

# 3. Normal(mu = 72, sigma = 8.5)
mu_n <- 72.0; sd_n <- 8.5
cat(sprintf("\n3. Normal(mu=%.1f, sigma=%.1f):\n", mu_n, sd_n))
cat(sprintf("   P(X > 85)        = %.6f\n", pnorm(85, mean = mu_n, sd = sd_n, lower.tail = FALSE)))
cat(sprintf("   P(65 <= X <= 80) = %.6f\n", pnorm(80, mu_n, sd_n) - pnorm(65, mu_n, sd_n)))
cat(sprintf("   90th percentile  = %.4f\n", qnorm(0.90, mean = mu_n, sd = sd_n)))

# 4. Exponential(rate = 0.25 per min)
rate_e <- 0.25
cat(sprintf("\n4. Exponential(rate=%.2f):\n", rate_e))
cat(sprintf("   P(T <= 3) = %.6f\n", pexp(3, rate = rate_e)))
cat(sprintf("   P(T > 5)  = %.6f\n", pexp(5, rate = rate_e, lower.tail = FALSE)))
cat(sprintf("   Median    = %.4f min\n", qexp(0.5, rate = rate_e)))

cat("\n============================================================================\n")
cat("PART 2: CONTINUOUS DISTRIBUTION FITTING (MASS & fitdistrplus)\n")
cat("============================================================================\n")

bc_df <- read.csv(file.path(data_dir, "breast_cancer_diagnostic.csv"))
diab_df <- read.csv(file.path(data_dir, "diabetes_clinical.csv"))
cnt_df <- read.csv(file.path(data_dir, "network_monitoring_counts.csv"))

fit_and_compare <- function(x, label) {
  cat(sprintf("\n--- %s (n=%d) ---\n", label, length(x)))
  f_norm  <- fitdist(x, "norm")
  f_lnorm <- fitdist(x, "lnorm")
  f_gamma <- fitdist(x, "gamma")
  f_exp   <- fitdist(x, "exp")

  gof <- gofstat(list(f_norm, f_lnorm, f_gamma, f_exp),
                 fitnames = c("Normal", "Log-Normal", "Gamma", "Exponential"))
  print(gof)
  print(summary(f_lnorm))
  list(norm = f_norm, lnorm = f_lnorm, gamma = f_gamma, exp = f_exp)
}

area_fits <- fit_and_compare(bc_df$mean_area, "UCI Breast Cancer mean_area")
bmi_fits  <- fit_and_compare(diab_df$bmi, "UCI Diabetes bmi")

# MASS::fitdistr cross-check on Log-Normal
mass_lnorm <- MASS::fitdistr(bc_df$mean_area, "lognormal")
cat("\nMASS::fitdistr lognormal estimate for mean_area:\n")
print(mass_lnorm)

# Save base-R diagnostic plots
png(file.path(out_dir, "r_mean_area_fit_diagnostics.png"), width = 1200, height = 550, res = 150)
par(mfrow = c(1, 2))
denscomp(list(area_fits$norm, area_fits$lnorm, area_fits$gamma),
         legendtext = c("Normal", "Log-Normal", "Gamma"),
         main = "UCI Breast Cancer mean_area: Histogram & Fitted PDFs",
         xlab = "mean_area")
qqcomp(list(area_fits$norm, area_fits$lnorm, area_fits$gamma),
       legendtext = c("Normal", "Log-Normal", "Gamma"),
       main = "Q-Q Plot Comparison (mean_area)")
dev.off()

cat("\n============================================================================\n")
cat("PART 3: DISCRETE DISTRIBUTION FITTING (BINOMIAL & POISSON)\n")
cat("============================================================================\n")

# Binomial MLE on dropped_packets (n = 25)
p_hat <- mean(cnt_df$dropped_packets) / 25
cat(sprintf("\nDropped Packets (n=25): MLE p_hat = %.4f\n", p_hat))

# Poisson MLE via fitdistrplus
pois_fit <- fitdist(cnt_df$ticket_arrivals, "pois")
print(summary(pois_fit))
print(gofstat(pois_fit))

cat(sprintf("\nSaved R diagnostic plot to %s\n", out_dir))
