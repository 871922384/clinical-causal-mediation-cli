#!/usr/bin/env Rscript

# Independent base-R cross-verification for clinical-causal-mediation-cli.
#
# Usage:
#   Rscript tests/r_verify.R INPUT.csv OUTPUT.csv
#
# INPUT.csv must contain columns X, M, Y and zero or more numeric covariates.
# The script fits both OLS models with lm(), derives ACME/ADE/total/proportion,
# Sobel and delta-method inference, and the Imai sensitivity quantities using
# only base R.  Results are written as a two-column key,value CSV at full
# double precision.  No third-party R package is required.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("usage: Rscript tests/r_verify.R INPUT.csv OUTPUT.csv", call. = FALSE)
}
input_path <- args[[1]]
output_path <- args[[2]]

data <- read.csv(input_path, check.names = FALSE)
required <- c("X", "M", "Y")
missing <- setdiff(required, names(data))
if (length(missing) > 0L) {
  stop(paste("missing columns:", paste(missing, collapse = ", ")), call. = FALSE)
}
covariates <- setdiff(names(data), required)
if (!all(vapply(data[c(required, covariates)], is.numeric, logical(1)))) {
  stop("all columns must be numeric", call. = FALSE)
}

rhs_mediator <- paste(c("X", covariates), collapse = " + ")
rhs_outcome <- paste(c("X", "M", covariates), collapse = " + ")
fit_m <- lm(as.formula(paste("M ~", rhs_mediator)), data = data)
fit_y <- lm(as.formula(paste("Y ~", rhs_outcome)), data = data)

coef_m <- summary(fit_m)$coefficients
coef_y <- summary(fit_y)$coefficients

a <- unname(coef(fit_m)[["X"]])
se_a <- unname(coef_m["X", "Std. Error"])
b <- unname(coef(fit_y)[["M"]])
se_b <- unname(coef_y["M", "Std. Error"])
c_prime <- unname(coef(fit_y)[["X"]])
se_c_prime <- unname(coef_y["X", "Std. Error"])
cov_bc <- unname(vcov(fit_y)["X", "M"])

sd_m <- summary(fit_m)$sigma
sd_y <- summary(fit_y)$sigma
var_m <- var(data$M)
var_y <- var(data$Y)

acme <- a * b
ade <- c_prime
total <- c_prime + a * b
prop <- acme / total

se_acme <- sqrt(b^2 * se_a^2 + a^2 * se_b^2)
se_ade <- se_c_prime
se_total <- sqrt(se_c_prime^2 + b^2 * se_a^2 + a^2 * se_b^2 + 2 * a * cov_bc)

ga <- b * c_prime / total^2
gb <- a * c_prime / total^2
gc <- -acme / total^2
se_prop <- sqrt(
  ga^2 * se_a^2 + gb^2 * se_b^2 + gc^2 * se_c_prime^2 +
    2 * gb * gc * cov_bc
)

sobel_z <- acme / se_acme
sobel_p <- 2 * pnorm(-abs(sobel_z))
zcrit <- qnorm(0.975)

acme_at <- function(rho) a * (b - rho * sd_y / sd_m)
ade_at <- function(rho) c_prime + rho * a * sd_y / sd_m
r2m_at <- function(rho) rho^2 * sd_m^2 / var_m
r2y_at <- function(rho) rho^2 * sd_y^2 / var_y

rho_star <- b * sd_m / sd_y
rho_probe <- 0.3

values <- c(
  a = a,
  b = b,
  c_prime = c_prime,
  se_a = se_a,
  se_b = se_b,
  se_c_prime = se_c_prime,
  cov_bc = cov_bc,
  sd_m = sd_m,
  sd_y = sd_y,
  var_m = var_m,
  var_y = var_y,
  acme = acme,
  ade = ade,
  total = total,
  proportion_mediated = prop,
  se_acme = se_acme,
  se_ade = se_ade,
  se_total = se_total,
  se_proportion_mediated = se_prop,
  sobel_z = sobel_z,
  sobel_p = sobel_p,
  delta_acme_lo = acme - zcrit * se_acme,
  delta_acme_hi = acme + zcrit * se_acme,
  delta_ade_lo = ade - zcrit * se_ade,
  delta_ade_hi = ade + zcrit * se_ade,
  delta_total_lo = total - zcrit * se_total,
  delta_total_hi = total + zcrit * se_total,
  delta_proportion_lo = prop - zcrit * se_prop,
  delta_proportion_hi = prop + zcrit * se_prop,
  rho_star = rho_star,
  acme_at_0_3 = acme_at(rho_probe),
  ade_at_0_3 = ade_at(rho_probe),
  acme_at_minus_0_3 = acme_at(-rho_probe),
  r2_m_at_0_3 = r2m_at(rho_probe),
  r2_y_at_0_3 = r2y_at(rho_probe),
  r2_product_at_0_3 = r2m_at(rho_probe) * r2y_at(rho_probe),
  n = nrow(data),
  df_mediator = fit_m$df.residual,
  df_outcome = fit_y$df.residual
)

output <- data.frame(
  key = names(values),
  value = sprintf("%.17g", unname(values)),
  stringsAsFactors = FALSE
)
write.table(
  output,
  file = output_path,
  sep = ",",
  row.names = FALSE,
  col.names = TRUE,
  quote = FALSE
)
