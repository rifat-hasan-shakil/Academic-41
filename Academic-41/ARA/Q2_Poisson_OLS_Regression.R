# ============================================================
# B.STAT-4101: Advanced Regression Analysis
# QUESTION 2: Poisson Regression & OLS — Doctor Visits
# Pabna University of Science and Technology
# ============================================================

# ---------- Data ----------
age     <- c(25, 32, 40, 28, 51, 47, 30, 35, 62, 55, 45, 38, 29, 60, 50)
income  <- c(35, 42, 28, 50, 60, 55, 25, 45, 48, 40, 30, 33, 36, 52, 58)
chronic <- c( 0,  1,  0,  0,  1,  1,  0,  0,  1,  1,  0,  0,  0,  1,  1)
visits  <- c( 2,  6,  1,  3,  8,  7,  1,  2, 10,  9,  2,  3,  2, 11,  8)

df2 <- data.frame(age, income, chronic, visits)

# --------------------------------------------------------
# (i) Fit Poisson Regression Model
# --------------------------------------------------------
# Model: log(mu) = beta0 + beta1*age + beta2*income + beta3*chronic
poisson_model <- glm(visits ~ age + income + chronic,
                     data   = df2,
                     family = poisson(link = "log"))
summary(poisson_model)

# --------------------------------------------------------
# (ii) Incidence Rate Ratios (IRR)
# --------------------------------------------------------
# IRR = exp(beta_hat)
irr    <- exp(coef(poisson_model))
irr_ci <- exp(confint(poisson_model))   # 95% CI on IRR scale

irr_table <- data.frame(
  Estimate    = round(coef(poisson_model), 5),
  IRR         = round(irr, 5),
  CI_Lower_95 = round(irr_ci[, 1], 5),
  CI_Upper_95 = round(irr_ci[, 2], 5)
)
print(irr_table)

# Interpretation:
# Chronic (IRR = 2.767, p = 0.029*): patients with chronic illness
#   visit the doctor ~2.77x more frequently than those without.
# Age (IRR = 1.017): ~1.7% increase per year — not significant.
# Income (IRR = 1.007): ~0.7% increase per $1000 — not significant.

# --------------------------------------------------------
# (iii) OLS Regression & Comparison with Poisson
# --------------------------------------------------------
ols_model <- lm(visits ~ age + income + chronic, data = df2)
summary(ols_model)

cat("\n--- Model Comparison ---\n")
cat("Poisson AIC          :", AIC(poisson_model), "\n")
cat("OLS AIC              :", AIC(ols_model), "\n")
cat("Poisson Res. Deviance:", poisson_model$deviance,
    "on", poisson_model$df.residual, "df\n")
cat("OLS Residual Std Err :", summary(ols_model)$sigma, "\n")

# --------------------------------------------------------
# (iv) Adjusted R-squared and ANOVA for OLS
# --------------------------------------------------------
cat("\nMultiple R-squared :", round(summary(ols_model)$r.squared, 5), "\n")
cat("Adjusted R-squared :", round(summary(ols_model)$adj.r.squared, 5), "\n")

cat("\nANOVA Table for OLS:\n")
print(anova(ols_model))

# --------------------------------------------------------
# Diagnostic Plots
# --------------------------------------------------------
par(mfrow = c(1, 2), mar = c(4, 4, 3, 2))

# Poisson: Pearson residuals vs fitted
plot(fitted(poisson_model),
     residuals(poisson_model, type = "pearson"),
     xlab = "Fitted Values",
     ylab = "Pearson Residuals",
     main = "Poisson: Residuals vs Fitted",
     pch  = 16, col = "#2E75B6", cex = 1.2)
abline(h = 0, col = "red", lty = 2, lwd = 2)
grid()

# Actual vs Predicted: Poisson vs OLS
plot(df2$visits, fitted(poisson_model),
     pch  = 16, col = "#2E75B6", cex = 1.2,
     xlab = "Actual Visits",
     ylab = "Predicted Visits",
     main = "Actual vs Predicted",
     xlim = c(0, 12), ylim = c(0, 12))
points(df2$visits, fitted(ols_model),
       pch = 17, col = "#C00000", cex = 1.2)
abline(0, 1, lty = 2, lwd = 1.5)
legend("topleft",
       legend = c("Poisson", "OLS"),
       col    = c("#2E75B6", "#C00000"),
       pch    = c(16, 17))
grid()
