# ============================================================
#  generate_plots.R
#  Run this script to produce the 3 PNG files needed by the
#  LaTeX report.  Place this file in the SAME folder as your
#  .tex file, then run:
#
#    Rscript generate_plots.R          (terminal)
#
#  Output files created in the working directory:
#    residuals_plot.png
#    poly_fit_plot.png
#    poisson_diagnostics.png
# ============================================================

# ---- Question 1 data ----------------------------------------
x <- c(0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220)
y <- c(2.091, 2.536, 3.649, 4.058, 3.367, 3.609,
       4.006, 3.809, 3.851, 3.616, 4.264, 4.521)

model3    <- lm(y ~ poly(x, 3, raw = TRUE))
model_poly <- lm(y ~ poly(x, 3))

# ---- Question 2 data ----------------------------------------
age     <- c(25, 32, 40, 28, 51, 47, 30, 35, 62, 55, 45, 38, 29, 60, 50)
income  <- c(35, 42, 28, 50, 60, 55, 25, 45, 48, 40, 30, 33, 36, 52, 58)
chronic <- c(0,  1,  0,  0,  1,  1,  0,  0,  1,  1,  0,  0,  0,  1,  1)
visits  <- c(2,  6,  1,  3,  8,  7,  1,  2, 10,  9,  2,  3,  2, 11,  8)
df2 <- data.frame(age, income, chronic, visits)

poisson_model <- glm(visits ~ age + income + chronic,
                     data = df2, family = poisson(link = "log"))
ols_model     <- lm(visits ~ age + income + chronic, data = df2)

# ==============================================================
# FILE 1 — residuals_plot.png
#   Residuals vs Fitted  +  Normal Q-Q Plot
# ==============================================================
png("residuals_plot.png", width = 1000, height = 500, res = 120)

par(mfrow = c(1, 2), mar = c(4, 4, 3, 2), bg = "white")

# Residuals vs Fitted
plot(fitted(model_poly), residuals(model_poly),
     xlab = "Fitted Values",
     ylab = "Residuals",
     main = "Residuals vs Fitted",
     pch  = 16, col = "#2E75B6", cex = 1.2)
abline(h = 0, col = "red", lty = 2, lwd = 2)
grid()

# Normal Q-Q Plot
qqnorm(residuals(model_poly),
       main = "Normal Q-Q Plot",
       pch  = 16, col = "#2E75B6", cex = 1.2)
qqline(residuals(model_poly), col = "red", lwd = 2)
grid()

dev.off()
cat("Saved: residuals_plot.png\n")

# ==============================================================
# FILE 2 — poly_fit_plot.png
#   Scatter plot with 3rd degree polynomial curve
# ==============================================================
png("poly_fit_plot.png", width = 800, height = 500, res = 120)

par(mar = c(4, 4, 3, 2), bg = "white")

x_seq  <- seq(0, 220, by = 1)
y_pred <- predict(model3, newdata = data.frame(x = x_seq))

plot(x, y,
     pch  = 16, col = "#2E75B6", cex = 1.3,
     xlab = "Fertilizer Applied (kg/ha)",
     ylab = "Crop Yield (ton/ha)",
     main = "3rd Degree Polynomial Regression Fit")
lines(x_seq, y_pred, col = "#C00000", lwd = 2.5)
legend("bottomright",
       legend = c("Observed", "Fitted Curve"),
       col    = c("#2E75B6", "#C00000"),
       pch    = c(16, NA),
       lty    = c(NA, 1),
       lwd    = c(NA, 2.5),
       cex    = 0.9)
grid()

dev.off()
cat("Saved: poly_fit_plot.png\n")

# ==============================================================
# FILE 3 — poisson_diagnostics.png
#   Poisson residuals vs fitted  +  Actual vs Predicted
# ==============================================================
png("poisson_diagnostics.png", width = 1000, height = 500, res = 120)

par(mfrow = c(1, 2), mar = c(4, 4, 3, 2), bg = "white")

# Pearson residuals vs fitted (Poisson)
plot(fitted(poisson_model),
     residuals(poisson_model, type = "pearson"),
     xlab = "Fitted Values",
     ylab = "Pearson Residuals",
     main = "Poisson: Residuals vs Fitted",
     pch  = 16, col = "#2E75B6", cex = 1.2)
abline(h = 0, col = "red", lty = 2, lwd = 2)
grid()

# Actual vs Predicted — Poisson vs OLS overlay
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
       pch    = c(16, 17),
       cex    = 0.9)
grid()

dev.off()
cat("Saved: poisson_diagnostics.png\n")

cat("\nAll 3 PNG files have been saved to:", getwd(), "\n")
