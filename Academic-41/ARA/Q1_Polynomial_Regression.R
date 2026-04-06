# ============================================================
# B.STAT-4101: Advanced Regression Analysis
# QUESTION 1: Third Degree Polynomial Regression
# Pabna University of Science and Technology
# ============================================================

# ---------- Data ----------
x <- c(0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220)  # Fertilizer (kg/ha)
y <- c(2.091, 2.536, 3.649, 4.058, 3.367, 3.609,
       4.006, 3.809, 3.851, 3.616, 4.264, 4.521)               # Crop yield (ton/ha)

# --------------------------------------------------------
# (a) Fit a third degree polynomial model
# --------------------------------------------------------
model3 <- lm(y ~ poly(x, 3, raw = TRUE))
summary(model3)

# Fitted equation:
# y_hat = 2.034 + 0.04820*x - 0.0004149*x^2 + 0.000001128*x^3

# --------------------------------------------------------
# (b) Test for significance of regression
# --------------------------------------------------------
# H0: beta1 = beta2 = beta3 = 0
# H1: at least one beta_i != 0
anova(model3)

# F = 16.984, p-value = 0.000788 --> Reject H0
# The regression model is highly significant

# --------------------------------------------------------
# (c) Test H0: beta2 = 0 (quadratic term)
# --------------------------------------------------------
# From summary: t = -3.576, p = 0.00723 --> Reject H0
# The quadratic term is significant and CANNOT be deleted

# Partial F-test: compare full model vs model without quadratic
model_no_quad <- lm(y ~ poly(x, 1, raw = TRUE) + I(x^3))
anova(model_no_quad, model3)

# --------------------------------------------------------
# (d) Predicted (fitted) values of Y
# --------------------------------------------------------
fitted_vals <- fitted(model3)
result <- data.frame(
  SL          = 1:12,
  x           = x,
  y_actual    = y,
  y_predicted = round(fitted_vals, 4),
  residual    = round(y - fitted_vals, 4)
)
print(result)

# --------------------------------------------------------
# (e) Fit with poly(x, 3) and check residual plots
# --------------------------------------------------------
model_poly <- lm(y ~ poly(x, 3))   # orthogonal polynomials
summary(model_poly)

par(mfrow = c(1, 2), mar = c(4, 4, 3, 2))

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

# Scatter plot with polynomial curve
par(mfrow = c(1, 1))
x_seq   <- seq(0, 220, by = 1)
y_pred  <- predict(model3, newdata = data.frame(x = x_seq))

plot(x, y,
     pch  = 16, col = "#2E75B6", cex = 1.3,
     xlab = "Fertilizer Applied (kg/ha)",
     ylab = "Crop Yield (ton/ha)",
     main = "3rd Degree Polynomial Regression Fit")
lines(x_seq, y_pred, col = "#C00000", lwd = 2.5)
legend("bottomright",
       legend = c("Observed", "Fitted Curve"),
       col    = c("#2E75B6", "#C00000"),
       pch    = c(16, NA), lty = c(NA, 1), lwd = c(NA, 2.5))
grid()
