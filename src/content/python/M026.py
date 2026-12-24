import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

rng = np.random.default_rng(3)
x = np.linspace(0, 10, 200)
data = {"healthy": 2 * x + 1 + rng.normal(0, 1.5, 200),
        "funnel":  2 * x + 1 + rng.normal(0, 1, 200) * 0.4 * x,       # spread grows with x
        "runs":    2 * x + 1 + np.convolve(rng.normal(0, 1, 209), np.ones(10) / 3, "valid")}   # errors linked in time
A = sm.add_constant(x)
for name, y in data.items():
    fit = sm.OLS(y, A).fit()
    p = het_breuschpagan(fit.resid, A)[1]
    print(f"{name:<8} R2 {fit.rsquared:.2f}   Breusch-Pagan p {p:.4f}   Durbin-Watson {durbin_watson(fit.resid):.2f}")

print("example from the text:", round(durbin_watson(np.array([1, 1, 1, -1, -1, -1])), 2),
      "and", round(durbin_watson(np.array([1, -1, 1, -1, 1, -1])), 2))
