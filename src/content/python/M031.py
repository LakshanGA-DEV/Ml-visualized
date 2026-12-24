import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import HuberRegressor, LinearRegression, RANSACRegressor, TheilSenRegressor

def huber(r, d=2):
    return 0.5 * r**2 if abs(r) <= d else d * (abs(r) - d / 2)
print("Huber loss for 1, 2, 4, 10:", [huber(r) for r in (1, 2, 4, 10)])

rng = np.random.default_rng(5)
x = np.sort(rng.uniform(0, 8, 40))
y = 1.2 * x + 1 + rng.normal(0, 0.6, 40)
y[[3, 8, 14, 20]] += 15                          # four wrong measurements
X = x.reshape(-1, 1)

print("\ntrue line:   slope 1.20  intercept 1.00")
for name, m in {"OLS": LinearRegression(), "Huber": HuberRegressor(), "Theil-Sen": TheilSenRegressor(random_state=0)}.items():
    m.fit(X, y)
    print(f"{name:<12} slope {m.coef_[0]:.2f}  intercept {m.intercept_:.2f}")
r = RANSACRegressor(random_state=0).fit(X, y)
print(f"RANSAC       slope {r.estimator_.coef_[0]:.2f}  intercept {r.estimator_.intercept_:.2f}   ignored {np.sum(~r.inlier_mask_)} points")
b, w = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT(1.35)).fit().params
print(f"RLM (Huber)  slope {w:.2f}  intercept {b:.2f}")
# --- checks
assert [huber(r) for r in (1, 2, 4, 10)] == [.5, 2, 6, 18]
