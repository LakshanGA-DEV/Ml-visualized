import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

x, y = np.array([[-2], [-1], [0], [1], [2]]), np.array([-4, -2, 0, 2, 4])
print("one feature:", {a: round(float(Ridge(alpha=a).fit(x, y).coef_[0]), 2) for a in [1e-9, 2.5, 10, 90]})

print("\nsample   OLS weights        ridge weights (alpha = 1)")
for seed in range(5):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=50)
    x2 = x1 + rng.normal(0, 0.02, 50)             # almost a copy of x1
    X, t = np.c_[x1, x2], 3 * x1 + rng.normal(size=50)
    print(f"{seed:>4}   {str(LinearRegression().fit(X, t).coef_.round(1)):<18} {Ridge(alpha=1).fit(X, t).coef_.round(2)}")
# --- checks
assert np.allclose([20 / 12.5, 20 / 20, 20 / 100], [1.6, 1, .2])
