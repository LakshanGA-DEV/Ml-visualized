import numpy as np
from sklearn.linear_model import Ridge

X = np.array([[-2], [-1], [0], [1], [2]])
y = np.array([-4, -2, 0, 2, 4])               # exactly y = 2x

for alpha in [0.0001, 10, 90]:                # hyperparameter: you choose it
    model = Ridge(alpha=alpha).fit(X, y)
    print(f"alpha = {alpha:<7} -> learned slope {model.coef_[0]:.3f}")   # parameter

print("settings you can choose:", list(Ridge().get_params())[:4], "...")
# --- checks
assert abs(Ridge(alpha=10).fit(X, y).coef_[0] - 1) < 1e-9 and abs(20 / (10 + 30) - .5) < 1e-9
