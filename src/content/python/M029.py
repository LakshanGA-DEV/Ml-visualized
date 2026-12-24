import numpy as np
from sklearn.linear_model import Lasso, LassoCV, LinearRegression

def soft(w, alpha):
    return np.sign(w) * np.maximum(np.abs(w) - alpha, 0)
print("soft threshold at 1:", soft(np.array([3.0, -1.5, 0.6, -0.2]), 1) + 0)

rng = np.random.default_rng(0)
true = np.zeros(20)
true[[2, 7, 11]] = [3, -2, 1.5]                        # only three features matter
X, X_new = rng.normal(size=(60, 20)), rng.normal(size=(1000, 20))
y = X @ true + rng.normal(0, 1.5, 60)

model = LassoCV(cv=5, random_state=0).fit(X, y)
print("alpha chosen by cross-validation:", round(model.alpha_, 3))
kept = np.flatnonzero(model.coef_)
print("features kept:", kept.tolist(), " (true ones: 2, 7, 11)")
strong = Lasso(alpha=0.5).fit(X, y)
print("with alpha 0.5:", np.flatnonzero(strong.coef_).tolist(), strong.coef_[[2, 7, 11]].round(2))

error = lambda m: np.mean((m.predict(X_new) - X_new @ true) ** 2).round(3)
print("error on new data:  OLS", error(LinearRegression().fit(X, y)), "  lasso", error(model))
# --- checks
assert np.allclose(soft(np.array([3, -1.5, .6, -.2]), 1), [2, -.5, 0, 0])
