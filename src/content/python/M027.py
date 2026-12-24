import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

x, y = np.array([[0], [1], [2], [3]]), np.array([1, 2, 5, 10])
P = PolynomialFeatures(2, include_bias=False)
m = LinearRegression().fit(P.fit_transform(x), y)
print("small example: 1, x, x^2 weights =", np.r_[m.intercept_, m.coef_].round(6) + 0)

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 6, 40)).reshape(-1, 1)
t = 2 * np.sin(X[:, 0]) + 0.3 * X[:, 0] + rng.normal(0, 0.4, 40)
cv = KFold(10, shuffle=True, random_state=0)
print("degree  train MSE  cross-validated MSE")
for d in [1, 2, 3, 4, 6, 9, 12]:
    model = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression())
    err = -cross_val_score(model, X, t, cv=cv, scoring="neg_mean_squared_error").mean()
    print(f"{d:>6}  {np.mean((model.fit(X, t).predict(X) - t) ** 2):9.3f}  {err:10.3f}")
# --- checks
import math
l = LinearRegression().fit(x, y); assert np.allclose(l.predict(x), [0, 3, 6, 9]) and math.comb(13, 3) == 286
