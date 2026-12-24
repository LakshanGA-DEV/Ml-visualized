import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([1, 2, 3, 4.0])
y = np.array([40, 50, 55, 65.0])

w = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
b = y.mean() - w * x.mean()
print("formula:          w =", w, " b =", b)

A = np.c_[np.ones(4), x]                         # a column of ones for the intercept
print("normal equation: ", np.linalg.solve(A.T @ A, A.T @ y).round(6), "(b, w)")

w, b = 0.0, 0.0
for step in range(5000):                         # gradient descent
    e = y - (w * x + b)
    w += 0.05 * 2 * np.mean(e * x)
    b += 0.05 * 2 * np.mean(e)
print("gradient descent: w =", round(w, 4), " b =", round(b, 4))

m = LinearRegression().fit(x.reshape(-1, 1), y)
print("scikit-learn:     w =", m.coef_[0].round(6), " b =", round(m.intercept_, 6), " R2 =", round(m.score(x.reshape(-1, 1), y), 4))
# --- checks
assert np.isclose(w, 8, atol=1e-3) and np.isclose(b, 32.5, atol=1e-3)
