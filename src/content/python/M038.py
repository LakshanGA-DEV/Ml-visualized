import numpy as np
from sklearn.linear_model import LogisticRegression

hours = np.array([1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7])
passed = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
sigmoid = lambda z: 1 / (1 + np.exp(-z))

X = np.c_[np.ones(10), hours]                     # the column of ones carries the intercept
w = np.zeros(2)
for step in range(60001):
    p = sigmoid(X @ w)
    if step in (0, 100, 60000):
        loss = -np.mean(passed * np.log(p) + (1 - passed) * np.log(1 - p))
        print(f"step {step:>5}: loss {loss:.4f}  b {w[0]:7.3f}  w {w[1]:.3f}")
    w -= 0.1 * X.T @ (p - passed) / 10            # error times input

m = LogisticRegression(C=1e6, max_iter=10000).fit(hours.reshape(-1, 1), passed)
print(f"scikit-learn:             b {m.intercept_[0]:7.3f}  w {m.coef_[0, 0]:.3f}")
print("boundary at", round(-w[0] / w[1], 2), "hours; each extra hour multiplies the odds by", round(np.exp(w[1]), 1))
# --- checks
assert np.allclose(sigmoid(np.array([-3, 0, 3])).round(3), [.047, .5, .953]) and round(-np.log(sigmoid(-3)), 2) == 3.05 and round(np.exp(1.5), 2) == 4.48
assert abs(m.coef_[0, 0] - w[1]) < .01
