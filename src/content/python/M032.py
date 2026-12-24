import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

x, y = np.array([[1], [2], [3], [4]]), np.array([10, 12, 30, 32])
t = DecisionTreeRegressor(max_depth=1).fit(x, y)
print(export_text(t, feature_names=["x"]))

rng = np.random.default_rng(0)
X = rng.uniform(0, 6, (200, 1))
z = 2 * np.sin(X[:, 0]) + 0.3 * X[:, 0] + rng.normal(0, 0.5, 200)
A, B, a, b = train_test_split(X, z, test_size=0.3, random_state=0)
print("depth  leaves  train MSE  test MSE")
for d in [1, 2, 4, 6, None]:
    m = DecisionTreeRegressor(max_depth=d, random_state=0).fit(A, a)
    print(f"{str(d):>5}  {m.get_n_leaves():>6}  {np.mean((m.predict(A) - a) ** 2):9.3f}  {np.mean((m.predict(B) - b) ** 2):8.3f}")
# --- checks
sse = lambda v: ((v - np.mean(v)) ** 2).sum()
assert sse(y) == 404 and sse(y[:2]) + sse(y[2:]) == 4 and round(sse(y[1:]), 2) == 242.67 and round(sse(y[:3]), 2) == 242.67
