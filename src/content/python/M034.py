import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

x, y = np.array([[1], [2], [3], [4]]), np.array([10, 12, 30, 32.0])
F = np.full(4, y.mean())
for m in range(4):                                       # boosting from scratch
    print(f"round {m}: predictions {F.round(2)}  MSE {np.mean((y - F) ** 2):.2f}")
    tree = DecisionTreeRegressor(max_depth=1).fit(x, y - F)      # learn the residuals
    F += 0.5 * tree.predict(x)

rng = np.random.default_rng(0)
X = rng.uniform(0, 6, (300, 1))
z = 2 * np.sin(X[:, 0]) + 0.3 * X[:, 0] + rng.normal(0, 0.5, 300)
A, B, a, b = train_test_split(X, z, random_state=0)
g = GradientBoostingRegressor(n_estimators=600, learning_rate=0.1, max_depth=3, random_state=0).fit(A, a)
test = [np.mean((b - p) ** 2) for p in g.staged_predict(B)]
print("\ntest MSE after 1, 30, 600 trees:", [round(float(test[i - 1]), 3) for i in (1, 30, 600)], "  best at", int(np.argmin(test)) + 1, "trees")
# --- checks
F1 = np.array([16, 16, 26, 26]); assert np.mean((y - 21) ** 2) == 101 and np.mean((y - F1) ** 2) == 26
