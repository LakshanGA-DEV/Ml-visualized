import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.multioutput import MultiOutputRegressor, RegressorChain

rng = np.random.default_rng(0)
x = rng.uniform(0, 6, 600)
y1 = 2 * np.sin(x) + 0.3 * x + rng.normal(0, 0.2, 600)
y2 = 0.6 * y1**2 - 1 + rng.normal(0, 0.2, 600)              # target 2 is built from target 1
X, Y = x.reshape(-1, 1), np.c_[y1, y2]
A, B, a, b = X[:400], X[400:], Y[:400], Y[400:]
print("Y has shape", Y.shape)

forest = lambda: RandomForestRegressor(200, min_samples_leaf=5, random_state=0)
for name, m in {"linear, separate": MultiOutputRegressor(LinearRegression()), "linear, chain": RegressorChain(LinearRegression()),
                "forest, separate": MultiOutputRegressor(forest()), "forest, chain": RegressorChain(forest()), "forest, native": forest()}.items():
    p = m.fit(A, a).predict(B)
    print(f"{name:<17} R2 for y1 {r2_score(b[:, 0], p[:, 0]):.4f}   for y2 {r2_score(b[:, 1], p[:, 1]):.4f}")
