from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

X, y = make_friedman1(n_samples=1500, noise=2.0, random_state=0)      # 10 features, a curved target
A, B, a, b = train_test_split(X, y, test_size=0.5, random_state=0)

tree = DecisionTreeRegressor(random_state=0).fit(A, a)
print(f"one deep tree:  train R2 {tree.score(A, a):.2f}   test R2 {tree.score(B, b):.2f}")
for n in [5, 50, 500]:
    f = RandomForestRegressor(n_estimators=n, max_features=1/3, random_state=0).fit(A, a)
    print(f"{n:>3} trees:      train R2 {f.score(A, a):.2f}   test R2 {f.score(B, b):.2f}")

f = RandomForestRegressor(n_estimators=500, max_features=1/3, oob_score=True, random_state=0).fit(A, a)
print(f"out-of-bag R2 without using the test set: {f.oob_score_:.2f}")
print("share of rows left out per tree:", round((1 - 1 / len(A)) ** len(A), 3))
# --- checks
import numpy as np
p = np.array([17, 24, 19, 22, 16]); assert np.isclose(p.mean(), 19.6) and np.isclose(abs(p - 20).mean(), 2.8)
