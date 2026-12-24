from itertools import permutations
import numpy as np
import shap
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

value = {(): 50, ("area",): 70, ("district",): 60, ("area", "district"): 90}
def shapley(players, v):
    share, orders = dict.fromkeys(players, 0.0), list(permutations(players))
    for order in orders:
        for i, p in enumerate(order):
            share[p] += (v[tuple(sorted(order[:i + 1]))] - v[tuple(sorted(order[:i]))]) / len(orders)
    return share
print("Shapley values:", shapley(["area", "district"], value))

data = load_diabetes(as_frame=True)
X, y = data.data[["bmi", "bp", "s5", "age"]], data.target
m = RandomForestRegressor(200, min_samples_leaf=5, random_state=0).fit(X, y)
row = X.iloc[[10]]
ex = shap.TreeExplainer(m)
phi = ex.shap_values(row)[0]
base = float(np.ravel(ex.expected_value)[0])
print("\nSHAP:", dict(zip(X.columns, phi.round(1).tolist())))
print(f"base {base:.1f} + contributions {phi.sum():.1f} = {base + phi.sum():.1f}, prediction {m.predict(row)[0]:.1f}")

rng = np.random.default_rng(0)                                          # LIME from scratch
Z = row.values + rng.normal(0, X.std().values, (3000, 4))
near = np.exp(-(((Z - row.values) / X.std().values) ** 2).sum(axis=1) / (2 * 0.75**2))
line = LinearRegression().fit((Z - row.values) / X.std().values, m.predict(X.iloc[:0].reindex(range(3000)).assign(**{c: Z[:, i] for i, c in enumerate(X.columns)})), sample_weight=near)
print("\nLIME, effect of one standard deviation:", dict(zip(X.columns, line.coef_.round(1).tolist())))
# --- checks
assert shapley(["area", "district"], value) == {"area": 25, "district": 15} and np.isclose(base + phi.sum(), m.predict(row)[0], atol=.01)
