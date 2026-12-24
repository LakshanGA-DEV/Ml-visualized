import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

r = ks_2samp([1, 2, 3, 4], [3, 4, 5, 6])
print(f"small example: D = {r.statistic}, p = {r.pvalue:.2f}")

rng = np.random.default_rng(0)
def world(n, shift=0.0, rule=1.0):
    X = rng.normal(shift, 1, (n, 2))
    return X, (rng.random(n) < 1 / (1 + np.exp(-3 * (X[:, 0] + rule * X[:, 1])))).astype(int)
def psi(a, b, bins=10):
    edges = np.quantile(a, np.linspace(0, 1, bins + 1)); edges[[0, -1]] = -np.inf, np.inf
    p, q = np.histogram(a, edges)[0] / len(a) + 1e-6, np.histogram(b, edges)[0] / len(b) + 1e-6
    return np.sum((q - p) * np.log(q / p))

X, y = world(3000)
m = LogisticRegression().fit(X, y)
print("\nsituation          KS for x2   p-value    PSI   error rate")
for name, kw in {"nothing changes": {}, "inputs shift": {"shift": 0.7}, "the rule changes": {"rule": -1.0}}.items():
    Xn, yn = world(3000, **kw)
    k = ks_2samp(X[:, 1], Xn[:, 1])
    print(f"{name:<18} {k.statistic:8.3f}   {k.pvalue:.4f}   {psi(X[:, 1], Xn[:, 1]):.3f}   {1 - m.score(Xn, yn):.3f}")
# --- checks
assert r.statistic == .5 and round(r.pvalue, 2) == .77
