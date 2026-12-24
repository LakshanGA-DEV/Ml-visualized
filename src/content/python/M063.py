import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(0)
cuts = rng.uniform(1, 100, 100000)
print(f"100 is alone after one cut in {np.mean(cuts >= 4):.1%} of cases")

c = lambda n: 2 * sum(1 / i for i in range(1, n)) - 2 * (n - 1) / n
print("c(5) =", round(c(5), 2), "  score at depth 1.03:", round(2 ** (-1.03 / c(5)), 2), "  at depth 3:", round(2 ** (-3 / c(5)), 2))

normal = rng.normal(0, 1, (300, 2))
odd = rng.uniform(3.5, 6, (10, 2)) * rng.choice([-1, 1], (10, 2))          # ten planted anomalies
X = np.vstack([normal, odd])
m = IsolationForest(n_estimators=200, contamination=10 / 310, random_state=0).fit(X)
flag = m.predict(X) == -1
print("\nflagged:", flag.sum(), "  of these really planted:", flag[300:].sum())
s = -m.score_samples(X)
print(f"average score: normal points {s[:300].mean():.2f}, planted anomalies {s[300:].mean():.2f}")
# --- checks
assert round(c(5), 2) == 2.57 and round(2 ** (-1.03 / c(5)), 2) == .76 and round(2 ** (-3 / c(5)), 2) == .44
