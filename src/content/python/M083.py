import numpy as np
import pandas as pd

rows = [("weak", 1, 80, 40), ("weak", 0, 20, 6), ("strong", 1, 20, 18), ("strong", 0, 80, 56)]
df = pd.DataFrame([(g, t, int(i < k)) for g, t, n, k in rows for i in range(n)], columns=["group", "tutoring", "passed"])
rate = df.groupby(["group", "tutoring"])["passed"].mean().unstack()
print(rate)
naive = df[df.tutoring == 1].passed.mean() - df[df.tutoring == 0].passed.mean()
adjusted = ((rate[1] - rate[0]) * df["group"].value_counts(normalize=True)).sum()
e = df.groupby("group")["tutoring"].transform("mean")                                  # propensity score
ipw = np.mean(df.tutoring * df.passed / e - (1 - df.tutoring) * df.passed / (1 - e))
print(f"naive {naive:+.2f}   adjusted {adjusted:+.2f}   weighted {ipw:+.2f}")

rng = np.random.default_rng(0)
n = 200000
z = rng.normal(size=n)                                                                 # the confounder
t = (rng.random(n) < 1 / (1 + np.exp(-1.5 * z))).astype(float)
y = 2 * t + 3 * z + rng.normal(size=n)                                                 # the true effect is 2
effect = lambda *cols: np.linalg.lstsq(np.column_stack([np.ones(n), *cols]), y, rcond=None)[0][1]
print(f"\ntrue effect 2.00   ignoring z {effect(t):.2f}   adjusting for z {effect(t, z):.2f}")
t2 = rng.integers(0, 2, n)
y2 = 2 * t2 + 3 * z + rng.normal(size=n)
print(f"randomised experiment, z never measured: {y2[t2 == 1].mean() - y2[t2 == 0].mean():.2f}")
# --- checks
assert np.isclose(naive, -.04) and np.isclose(adjusted, .2) and np.isclose(ipw, .2)
