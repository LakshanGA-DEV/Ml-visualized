import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

H = lambda p: -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
print("entropy of 0.97, 0.55, 0.20:", [round(float(H(p)), 3) for p in (0.97, 0.55, 0.20)])

X, y = load_digits(return_X_y=True)
keep = np.isin(y, [3, 8, 9])                                         # three digits that are easy to confuse
X, y = X[keep] / 16, y[keep]
def run(active, seed):
    P, T, p, t = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    rng = np.random.default_rng(seed)
    have = [int(rng.choice(np.flatnonzero(p == c))) for c in (3, 8, 9)] + rng.choice(len(P), 7, replace=False).tolist()
    out = []
    for _ in range(6):
        m = LogisticRegression(C=10, max_iter=2000).fit(P[have], p[have])
        out.append(m.score(T, t))
        pool = np.setdiff1d(np.arange(len(P)), have)
        top = np.sort(m.predict_proba(P[pool]), axis=1)
        ask = pool[np.argsort(top[:, -1] - top[:, -2])[:10]] if active else rng.choice(pool, 10, replace=False)
        have += ask.tolist()                                         # a human would label these ten now
    return out
a, r = (np.mean([run(flag, s) for s in range(20)], axis=0) for flag in (True, False))
print("\nlabels  uncertain first  random")
for i in range(6):
    print(f"{10 + 10 * i:>6}  {a[i]:15.3f}  {r[i]:.3f}")
# --- checks
assert [round(float(H(p)), 3) for p in (.97, .55, .2)] == [.194, .993, .722]
