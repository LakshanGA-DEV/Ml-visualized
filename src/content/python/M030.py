import numpy as np
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso

def make(seed):                                   # x0, x1, x2 are near copies; the other 7 are noise
    rng = np.random.default_rng(seed)
    z = rng.normal(size=60)
    twins = np.c_[z, z, z] + rng.normal(0, 0.1, (60, 3))
    X = np.c_[twins, rng.normal(size=(60, 7))]
    return X, 3 * z + rng.normal(size=60)

print("sample  lasso weights of the twins   elastic net weights of the twins")
for seed in range(4):
    X, y = make(seed)
    a = Lasso(alpha=0.2).fit(X, y).coef_[:3].round(2) + 0
    b = ElasticNet(alpha=0.2, l1_ratio=0.5).fit(X, y).coef_[:3].round(2) + 0
    print(f"{seed:>5}   {str(a):<27}  {b}")

best = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5).fit(*make(0))
print("tuned: alpha", best.alpha_.round(3), " l1_ratio", best.l1_ratio_)
# --- checks
S = lambda r, a: np.sign(r) * max(abs(r) - a, 0)
en = lambda r, a, l: S(r, a * l) / (1 + a * (1 - l))
assert [en(2, 1, l) for l in (1, .5, 0)] == [1, 1, 1] and np.allclose([en(.4, 1, l) for l in (1, .5, 0)], [0, 0, .2])
