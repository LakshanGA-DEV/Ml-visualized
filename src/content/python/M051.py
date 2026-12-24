import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

sig = lambda z: 1 / (1 + np.exp(-z))
y = np.array([1, 1, 0, 1])
F = np.full(4, np.log(0.75 / 0.25))
r = y - sig(F)
leaves = [np.array([0, 1, 3]), np.array([2])]                   # the tree separates person C
for leaf in leaves:
    F[leaf] += 0.5 * r[leaf].sum() / np.sum(sig(F[leaf]) * (1 - sig(F[leaf])))
print("start 0.75 for all, after one tree:", sig(F).round(3))

X, t = make_classification(3000, 20, n_informative=8, flip_y=0.1, random_state=0)
A, B, a, b = train_test_split(X, t, test_size=0.4, random_state=0)
g = GradientBoostingClassifier(n_estimators=500, learning_rate=0.2, max_depth=3, random_state=0).fit(A, a)
test = [log_loss(b, p) for p in g.staged_predict_proba(B)]
best = int(np.argmin(test)) + 1
print(f"test log loss: 1 tree {test[0]:.3f}, {best} trees {min(test):.3f}, 500 trees {test[-1]:.3f}")
early = GradientBoostingClassifier(n_estimators=500, learning_rate=0.2, max_depth=3, n_iter_no_change=15, random_state=0).fit(A, a)
print(f"early stopping used {early.n_estimators_} trees: accuracy {early.score(B, b):.3f} (500 trees: {g.score(B, b):.3f})")
# --- checks
assert round(sig(F)[2], 3) == .289
