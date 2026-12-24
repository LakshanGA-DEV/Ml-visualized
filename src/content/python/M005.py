import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelSpreading

X, y = make_moons(n_samples=200, noise=0.08, random_state=3)
known = np.full(200, -1)                       # everything starts unlabelled
for c in (0, 1):
    known[np.where(y == c)[0][:3]] = c         # keep three labels per class

spread = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.9, max_iter=200).fit(X, known)
print("labels given:", (known != -1).sum(), "of", len(y))
print("label spreading:", (spread.transduction_ == y).mean())

mask = known != -1
knn = KNeighborsClassifier(1).fit(X[mask], y[mask])   # sees only the six labels
print("1-NN on the six labels:", knn.score(X, y))
# --- checks
F = np.array([0, 0, 0, 1.0]); Y = F.copy(); N = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}
r = [F]
for _ in range(2): r.append(np.array([.5 * np.mean([r[-1][j] for j in N[i]]) + .5 * Y[i] for i in range(4)]))
assert np.allclose(r[1], [0, 0, .25, .5]) and np.allclose(r[2], [0, .0625, .125, .625])
