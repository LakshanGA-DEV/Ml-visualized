import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

P = np.array([[1.0], [2], [3], [8], [9], [20]])
d = DBSCAN(eps=1.5, min_samples=3).fit(P)
print("labels:", d.labels_, "  core points:", P[d.core_sample_indices_].ravel())
print("with min_samples = 2:", DBSCAN(eps=1.5, min_samples=2).fit(P).labels_)

X, y = make_moons(400, noise=0.07, random_state=0)
print("\nagreement with the true moons (1 = perfect)")
print("k-means:", round(adjusted_rand_score(y, KMeans(2, n_init=10, random_state=0).fit_predict(X)), 2))
for eps in [0.03, 0.08, 0.2, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"DBSCAN eps {eps:<4}: {adjusted_rand_score(y, lab):.2f}   clusters {lab.max() + 1:>2}   noise points {np.sum(lab == -1)}")
# --- checks
assert d.labels_.tolist() == [0, 0, 0, -1, -1, -1]
