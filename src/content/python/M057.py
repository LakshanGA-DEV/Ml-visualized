import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

def kmeans(X, C):
    while True:
        group = ((X[:, None] - C) ** 2).sum(axis=2).argmin(axis=1)               # assign
        new = np.array([X[group == c].mean(axis=0) for c in range(len(C))])      # update
        print("groups", group, " centroids", new.ravel(), " inertia", ((X - new[group]) ** 2).sum())
        if np.allclose(new, C): return group, C
        C = new

kmeans(np.array([[1.0], [2], [9], [10]]), np.array([[1.0], [2.0]]))

X, _ = make_blobs(500, centers=6, cluster_std=0.8, random_state=3)
single = [KMeans(6, init="random", n_init=1, random_state=s).fit(X).inertia_ for s in range(10)]
print("\ninertia of ten single random starts:", np.round(single).astype(int))
print("best of ten k-means++ starts:       ", round(KMeans(6, n_init=10, random_state=0).fit(X).inertia_))
# --- checks
assert (1 - 1) ** 2 + (2 - 7) ** 2 + (9 - 7) ** 2 + (10 - 7) ** 2 == 38
