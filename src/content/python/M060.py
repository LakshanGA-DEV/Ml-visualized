import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

P, lab = np.array([[1.0], [2], [9], [11]]), np.array([0, 0, 1, 1])
print("silhouettes:", silhouette_samples(P, lab).round(3), " mean:", round(silhouette_score(P, lab), 3))

X, y = make_blobs(400, centers=[[0, 0], [5, 0], [0, 5], [6, 6]], cluster_std=0.9, random_state=1)
print("\nk  inertia  silhouette")
for k in range(2, 9):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"{k}  {m.inertia_:7.0f}  {silhouette_score(X, m.labels_):.3f}")
print("agreement with the true groups at k = 4:", round(float(adjusted_rand_score(y, KMeans(4, n_init=10, random_state=0).fit_predict(X))), 3))

noise = np.random.default_rng(0).uniform(size=(400, 2))
print("best silhouette on pure noise:", round(max(float(silhouette_score(noise, KMeans(k, n_init=10, random_state=0).fit_predict(noise))) for k in range(2, 9)), 3))
# --- checks
s = silhouette_samples(P, lab); assert s[1] == .875 and round(s[2], 3) == .733 and round(s.mean(), 3) == .822
