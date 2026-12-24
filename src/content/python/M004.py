import numpy as np
from sklearn.cluster import KMeans

X = np.array([[10, 2], [9, 1], [11, 3], [2, 12], [1, 10], [3, 11]])   # library, gaming

km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)           # no y here
print("cluster of each student:", km.labels_)
for k in range(2):
    size = (km.labels_ == k).sum()
    print(f"group {k}: {size} students, average library and gaming hours", km.cluster_centers_[k].round(1))
# --- checks
c = sorted(km.cluster_centers_.round(6).tolist())
assert c == [[2, 11], [10, 2]]
