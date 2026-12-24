import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

P = np.array([[1.0], [2], [5], [9]])
for method in ["single", "average", "ward"]:
    print(f"{method} linkage: joined, joined, height, size\n{linkage(P, method).round(2)}")
print("cut into two groups (single):", fcluster(linkage(P, "single"), 2, criterion="maxclust"))

X, y = make_moons(300, noise=0.05, random_state=0)
print("\nagreement with the two moons (1 = perfect):")
for method in ["single", "average", "ward"]:
    labels = AgglomerativeClustering(2, linkage=method).fit_predict(X)
    print(f"  {method:<8} {adjusted_rand_score(y, labels):.2f}")
# --- checks
assert linkage(P, "single")[:, 2].tolist() == [1, 3, 4] and linkage(P, "average")[1, 2] == 3.5
