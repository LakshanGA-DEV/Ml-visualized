import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.semi_supervised import LabelSpreading

X, y = make_blobs(n_samples=150, centers=3, cluster_std=2.6, random_state=7)

supervised = LogisticRegression().fit(X, y)
print("supervised, all 150 labels:", round(supervised.score(X, y), 3))

clusters = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
print("unsupervised, 0 labels:    ", round(adjusted_rand_score(y, clusters), 3), "(agreement score)")

few = np.full(150, -1)                      # -1 means "no label"
for c in range(3):
    few[np.where(y == c)[0][:2]] = c        # keep two labels per class
semi = LabelSpreading(kernel="knn", n_neighbors=7).fit(X, few)
print("semi-supervised, 6 labels: ", round((semi.transduction_ == y).mean(), 3))
