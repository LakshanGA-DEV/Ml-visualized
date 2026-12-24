import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

two = SVC(kernel="linear", C=1e6).fit([[1, 1], [3, 3]], [-1, 1])
print("two points:   w =", two.coef_[0].round(3), " b =", two.intercept_[0].round(3),
      " street width =", (2 / np.linalg.norm(two.coef_)).round(3))
three = SVC(kernel="linear", C=1e6).fit([[1, 1], [3, 3], [4, 5]], [-1, 1, 1])
print("plus (4, 5):  w =", three.coef_[0].round(3), " b =", three.intercept_[0].round(3),
      " support vectors:", three.support_vectors_.tolist())

X, y = make_blobs(200, centers=[[0, 0], [2.6, 2.6]], cluster_std=1.2, random_state=0)
print("\n    C  street width  support vectors  train accuracy")
for C in [0.01, 0.1, 1, 100]:
    m = SVC(kernel="linear", C=C).fit(X, y)
    print(f"{C:>5}  {2 / np.linalg.norm(m.coef_):12.2f}  {len(m.support_):15}  {m.score(X, y):.3f}")
# --- checks
assert np.allclose(two.coef_, .5, atol=1e-3) and np.isclose(two.intercept_[0], -2, atol=1e-3)
