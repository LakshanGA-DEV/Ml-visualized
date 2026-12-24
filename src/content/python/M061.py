import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X = np.array([[2, 1], [-2, -1], [1, 2], [-1, -2.0]])
C = np.cov(X.T)
values, vectors = np.linalg.eigh(C)
values, vectors = values[::-1], vectors[:, ::-1]                       # largest first
print("covariance:\n", C.round(2))
print("eigenvalues", values.round(2), " shares", (values / values.sum()).round(2))
print("scikit-learn shares", PCA().fit(X).explained_variance_ratio_.round(2))
print("first axis:", np.abs(vectors[:, 0]).round(3), " (2, 1) becomes", abs(X[0] @ vectors[:, 0]).round(2))

D, y = load_digits(return_X_y=True)                                    # 64 pixels per image
share = np.cumsum(PCA().fit(D).explained_variance_ratio_)
print("\ncomponents for 80%, 90%, 95% of the variance:", [int(np.argmax(share >= s)) + 1 for s in (0.8, 0.9, 0.95)])
for k in [2, 10, 30, 64]:
    acc = cross_val_score(make_pipeline(PCA(k, random_state=0), LogisticRegression(max_iter=5000)), D, y, cv=5).mean()
    print(f"{k:>2} components: accuracy {acc:.3f}")
# --- checks
assert np.allclose(values, [6, 2 / 3]) and np.isclose(abs(X[0] @ vectors[:, 0]), 3 / np.sqrt(2))
