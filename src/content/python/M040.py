import numpy as np
from collections import Counter
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P = np.array([[2, 3], [4, 4], [3, 5], [0, 0], [6, 6]])
label = np.array(["red", "blue", "blue", "red", "red"])
d = np.linalg.norm(P - [3, 3], axis=1)                     # distance to the new point
for k in [1, 3, 5]:
    near = np.argsort(d)[:k]
    print(f"k = {k}: distances {d[near].round(2)}  votes {dict(Counter(label[near].tolist()))}")

X, y = load_breast_cancer(return_X_y=True)
print("\n  k  cross-validated accuracy")
for k in [1, 3, 5, 9, 15, 51, 201]:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
    print(f"{k:>3}  {cross_val_score(m, X, y, cv=5).mean():.3f}")
# --- checks
assert round(.01 ** .1, 2) == .63
