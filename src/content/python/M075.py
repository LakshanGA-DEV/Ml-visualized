import hashlib
import json
import numpy as np
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

draw = lambda seed: np.random.default_rng(seed).integers(0, 100, 5).tolist()
print("seed 42:", draw(42), "\nseed 42:", draw(42), "\nseed 7: ", draw(7))

X, y = make_classification(500, 15, n_informative=5, flip_y=0.1, random_state=0)
def score(model, seed):
    A, B, a, b = train_test_split(X, y, test_size=0.3, random_state=seed)
    return model(100, random_state=seed).fit(A, a).score(B, b)
rf = np.array([score(RandomForestClassifier, s) for s in range(20)])
et = np.array([score(ExtraTreesClassifier, s) for s in range(20)])
d = et - rf
print(f"\nrandom forest {rf.mean():.3f} +- {rf.std(ddof=1):.3f}   extra trees {et.mean():.3f} +- {et.std(ddof=1):.3f}")
print(f"single seeds: extra trees win {np.sum(d > 0)}, lose {np.sum(d < 0)}, tie {np.sum(d == 0)} times")
print(f"paired difference {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(20):.4f} (standard error)")

log = {"model": "RandomForest", "n_estimators": 100, "seeds": 20, "accuracy": round(float(rf.mean()), 3),
       "data": hashlib.sha256(X.tobytes()).hexdigest()[:12], "sklearn": sklearn.__version__.rsplit(".", 1)[0]}
print("\nlog entry:", json.dumps(log))
# --- checks
a, b = np.array([.84, .88, .85, .87, .86]), np.array([.86, .85, .89, .84, .87])
assert round(a.mean(), 3) == .86 and round(b.mean(), 3) == .862 and round(a.std(ddof=1), 3) == .016 and round(b.std(ddof=1), 3) == .019
