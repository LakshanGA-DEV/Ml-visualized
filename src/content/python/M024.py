import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X, y = X[:, :5], y                                   # five features, to leave some room for error
model = make_pipeline(StandardScaler(), LogisticRegression())

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv)
print("score in each fold:", scores.round(3))
print(f"mean {scores.mean():.3f}, standard deviation {scores.std():.3f}")

single = []
for seed in range(30):                               # 30 different single splits
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed)
    single.append(model.fit(a, c).score(b, d))
print(f"one split alone can give anything from {min(single):.3f} to {max(single):.3f}")
# --- checks
assert round(np.std([1, .5, 1]), 3) == .236
