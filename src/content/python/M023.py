import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

wrong, right = [], []
for seed in range(20):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(60, 1000)), rng.integers(0, 2, 60)        # pure noise, coin flips

    best = SelectKBest(f_classif, k=10).fit_transform(X, y)           # WRONG: sees every row
    wrong.append(cross_val_score(LogisticRegression(), best, y, cv=5).mean())

    pipe = make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression())   # RIGHT
    right.append(cross_val_score(pipe, X, y, cv=5).mean())

print(f"selection outside cross-validation: {np.mean(wrong):.3f}")
print(f"selection inside a pipeline:        {np.mean(right):.3f}")
print("the truth:                          0.500")
# --- checks
assert round(np.sqrt(2 * np.log(1000) / 60), 2) == .48 and np.mean(wrong) > .8 and abs(np.mean(right) - .5) < .06
