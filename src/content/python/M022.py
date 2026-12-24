import numpy as np
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

F, p = f_classif([[1], [2], [3], [7], [8], [9]], [0, 0, 0, 1, 1, 1])
print("F by hand was 54, scikit-learn says", F[0].round(3))

X, y = load_iris(return_X_y=True)
noisy = np.c_[X, np.random.default_rng(0).normal(size=(150, 50))]      # add 50 useless columns
plain = make_pipeline(LogisticRegression(max_iter=5000))
picky = make_pipeline(SelectKBest(f_classif, k=4), LogisticRegression(max_iter=5000))
print("all 54 columns:      ", cross_val_score(plain, noisy, y, cv=5).mean().round(3))
print("best 4 in each fold: ", cross_val_score(picky, noisy, y, cv=5).mean().round(3))
kept = picky.fit(noisy, y)[0].get_support(indices=True)
print("columns kept:", kept, "(0 to 3 are the real ones)")
# --- checks
assert np.isclose(F[0], 54)
