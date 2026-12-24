import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X, y = make_classification(1500, 4, n_informative=3, n_redundant=0, shuffle=False, flip_y=0.1, random_state=6)
rng = np.random.default_rng(0)
X = np.c_[X, rng.normal(size=1500), X[:, 0] + rng.normal(0, 0.05, 1500)]
names = ["useful 0", "useful 1", "useful 2", "useless", "random number", "copy of 0"]
A, B, a, b = train_test_split(X, y, test_size=0.4, random_state=0)
m = RandomForestClassifier(200, random_state=0).fit(A, a)
print("test accuracy:", round(m.score(B, b), 3))

perm = permutation_importance(m, B, b, n_repeats=20, random_state=0)
print(f"\n{'feature':<15}built-in  permutation")
for n, i, p, s in zip(names, m.feature_importances_, perm.importances_mean, perm.importances_std):
    print(f"{n:<15}{i:8.3f}  {p:.3f} +- {s:.3f}")

both = B.copy()
both[:, [0, 5]] = both[rng.permutation(len(B))][:, [0, 5]]              # shuffle the twins together
print("\n'useful 0' and its copy shuffled together:", round(m.score(B, b) - m.score(both, b), 3))
