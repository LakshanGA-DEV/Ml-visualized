import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(0)
seen = [len(set(rng.integers(0, 1000, 1000))) / 1000 for _ in range(200)]
print(f"distinct rows in a bootstrap sample: {np.mean(seen):.1%}")

X, y = make_classification(800, 15, n_informative=6, flip_y=0.05, random_state=2)
score = lambda m: cross_val_score(m, X, y, cv=5).mean()
print("\nbase model           alone   bagged (100 copies)")
for name, base in {"deep tree": DecisionTreeClassifier(random_state=0), "stump (depth 1)": DecisionTreeClassifier(max_depth=1),
                   "logistic regression": LogisticRegression()}.items():
    print(f"{name:<20} {score(base):.3f}   {score(BaggingClassifier(base, 100, random_state=0)):.3f}")

bag = BaggingClassifier(DecisionTreeClassifier(), 100, oob_score=True, random_state=0).fit(X, y)
print("\nout-of-bag score of the bagged trees:", round(bag.oob_score_, 3))
