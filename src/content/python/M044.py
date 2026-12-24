from math import comb
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

def majority(B, p):
    return sum(comb(B, k) * p**k * (1 - p) ** (B - k) for k in range(B // 2 + 1, B + 1))
print("independent voters, each right 70%:", {B: round(majority(B, 0.7), 3) for B in [1, 3, 5, 21]})

X, y = make_classification(1000, 20, n_informative=6, flip_y=0.05, random_state=0)
score = lambda m: round(cross_val_score(m, X, y, cv=5).mean(), 3)
print("\none tree:   ", score(DecisionTreeClassifier(random_state=0)))
for B in [5, 25, 200]:
    print(f"{B:>3} trees:  ", score(RandomForestClassifier(B, random_state=0)))
print("200 trees that may use all features at each split:", score(RandomForestClassifier(200, max_features=None, random_state=0)))
f = RandomForestClassifier(200, oob_score=True, random_state=0).fit(X, y)
print("out-of-bag score:", round(f.oob_score_, 3))
# --- checks
assert [round(majority(B, .7), 3) for B in (1, 3, 5, 21)] == [.7, .784, .837, .974]
