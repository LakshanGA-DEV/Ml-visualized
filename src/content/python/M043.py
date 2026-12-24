import numpy as np
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text

def entropy(*counts):
    p = np.array(counts) / sum(counts)
    return -sum(q * np.log2(q) for q in p if q > 0)
def gain(left, right):
    n, parent = sum(left) + sum(right), np.add(left, right)
    return entropy(*parent) - sum(left) / n * entropy(*left) - sum(right) / n * entropy(*right)
print("gain of 'contains free':", round(gain((4, 1), (1, 4)), 3))
print("gain of 'has a link':   ", round(gain((3, 3), (2, 2)), 3))

iris = load_iris()
t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(iris.data, iris.target)
print("\n" + export_text(t, feature_names=iris.feature_names))

X, y = make_classification(600, 8, n_informative=4, flip_y=0.15, random_state=1)
print("depth  train  validation")
for d in [1, 3, 5, 8, None]:
    r = cross_validate(DecisionTreeClassifier(max_depth=d, random_state=0), X, y, cv=5, return_train_score=True)
    print(f"{str(d):>5}  {r['train_score'].mean():.3f}  {r['test_score'].mean():.3f}")
# --- checks
assert round(entropy(4, 1), 3) == .722
