from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
print("rows:", len(X_train), "train,", len(X_val), "validation,", len(X_test), "test")

best_depth, best_score = None, 0
for depth in [1, 2, 3, 5, 10]:
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
    val = m.score(X_val, y_val)
    print(f"depth {depth:>2}: train {m.score(X_train, y_train):.3f}  validation {val:.3f}")
    if val > best_score:
        best_depth, best_score = depth, val

final = DecisionTreeClassifier(max_depth=best_depth, random_state=0).fit(X_rest, y_rest)
print(f"chosen depth {best_depth}, test accuracy {final.score(X_test, y_test):.3f}")
# --- checks
import math
assert abs(math.sqrt(.16 / 200) - .0283) < 1e-4 and abs(math.sqrt(.16 / 20) - .0894) < 1e-4
