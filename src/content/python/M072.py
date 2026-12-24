import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(6000, 12, n_informative=6, n_clusters_per_class=3, class_sep=1.0, flip_y=0.03, random_state=1)
models = {"logistic regression (simple)": LogisticRegression(),
          "tree with depth 6": DecisionTreeClassifier(max_depth=6, random_state=0),
          "tree without limit": DecisionTreeClassifier(random_state=0)}
for name, m in models.items():
    sizes, tr, va = learning_curve(m, X, y, train_sizes=[100, 400, 1600, 4800], cv=5, shuffle=True, random_state=0)
    print(name)
    for n, t, v in zip(sizes, tr.mean(axis=1), va.mean(axis=1)):
        print(f"  {n:>5} rows: train {t:.3f}  validation {v:.3f}  gap {t - v:.3f}")
