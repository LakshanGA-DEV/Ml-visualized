import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

truth = np.array([1] * 20 + [0] * 80)                                  # 20 spam, 80 normal
guess = np.array([1] * 15 + [0] * 5 + [1] * 10 + [0] * 70)
print(f"accuracy {accuracy_score(truth, guess)}  precision {precision_score(truth, guess)}  "
      f"recall {recall_score(truth, guess)}  F1 {f1_score(truth, guess):.3f}")

X, y = make_classification(4000, 10, weights=[0.85], flip_y=0.03, class_sep=0.8, random_state=0)
A, B, a, b = train_test_split(X, y, stratify=y, random_state=0)
p = LogisticRegression().fit(A, a).predict_proba(B)[:, 1]
print("\nthreshold  precision  recall  F1")
for t in [0.1, 0.3, 0.5, 0.7]:
    g = p >= t
    print(f"{t:>9}  {precision_score(b, g):9.2f}  {recall_score(b, g):6.2f}  {f1_score(b, g):.2f}")
print("\n" + classification_report(b, p >= 0.5, digits=2))
# --- checks
assert round(f1_score(truth, guess), 3) == .667
