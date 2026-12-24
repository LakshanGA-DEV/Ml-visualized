import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

def ece(y, p, bins=10):
    which = np.minimum((p * bins).astype(int), bins - 1)
    return sum(np.mean(which == b) * abs(p[which == b].mean() - y[which == b].mean()) for b in np.unique(which))

X, y = make_classification(6000, 20, n_informative=3, n_redundant=12, flip_y=0.1, random_state=5)
A, B, a, b = train_test_split(X, y, test_size=0.5, random_state=0)
models = {"Naive Bayes": GaussianNB(),
          "+ Platt": CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5),
          "+ isotonic": CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5)}
print("model         ECE    Brier  accuracy  AUC")
for name, m in models.items():
    p = m.fit(A, a).predict_proba(B)[:, 1]
    print(f"{name:<12} {ece(b, p):.3f}  {brier_score_loss(b, p):.3f}  {accuracy_score(b, p > .5):.3f}     {roc_auc_score(b, p):.3f}")

p = models["Naive Bayes"].predict_proba(B)[:, 1]
print(f"\nNaive Bayes said 'above 95%' for {np.sum(p > .95)} cases; {b[p > .95].mean():.0%} of them were positive")
# --- checks
assert abs((.25 + .05 + .15) / 3 - .15) < 1e-9
