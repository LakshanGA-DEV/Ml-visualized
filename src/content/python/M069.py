import numpy as np
from sklearn.metrics import average_precision_score, precision_score, roc_auc_score, roc_curve

y = np.array([1, 1, 0, 1, 0])
s = np.array([0.9, 0.8, 0.6, 0.5, 0.2])

def auc_by_pairs(y, s):
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg
    return np.mean((d > 0) + 0.5 * (d == 0))
print("AUC by pairs:", auc_by_pairs(y, s).round(4), "  scikit-learn:", round(roc_auc_score(y, s), 4))
print("average precision:", round(average_precision_score(y, s), 4))
print("AUC of the squared scores:", round(roc_auc_score(y, s**2), 4))
fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
print("curve points (FPR, TPR):", [(float(a), round(float(b), 2)) for a, b in zip(fpr, tpr)])

rng = np.random.default_rng(0)
print("\npositives   AUC    average precision")
for share in [0.5, 0.1, 0.01]:
    n1 = int(100000 * share)
    truth = np.r_[np.ones(n1), np.zeros(100000 - n1)]
    score = np.r_[rng.normal(2.3, 1, n1), rng.normal(0, 1, 100000 - n1)]        # same quality of ranking
    print(f"{share:>8.0%}  {roc_auc_score(truth, score):.3f}  {average_precision_score(truth, score):.3f}")
# --- checks
assert np.isclose(auc_by_pairs(y, s), 5 / 6) and np.isclose(average_precision_score(y, s), 11 / 12)
