import numpy as np
from scipy.stats import hypergeom
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

h = hypergeom(100, 10, 20)                                    # 100 rows, 10 positives, 20 drawn
print("chance of k positives in a random test set:", {k: round(float(h.pmf(k)), 3) for k in range(4)}, " 4 or more:", round(1 - h.cdf(3), 3))

y = np.array([1] * 10 + [0] * 90)
for strat in [None, y]:
    n = [train_test_split(y, test_size=0.2, stratify=strat, random_state=s)[1].sum() for s in range(1000)]
    print(f"{'random    ' if strat is None else 'stratified'}: {min(n)} to {max(n)} positives in the test set")

X, t = make_classification(400, 6, weights=[0.93], class_sep=1.2, flip_y=0, random_state=0)
print("\nspread of the recall over 300 splits (standard deviation)")
for strat in [None, t]:
    r = []
    for s in range(300):
        A, B, a, b = train_test_split(X, t, test_size=0.2, stratify=strat, random_state=s)
        if b.sum(): r.append(recall_score(b, LogisticRegression().fit(A, a).predict(B)))
    print(f"{'random    ' if strat is None else 'stratified'}: {np.std(r):.3f}")
# --- checks
assert [round(float(h.pmf(k)), 3) for k in range(4)] == [.095, .268, .318, .209] and round(1 - h.cdf(3), 3) == .11
