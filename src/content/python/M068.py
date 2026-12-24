import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

names = ["cat", "dog", "fox"]
C = np.array([[40, 5, 5], [2, 27, 1], [8, 0, 12]])
print("accuracy:", np.trace(C) / C.sum())
for i, n in enumerate(names):
    print(f"{n}: recall {C[i, i] / C[i].sum():.2f}  precision {C[i, i] / C[:, i].sum():.2f}")

print("\ntwo classes, order TN FP FN TP:", confusion_matrix([0, 0, 0, 1, 1], [0, 0, 1, 1, 0]).ravel())

X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
M = confusion_matrix(b, GaussianNB().fit(A, a).predict(B))
wrong = M - np.diag(np.diag(M))
print("\nmost frequent mistakes on the digits:")
for flat in np.argsort(wrong.ravel())[::-1][:4]:
    t, p = divmod(int(flat), 10)
    print(f"  true {t} predicted as {p}: {wrong[t, p]} times")
# --- checks
assert np.trace(C) == 79 and round(12 / 18, 2) == .67
