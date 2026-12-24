import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import cross_validate
from sklearn.svm import SVC

a, b = np.array([1, 2]), np.array([3, 1])
phi = lambda x: np.array([x[0] ** 2, np.sqrt(2) * x[0] * x[1], x[1] ** 2])
print("kernel:", (a @ b) ** 2, "  lift and dot product:", round(phi(a) @ phi(b), 6))

X, y = make_circles(300, noise=0.12, factor=0.45, random_state=0)
cv = lambda m, X: cross_validate(m, X, y, cv=5, return_train_score=True)
lifted = np.c_[X, (X**2).sum(axis=1)]                     # one hand-made feature: the squared radius
print("\nlinear kernel:              ", cv(SVC(kernel="linear"), X)["test_score"].mean().round(3))
print("linear kernel plus radius^2:", cv(SVC(kernel="linear"), lifted)["test_score"].mean().round(3))

print("\n gamma  train  validation")
for g in [0.01, 1, 10, 1000]:
    r = cv(SVC(kernel="rbf", gamma=g), X)
    print(f"{g:>6}  {r['train_score'].mean():.3f}  {r['test_score'].mean():.3f}")
# --- checks
assert np.isclose(phi(a) @ phi(b), 25) and np.allclose(phi(a).round(2), [1, 2.83, 4]) and np.allclose(phi(b).round(2), [9, 4.24, 1])
