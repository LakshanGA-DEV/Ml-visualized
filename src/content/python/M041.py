import numpy as np
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB

gauss = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)
child, adult = gauss(140, 120, 10), gauss(140, 170, 10)
print(f"bell curve heights at 140 cm: child {child:.5f}, adult {adult:.5f}")
for prior in [0.5, 0.05]:
    print(f"prior {prior}: P(child) = {prior * child / (prior * child + (1 - prior) * adult):.3f}")

X, y = load_iris(return_X_y=True)
m = GaussianNB().fit(X, y)
print("\nclass means:\n" + str(m.theta_.round(2)))
x = X[70]
joint = m.class_prior_ * np.prod(gauss(x, m.theta_, np.sqrt(m.var_)), axis=1)
print("by hand:     ", (joint / joint.sum()).round(4))
print("scikit-learn:", m.predict_proba([x])[0].round(4))
# --- checks
assert round(child, 5) == .0054 and round(adult, 5) == .00044 and round(child / (child + adult), 3) == .924
assert round(.05 * child / (.05 * child + .95 * adult), 2) == .39
