import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

X, y01 = make_moons(400, noise=0.2, random_state=0)
y = 2 * y01 - 1                                             # labels -1 and +1

w, F = np.full(400, 1 / 400), np.zeros(400)
for m in range(1, 101):
    stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y, sample_weight=w)
    h = stump.predict(X)
    err = w[h != y].sum()
    alpha = 0.5 * np.log((1 - err) / err)                  # few mistakes, big say
    w = w * np.exp(-alpha * y * h)
    w /= w.sum()
    F += alpha * h
    if m in (1, 2, 10, 100):
        print(f"stump {m:>3}: error {err:.3f}  say {alpha:.3f}  accuracy of the team {np.mean(np.sign(F) == y):.3f}")

ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=100).fit(X, y)
print("scikit-learn with 100 stumps:", ada.score(X, y))
# --- checks
a = .5 * np.log(.7 / .3); u, r = .1 * np.exp(a), .1 * np.exp(-a); Z = 3 * u + 7 * r
assert round(a, 3) == .424 and round(u / Z, 3) == .167 and round(r / Z, 3) == .071 and round(u, 3) == .153 and round(r, 3) == .065
