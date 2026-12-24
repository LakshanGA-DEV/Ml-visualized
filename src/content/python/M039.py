import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))      # subtracting the maximum avoids overflow
    return e / e.sum(axis=-1, keepdims=True)

print("softmax(2, 1, 0)      =", softmax(np.array([2.0, 1, 0])).round(3))
print("softmax(102, 101, 100) =", softmax(np.array([102.0, 101, 100])).round(3))
print("softmax(1000, 0, 0)   =", softmax(np.array([1000.0, 0, 0])).round(3))

X, y = load_iris(return_X_y=True)
m = LogisticRegression(max_iter=1000).fit(X, y)
flower = X[[70]]
print("\nscores:       ", m.decision_function(flower)[0].round(2))
print("own softmax:  ", softmax(m.decision_function(flower))[0].round(3))
print("predict_proba:", m.predict_proba(flower)[0].round(3), "  true class:", y[70])
# --- checks
p = softmax(np.array([2., 1, 0])); assert np.allclose(-np.log(p[[0, 2]]).round(2), [.41, 2.41]) and np.allclose(p.round(3), [.665, .245, .09])
assert np.allclose(softmax(m.decision_function(X)), m.predict_proba(X))
