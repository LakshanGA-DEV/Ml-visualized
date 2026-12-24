import numpy as np
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def gain(left, right, lam=1.0, gamma=0.0):
    score = lambda t: np.sum(t) ** 2 / (len(t) + lam)             # g = -y, h = 1 for squared error
    return 0.5 * (score(left) + score(right) - score(left + right)) - gamma
print("gain by formula:", round(gain([4, 6], [-5, -3]), 2))

X, y = np.array([[1.0], [2], [3], [4]]), np.array([4.0, 6, -5, -3])
one = xgb.XGBRegressor(n_estimators=1, max_depth=1, learning_rate=1, reg_lambda=1, base_score=0, min_child_weight=0).fit(X, y)
print(one.get_booster().get_dump(with_stats=True)[0])

X, y = load_breast_cancer(return_X_y=True)
A, T, a, t = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)      # final test
A, V, a, v = train_test_split(A, a, test_size=0.2, stratify=a, random_state=0)      # for early stopping
m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3, early_stopping_rounds=30, eval_metric="logloss")
m.fit(A, a, eval_set=[(V, v)], verbose=False)
print(f"stopped at {m.best_iteration + 1} trees, test accuracy {m.score(T, t):.3f}")
# --- checks
assert round(gain([4, 6], [-5, -3]), 2) == 26.93 and np.allclose(sorted(set(one.predict(np.array([[1.], [4.]])).round(2))), [-2.67, 3.33])
