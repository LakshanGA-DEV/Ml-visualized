from scipy.stats import loguniform
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

print("chance to hit the best 5% with 60 random trials:", round(1 - 0.95**60, 3))

X, y = make_classification(700, 12, n_informative=5, flip_y=0.05, random_state=4)
A, B, a, b = train_test_split(X, y, test_size=0.3, random_state=0)
pipe = make_pipeline(StandardScaler(), SVC())

grid = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}, cv=5).fit(A, a)
rand = RandomizedSearchCV(pipe, {"svc__C": loguniform(0.1, 100), "svc__gamma": loguniform(0.001, 1)},
                          n_iter=16, cv=5, random_state=0).fit(A, a)
for name, s in {"grid": grid, "random": rand}.items():
    best = {k: float(f"{v:.3g}") for k, v in s.best_params_.items()}
    print(f"{name:<7} {len(s.cv_results_['params'])} settings  best {best}  cv {s.best_score_:.3f}  test {s.score(B, b):.3f}")
print("default settings: test", round(pipe.fit(A, a).score(B, b), 3))
# --- checks
import math
assert round(1 - .95**60, 3) == .954 and math.ceil(math.log(.01) / math.log(.95)) == 90
