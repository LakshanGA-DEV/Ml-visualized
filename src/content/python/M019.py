import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

people = np.array([[25, 30000], [60, 30200], [26, 32000], [40, 45000]], float)   # age, income
dist = lambda P: np.linalg.norm(P[1:] - P[0], axis=1).round(2)
print("distance from person 0, raw:   ", dist(people))
print("distance from person 0, scaled:", dist(StandardScaler().fit_transform(people)))

X, y = load_wine(return_X_y=True)
raw = cross_val_score(KNeighborsClassifier(), X, y, cv=5).mean()
scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), X, y, cv=5).mean()
print(f"KNN on wine: raw {raw:.3f}, scaled {scaled:.3f}")
# --- checks
a = np.array([20, 30, 40, 50, 60.]); assert abs(a.std() - 14.142) < 1e-3 and np.subtract(*np.percentile(a, [75, 25])) == 20 and abs(30 / a.std() - 2.12) < .002
