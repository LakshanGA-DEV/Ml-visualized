import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(6)
hour = np.arange(168) % 24
weekend = (np.arange(168) // 24 >= 5).astype(int)
orders = 40 + 22 * np.cos(2 * np.pi * (hour - 19) / 24) + 12 * weekend + rng.normal(0, 5, 168)

angle = 2 * np.pi * hour / 24
sets = {"raw hour": np.c_[hour],
        "sin + cos": np.c_[np.sin(angle), np.cos(angle)],
        "sin + cos + weekend": np.c_[np.sin(angle), np.cos(angle), weekend]}
for name, X in sets.items():
    model = LinearRegression().fit(X, orders)
    print(f"{name:<20} R2 = {model.score(X, orders):.3f}")

a, b = model.coef_[:2]
print("peak hour read from the weights:", round(np.arctan2(a, b) * 24 / (2 * np.pi) % 24, 1))
# --- checks
P = lambda h: np.array([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)])
assert np.allclose(P(23).round(3), [-.259, .966]) and round(np.linalg.norm(P(23) - P(0)), 3) == .261 and np.isclose(np.linalg.norm(P(12) - P(0)), 2)
