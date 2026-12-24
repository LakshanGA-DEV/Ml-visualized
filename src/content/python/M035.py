import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss

times = np.array([20, 25, 30, 35, 60])
for guess in [30, 35, 60]:
    print(f"constant {guess}: total pinball loss {5 * mean_pinball_loss(times, np.full(5, guess), alpha=0.8):.0f}")

rng = np.random.default_rng(0)
make = lambda n: (lambda x: (x.reshape(-1, 1), 10 + 3 * x + rng.normal(0, 0.5 + 0.8 * x, n)))(rng.uniform(0, 10, n))
X, y = make(2000)                                    # the spread grows with x
models = {a: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=150, max_depth=2, learning_rate=0.1).fit(X, y)
          for a in (0.05, 0.5, 0.95)}

print("\n  x   5%    median  95%")
for x in [1, 5, 9]:
    print(f"{x:>3}  " + "  ".join(f"{m.predict([[x]])[0]:5.1f}" for m in models.values()))
Xn, yn = make(5000)
inside = (yn >= models[0.05].predict(Xn)) & (yn <= models[0.95].predict(Xn))
print(f"share of new values inside the 90% interval: {inside.mean():.1%}")
# --- checks
P = lambda g: sum(.8 * (t - g) if t >= g else .2 * (g - t) for t in times); assert np.isclose(P(30), 31) and np.isclose(P(35), 26)
