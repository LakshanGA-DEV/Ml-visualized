import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

y = np.array([10, 20, 30, 40])
p = np.array([12, 19, 33, 34])
print("MAE ", mean_absolute_error(y, p))
print("RMSE", round(root_mean_squared_error(y, p), 3))
print("R2  ", r2_score(y, p))

truth = np.linspace(10, 100, 10)
steady = truth + 3                                          # always 3 too high
risky = truth.copy(); risky[4] += 30                        # nine perfect, one off by 30
print("\n           MAE   RMSE     R2")
for name, q in {"steady": steady, "risky": risky, "mean only": np.full(10, truth.mean())}.items():
    print(f"{name:<10}{mean_absolute_error(truth, q):4.1f}  {root_mean_squared_error(truth, q):5.2f}  {r2_score(truth, q):5.3f}")
# --- checks
assert mean_absolute_error(y, p) == 3 and round(12.5 ** .5, 2) == 3.54 and np.isclose(r2_score(y, p), .9)
