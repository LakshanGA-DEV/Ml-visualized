import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

level = 10
for y in [12, 11, 15]:
    print(f"forecast {level}, actual {y}", end="  ")
    level = 0.5 * y + 0.5 * level
    print("-> new level", level)

rng = np.random.default_rng(0)
t = np.arange(400)
s = pd.Series(50 + 0.05 * t + 8 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 2, 400),
              index=pd.date_range("2025-01-01", periods=400))
df = pd.DataFrame({"y": s, "lag1": s.shift(1), "lag7": s.shift(7),
                   "mean7": s.shift(1).rolling(7).mean()}).dropna()        # shift first, then average
train, test = df[:-60], df[-60:]
X = ["lag1", "lag7", "mean7"]
m = LinearRegression().fit(train[X], train["y"])
print("\nmean absolute error over the last 60 days")
print("like yesterday:       ", round(mean_absolute_error(test["y"], test["lag1"]), 2))
print("like a week ago:      ", round(mean_absolute_error(test["y"], test["lag7"]), 2))
print("model with lags:      ", round(mean_absolute_error(test["y"], m.predict(test[X])), 2), "  weights", dict(zip(X, m.coef_.round(2).tolist())))
# --- checks
assert level == 13
