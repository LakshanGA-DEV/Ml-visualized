import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

months = np.arange(1, 13)
for gap in [0, 1]:
    print(f"gap = {gap}")
    for tr, te in TimeSeriesSplit(n_splits=3, gap=gap).split(months):
        print(f"  train {months[tr].tolist()}  test {months[te].tolist()}")

rng = np.random.default_rng(0)
day = np.arange(600).reshape(-1, 1)
price = 100 + np.cumsum(rng.normal(0.05, 1, 600))                          # a random walk with a slight trend
m = RandomForestRegressor(100, random_state=0)
wrong = cross_val_score(m, day, price, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_absolute_error")
right = cross_val_score(m, day, price, cv=TimeSeriesSplit(5), scoring="neg_mean_absolute_error")
print("\nmean absolute error, shuffled folds:  ", -wrong.mean().round(2))
print("mean absolute error, past -> future:  ", -right.mean().round(2), "  per fold", (-right).round(1))
