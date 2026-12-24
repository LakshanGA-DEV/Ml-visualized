import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

seen = {}
for i, (city, y) in enumerate([("Erode", 1), ("Salem", 0), ("Erode", 1), ("Erode", 0)], 1):
    total, count = seen.get(city, (0, 0))
    print(f"row {i} {city}: {(total + 0.5 * 1) / (count + 1):.2f}")       # prior 0.5 with weight 1
    seen[city] = (total + y, count + 1)

rng = np.random.default_rng(0)
n = 6000
shop = rng.integers(0, 200, n)                                             # a category with 200 values
effect = rng.normal(0, 1.2, 200)
x = rng.normal(size=(n, 3))
y = (rng.random(n) < 1 / (1 + np.exp(-(effect[shop] + x[:, 0] - 0.5 * x[:, 1] ** 2)))).astype(int)
df = pd.DataFrame(x, columns=["a", "b", "c"]).assign(shop=pd.Categorical([f"s{i}" for i in shop]))
A, B, a, b = train_test_split(df, y, test_size=0.3, random_state=0)

auc = lambda m, cols: roc_auc_score(b, m.predict_proba(B[cols])[:, 1])
num, full = ["a", "b", "c"], ["a", "b", "c", "shop"]
lgb = lambda: LGBMClassifier(n_estimators=150, learning_rate=0.05, verbose=-1, random_state=0)
cat = CatBoostClassifier(iterations=400, learning_rate=0.05, verbose=0, random_seed=0, allow_writing_files=False)
print("\nAUC on new rows")
print("LightGBM without the shop:", round(auc(lgb().fit(A[num], a), num), 3))
print("LightGBM with the shop:   ", round(auc(lgb().fit(A, a), full), 3))
print("CatBoost with the shop:   ", round(auc(cat.fit(A.astype({'shop': str}), a, cat_features=["shop"]), full), 3))
