import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
df = pd.DataFrame({"age": rng.uniform(18, 60, 400), "income": rng.normal(40, 12, 400),
                   "city": rng.choice(["Chennai", "Erode", "Salem"], 400)})
y = (df.age / 20 + df.income / 20 + df.city.map({"Chennai": 1.5, "Erode": 0, "Salem": -1}) + rng.normal(0, 0.8, 400) > 4).astype(int)
df.loc[rng.random(400) < 0.1, "age"] = np.nan                         # 10% of the ages are missing

prepare = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(), StandardScaler()), ["age", "income"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])])
pipe = make_pipeline(prepare, LogisticRegression())
print("cross-validated accuracy:", cross_val_score(pipe, df, y, cv=5).mean().round(3))

pipe.fit(df, y)
print("columns after preparing:", pipe[:-1].get_feature_names_out().tolist())
print("a person with a missing age from an unknown city:", pipe.predict(pd.DataFrame({"age": [np.nan], "income": [70], "city": ["Madurai"]})))

search = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1, 10],
                             "columntransformer__num__simpleimputer__strategy": ["mean", "median"]}, cv=5).fit(df, y)
print("best settings:", {k.split("__")[-1]: v for k, v in search.best_params_.items()}, "score", search.best_score_.round(3))
# --- checks
a = np.array([20, 30, 40.]); assert round(a.std(), 2) == 8.16 and round(10 / a.std(), 2) == 1.22
