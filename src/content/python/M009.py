import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({"hours": [2, 5, 1, 7, 4], "attendance": [65, 90, 50, 95, 80],
                   "sleep": [7, 6, 8, 7, 5], "marks": [48, 78, 35, 91, 66]})
X = df[["hours", "attendance", "sleep"]]     # features: a table
y = df["marks"]                              # label: one column
print("X.shape:", X.shape, " y.shape:", y.shape)
print("sample 1:", X.iloc[1].tolist(), " label:", y.iloc[1])

model = LinearRegression().fit(X.values, y)
one = X.iloc[1].values                       # shape (3,): too flat
try:
    model.predict(one)
except ValueError as e:
    print("error:", str(e).split("\n")[0].split(":")[0])
print("fixed:", model.predict(one.reshape(1, -1)).round(1), "from shape", one.reshape(1, -1).shape)
