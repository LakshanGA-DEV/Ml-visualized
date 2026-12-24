import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

city = [["Chennai"], ["Salem"], ["Erode"], ["Chennai"]]
hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(city)
print("columns:", hot.categories_[0])
print(hot.transform(city).astype(int))
print("unseen city Madurai ->", hot.transform([["Madurai"]])[0].astype(int))

size = OrdinalEncoder(categories=[["low", "medium", "high"]])
print("ordered:", size.fit_transform([["low"], ["high"], ["medium"]]).ravel())

df = pd.DataFrame({"city": [c[0] for c in city], "y": [1, 1, 0, 0]})
g, m = df.groupby("city")["y"].agg(["mean", "count"]), 2
g["smoothed"] = (g["count"] * g["mean"] + m * df["y"].mean()) / (g["count"] + m)
print(g.round(3).to_string())
# --- checks
assert abs(g.loc["Salem", "smoothed"] - 2 / 3) < 1e-9 and g.loc["Chennai", "mean"] == .5
