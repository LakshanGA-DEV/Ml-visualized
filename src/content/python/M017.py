import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer

train = np.array([[2, 45], [3, 52], [np.nan, 55], [4, 58], [21, 60]])   # hours, marks
test = np.array([[np.nan, 50]])

for strategy in ["mean", "median"]:
    imp = SimpleImputer(strategy=strategy).fit(train)
    print(f"{strategy:<6} learned {imp.statistics_}  -> gap filled with {imp.transform(train)[2, 0]}")

knn = KNNImputer(n_neighbors=2).fit(train)
print("2 nearest rows      -> gap filled with", knn.transform(train)[2, 0])

imp = SimpleImputer(strategy="median", add_indicator=True).fit(train)
print("test row after imputing (last column marks the gap):", imp.transform(test)[0])
print("complete rows with 10 columns, 5% missing each:", round(0.95 ** 10, 3))
# --- checks
assert SimpleImputer().fit(train).statistics_[0] == 7.5 and knn.transform(train)[2, 0] == 3.5
