import numpy as np
import pandas as pd

df = pd.DataFrame({
    "age":    [19, 20, 19, 21, 22, 20, 200, 21, 20, 20],       # 200 is impossible
    "hours":  [2, 5, 1, 6, 7, 4, 3, np.nan, 4, 4],             # one value missing
    "marks":  [45, 72, 38, 80, 88, 65, 55, 60, 66, 66]})
df.loc[9] = df.loc[8]                                          # a repeated row

print("shape:", df.shape, "  repeated rows:", df.duplicated().sum())
print("\nshare missing:\n" + df.isna().mean().to_string())
print("\n" + df.describe().loc[["mean", "std", "min", "50%", "max"]].round(1).to_string())

clean = df.drop_duplicates().query("age < 100")
print("\ncorrelation of age and marks, before:", round(df["age"].corr(df["marks"]), 2),
      " after removing the bad row:", round(clean["age"].corr(clean["marks"]), 2))
# --- checks
v = np.array([20, 22, 25, 27, 30, 32, 250]); assert v.mean() == 58 and np.median(v) == 27 and round(v.std(ddof=1), 1) == 84.8
