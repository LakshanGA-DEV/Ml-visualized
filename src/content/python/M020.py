import numpy as np

marks = np.array([45, 50, 52, 55, 58, 60, 62, 65, 160])

q1, q3 = np.percentile(marks, [25, 75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Q1 {q1}, Q3 {q3}, IQR {iqr}, fences {low} to {high}")
print("flagged by the IQR rule:", marks[(marks < low) | (marks > high)])

z = (marks - marks.mean()) / marks.std(ddof=1)
print("largest z-score:", z.max().round(2), "-> the 3-sigma rule flags", (abs(z) > 3).sum(), "values")

clean = marks[marks <= high]
print(f"mean {marks.mean():.1f} -> {clean.mean():.1f},  median {np.median(marks)} -> {np.median(clean)}")
# --- checks
assert (q1, q3, low, high) == (52, 62, 37, 77) and round(8 / 3, 2) == 2.67
