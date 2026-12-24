import numpy as np
from sklearn.linear_model import LogisticRegression

print("group  selection  recall  precision")
for g, n, good, approved, both in [("A", 100, 60, 58, 54), ("B", 100, 40, 26, 24)]:
    print(f"{g:<5}  {approved / n:9.2f}  {both / good:6.2f}  {both / approved:9.2f}")
print("ratio of selection rates:", round(0.26 / 0.58, 2))

rng = np.random.default_rng(0)
n = 20000
B = rng.random(n) < 0.3                                             # 30% belong to group B
ability = rng.normal(size=n)
y = (ability + rng.normal(0, 0.5, n) > 0).astype(int)               # the same rule for everyone
score = ability + rng.normal(0, 0.5, n) - 0.8 * B                   # but B's score is recorded too low
p = LogisticRegression().fit(score[:, None], y).predict_proba(score[:, None])[:, 1]      # the model never sees the group

def report(name, yes):
    recall = [yes[(y == 1) & g].mean() for g in (~B, B)]
    print(f"{name:<22} recall A {recall[0]:.2f}  B {recall[1]:.2f}   accuracy A {np.mean(yes[~B] == y[~B]):.3f}  B {np.mean(yes[B] == y[B]):.3f}")
print()
report("one threshold 0.50", p >= 0.5)
target = (p >= 0.5)[(y == 1) & ~B].mean()
tB = np.quantile(p[(y == 1) & B], 1 - target)                       # the threshold that gives B the same recall
report(f"B uses {tB:.2f} instead", np.where(B, p >= tB, p >= 0.5))
# --- checks
assert round(.26 / .58, 2) == .45 and round(54 / 58, 2) == .93 and round(24 / 26, 2) == .92
