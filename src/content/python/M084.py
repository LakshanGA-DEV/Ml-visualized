import numpy as np
from sklearn.linear_model import LinearRegression

def conformal_q(errors, cover):
    e = np.sort(errors)
    return e[int(np.ceil((len(e) + 1) * cover - 1e-9)) - 1]
errors = [1, 2, 2, 3, 4, 5, 6, 8, 12]
print("90%: +-", conformal_q(errors, 0.9), "  80%: +-", conformal_q(errors, 0.8))

rng = np.random.default_rng(0)
def data(n):
    x = rng.uniform(0, 10, n)
    return x.reshape(-1, 1), 3 * x + 5 + rng.normal(0, 4, n)
X, y = data(200)
C, c = data(200)                                             # calibration data
N, new = data(20000)                                         # new cases

m = LinearRegression().fit(X, y)
q = conformal_q(abs(c - m.predict(C)), 0.9)
print(f"\nconformal interval:          width {2 * q:5.1f}   contains {np.mean(abs(new - m.predict(N)) <= q):.1%} of new cases")

rows = [rng.integers(0, 200, 200) for _ in range(300)]
boot = [LinearRegression().fit(X[i], y[i]) for i in rows]
lo, hi = np.percentile([b.predict(N) for b in boot], [5, 95], axis=0)
print(f"bootstrap interval (line):   width {np.mean(hi - lo):5.1f}   contains {np.mean((new >= lo) & (new <= hi)):.1%} of new cases")

print("\nspread of the 300 models (standard deviation)")
for x in [5, 10, 30]:
    print(f"  at x = {x:>2}: {np.std([b.predict([[x]])[0] for b in boot]):.2f}" + ("   (far outside the data)" if x == 30 else ""))
# --- checks
assert conformal_q(errors, .9) == 12 and conformal_q(errors, .8) == 8
