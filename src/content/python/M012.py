import numpy as np

rng = np.random.default_rng(0)
f = lambda x: 2 * np.sin(x) + 0.3 * x          # the truth, known only in a simulation
x = np.linspace(0, 6, 20)
sigma = 0.7

print("degree  bias^2  variance   sum + noise")
for degree in [0, 1, 3, 5, 9]:
    P = []
    for _ in range(300):                        # 300 different training sets
        y = f(x) + rng.normal(0, sigma, len(x))
        coef = np.polynomial.Polynomial.fit(x, y, degree)
        P.append(coef(x))
    P = np.array(P)
    bias2 = np.mean((P.mean(axis=0) - f(x)) ** 2)
    variance = np.mean(P.var(axis=0))
    print(f"{degree:>6}  {bias2:6.3f}  {variance:8.3f}   {bias2 + variance + sigma**2:.3f}")
# --- checks
for v, b, s in (([6, 7, 6, 7], 12.25, .25), ([5, 15, 8, 12], 0, 14.5), ([9, 10, 10, 11], 0, .5)):
    assert np.isclose((np.mean(v) - 10) ** 2, b) and np.isclose(np.var(v), s)
