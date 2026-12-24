import numpy as np

p, q = np.array([1.2, 0.8]), np.array([1.5, 0.5])
e = 4 - p @ q
p2, q2 = p + 0.1 * e * q, q + 0.1 * e * p                              # both use the old values
print(f"one step: error {e:.2f}, new factors {p2.round(3)} {q2.round(3)}, new prediction {p2 @ q2:.2f}")

rng = np.random.default_rng(0)
U, I = 120, 60
R = 3 + rng.normal(size=(U, 2)) @ rng.normal(size=(2, I)) * 0.9 + rng.normal(0, 0.3, (U, 1)) + rng.normal(0, 0.3, (U, I))
known = np.argwhere(rng.random((U, I)) < 0.3)                          # only 30% of the cells are filled
rng.shuffle(known)
cut = int(0.7 * len(known))
train, test = known[:cut], known[cut:]

def run(k, lam=0.05, lr=0.02, epochs=60):
    mu = np.mean([R[u, i] for u, i in train])
    bu, bi, P, Q = np.zeros(U), np.zeros(I), rng.normal(0, 0.1, (U, k)), rng.normal(0, 0.1, (I, k))
    for _ in range(epochs):
        for u, i in rng.permutation(train):
            e = R[u, i] - (mu + bu[u] + bi[i] + P[u] @ Q[i])
            bu[u] += lr * (e - lam * bu[u]); bi[i] += lr * (e - lam * bi[i])
            P[u], Q[i] = P[u] + lr * (e * Q[i] - lam * P[u]), Q[i] + lr * (e * P[u] - lam * Q[i])
    rmse = lambda cells: np.sqrt(np.mean([(R[u, i] - mu - bu[u] - bi[i] - P[u] @ Q[i]) ** 2 for u, i in cells]))
    return rmse(train), rmse(test)

print("\nfactors  RMSE known  RMSE hidden")
for k in [0, 1, 2, 10]:
    a, b = run(k)
    print(f"{k:>7}  {a:10.3f}  {b:11.3f}" + ("   (averages only)" if k == 0 else ""))
# --- checks
assert np.allclose(p2, [1.47, .89]) and np.allclose(q2, [1.716, .644]) and round(p2 @ q2, 2) == 3.10
