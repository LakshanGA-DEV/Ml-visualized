import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

A = np.array([[2.0, 2], [1, 1]])
U, s, Vt = np.linalg.svd(A)
print("singular values:", s.round(3), " |u1|:", np.abs(U[:, 0]).round(3), " |v1|:", np.abs(Vt[0]).round(3))

digits = load_digits()
img = digits.images[3]                                              # an 8 x 8 picture of a 3
U, s, Vt = np.linalg.svd(img, full_matrices=False)
print("\nlayers  numbers stored  squared error  by formula")
for k in [1, 2, 3, 5, 8]:
    rebuilt = U[:, :k] * s[:k] @ Vt[:k]
    print(f"{k:>6}  {k * (8 + 8 + 1):>14}  {np.sum((img - rebuilt) ** 2):13.1f}  {np.sum(s[k:] ** 2):10.1f}")

show = lambda M: "\n".join("".join(" .:-=+*#%@"[int(np.clip(v / 16 * 9, 0, 9))] * 2 for v in row) for row in M)
print("\noriginal\n" + show(img) + "\n\nfrom 3 layers\n" + show(U[:, :3] * s[:3] @ Vt[:3]))

X = digits.data - digits.data.mean(axis=0)
print("\nPCA variances:   ", PCA(3).fit(digits.data).explained_variance_.round(1))
print("from the SVD:    ", (np.linalg.svd(X, compute_uv=False)[:3] ** 2 / (len(X) - 1)).round(1))
# --- checks
assert 50 * 2001 == 100050 and np.isclose(np.sqrt(10), 3.162, atol=1e-3)
