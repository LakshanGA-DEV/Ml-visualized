import warnings
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
warnings.filterwarnings("ignore")

score = lambda x: 0.6 + 0.25 * np.exp(-(x - 7.3) ** 2 / 0.6) + 0.18 * np.exp(-(x - 2.5) ** 2 / 2)    # unknown to the search
grid = np.linspace(0, 10, 401).reshape(-1, 1)

def bayes(seed, trials=12, kappa=2.0, show=False):
    X = np.random.default_rng(seed).uniform(0, 10, (3, 1))               # three random starts
    for t in range(3, trials):
        gp = GaussianProcessRegressor(RBF(0.8, "fixed"), alpha=1e-6, normalize_y=True).fit(X, score(X[:, 0]))
        mu, sd = gp.predict(grid, return_std=True)
        nxt = grid[np.argmax(mu + kappa * sd)]
        if show: print(f"trial {t + 1:>2}: try x = {nxt[0]:.2f}  score {score(nxt[0]):.3f}")
        X = np.vstack([X, nxt])
    return score(X[:, 0]).max()

print(f"best possible: {score(grid[:, 0]).max():.3f} at x = {grid[np.argmax(score(grid[:, 0])), 0]:.2f}")
bayes(1, show=True)
print(f"another start (seed 0) stays on the lower hill: {bayes(0):.3f}")
b = [bayes(s) for s in range(30)]
r = [score(np.random.default_rng(s).uniform(0, 10, 12)).max() for s in range(30)]
print(f"average best of 12 trials: Bayesian {np.mean(b):.3f}, random {np.mean(r):.3f}")
