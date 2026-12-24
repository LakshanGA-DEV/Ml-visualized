import numpy as np

rng = np.random.default_rng(0)
HOURS = {"keen": 4.0, "casual": 1.5}
truth = 0.3 * 4.0 + 0.7 * 1.5

def ask(n, keen_share):                      # who we meet depends on where we stand
    keen = rng.random(n) < keen_share
    hours = np.where(keen, HOURS["keen"], HOURS["casual"]) + rng.normal(0, 0.8, n)
    return keen, hours

print("true average:", truth)
for n in [100, 1000, 100000]:
    _, fair = ask(n, 0.3)
    _, library = ask(n, 0.8)
    print(f"n = {n:>6}: random {fair.mean():.2f}   library {library.mean():.2f}")

keen, hours = ask(1000, 0.8)
fixed = 0.3 * hours[keen].mean() + 0.7 * hours[~keen].mean()
print("library, reweighted by the true shares:", round(fixed, 2))
# --- checks
assert abs(truth - 2.25) < 1e-9 and abs(.8 * 4 + .2 * 1.5 - 3.5) < 1e-9
