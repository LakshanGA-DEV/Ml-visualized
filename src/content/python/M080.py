import numpy as np

def update(L, right, T=0.2, S=0.1, G=0.2):
    known, unknown = (L * (1 - S), (1 - L) * G) if right else (L * S, (1 - L) * (1 - G))
    after = known / (known + unknown)                 # Bayes' rule
    return after + (1 - after) * T                    # a chance to learn from this exercise

L = 0.4
for i, right in enumerate([1, 0, 1, 1, 1, 1], 1):
    p = L * 0.9 + (1 - L) * 0.2
    L = update(L, right)
    print(f"answer {i}: expected right {p:.2f}, was {'right' if right else 'wrong'} -> P(known) = {L:.3f}{'  mastered' if L > .95 else ''}")

rng = np.random.default_rng(0)                         # is the estimate honest? 2,000 simulated pupils
est, real = [], []
for _ in range(2000):
    knows, L = rng.random() < 0.4, 0.4
    for _ in range(8):
        right = rng.random() < (0.9 if knows else 0.2)
        L = update(L, right)
        knows = knows or rng.random() < 0.2
        est.append(L); real.append(knows)
est, real = np.array(est), np.array(real)
print("\nestimate      share who really know it")
for a, b in [(0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1)]:
    k = (est >= a) & (est < b)
    if k.any(): print(f"{a:.2f} to {b:.2f}  {real[k].mean():.2f}   (average estimate {est[k].mean():.2f})")
# --- checks
assert np.isclose(update(.4, 1), .8) and round(update(.4, 0), 3) == .262
