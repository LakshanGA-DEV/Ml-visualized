import numpy as np

rng = np.random.default_rng(0)
p = 1 / (1 + np.exp(-(rng.normal(-1.6, 1.4, 5000))))    # predicted risk of failing
y = rng.random(5000) < p                                # what really happened
MISS, NEEDLESS = 10, 1

def cost(threshold):                       # average cost per 100 students
    call = p >= threshold
    return 100 * np.mean(MISS * (y & ~call) + NEEDLESS * (~y & call))

best = NEEDLESS / (NEEDLESS + MISS)
print(f"students who fail: {y.mean():.1%}")
print(f"call nobody:            cost {cost(1.1):6.1f}   accuracy {np.mean(~y):.1%}")
print(f"threshold 0.50:         cost {cost(0.5):6.1f}   accuracy {np.mean((p >= .5) == y):.1%}")
print(f"threshold {best:.2f} (rule): cost {cost(best):6.1f}   accuracy {np.mean((p >= best) == y):.1%}")
# --- checks
assert cost(best) < cost(.5) < cost(1.1) and min(range(1, 100), key=lambda t: cost(t / 100)) in range(5, 15)
