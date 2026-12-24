import numpy as np

rng = np.random.default_rng(1)
true = [0.3, 0.5, 0.7]              # hidden chance of winning on each machine
value, count = np.zeros(3), np.zeros(3)
eps, total = 0.1, 0

for step in range(2000):
    if rng.random() < eps:
        a = rng.integers(3)         # explore: any machine
    else:
        a = int(np.argmax(value))   # exploit: the best one so far
    r = 1 if rng.random() < true[a] else 0
    count[a] += 1
    value[a] += (r - value[a]) / count[a]    # running average
    total += r

print("estimated win rates:", value.round(2))
print("times each machine was used:", count.astype(int))
print("average reward:", total / 2000, "(always guessing at random would give 0.5)")
# --- checks
assert abs(-1 + .9 * 10 - 8) < 1e-9 and abs(-1 + .9 * 8 - 6.2) < 1e-9 and np.argmax(count) == 2
