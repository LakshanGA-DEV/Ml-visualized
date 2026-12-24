import numpy as np

q = 2 + 0.5 * (1 + 0.9 * 4 - 2)
print("one update by hand:", round(q, 2))

N, GOAL = 6, 5                                               # squares 0..5, the goal pays 1
def step(s, a):                                              # a: 0 = left, 1 = right; the agent does not know this rule
    s2 = min(max(s + (1 if a else -1), 0), GOAL)
    return s2, float(s2 == GOAL), s2 == GOAL

def learn(eps, episodes=500, alpha=0.3, gamma=0.9, seed=0):
    rng, Q = np.random.default_rng(seed), np.zeros((N, 2))
    for _ in range(episodes):
        s = 0
        for _ in range(100):
            a = rng.integers(2) if rng.random() < eps else int(Q[s].argmax())
            s2, r, done = step(s, a)
            Q[s, a] += alpha * (r + gamma * Q[s2].max() * (not done) - Q[s, a])
            s = s2
            if done: break
    return Q

Q = learn(eps=0.3)
print("\nsquare  Q(left)  Q(right)  exact best value")
for s in range(GOAL):
    print(f"{s:>6}  {Q[s, 0]:7.3f}  {Q[s, 1]:8.3f}  {0.9 ** (GOAL - s - 1):.3f}")
print("policy:", "".join("<>"[int(a)] for a in Q[:GOAL].argmax(axis=1)))
print("without exploration the agent never leaves the start:", learn(eps=0.0)[:GOAL].max() == 0)
# --- checks
assert round(q, 2) == 3.3 and np.allclose(Q[:5, 1], [.9 ** (4 - s) for s in range(5)], atol=.01)
