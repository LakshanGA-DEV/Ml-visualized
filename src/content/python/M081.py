import numpy as np

V = np.zeros(3)                                           # A, B, goal (terminal, stays 0)
for r in range(1, 4):
    V = np.array([0 + 0.9 * V[1], 1 + 0.9 * V[2], 0])
    print(f"round {r}: V(A) = {V[0]:.2f}, V(B) = {V[1]:.2f}")

states, actions = ["good", "worn", "broken"], ["gentle", "hard", "repair"]
P = np.array([[[.95, .05, 0], [0, .9, .1], [0, 0, 1]],     # gentle: P[action][state][next state]
              [[.60, .35, .05], [0, .5, .5], [0, 0, 1]],   # hard
              [[1, 0, 0], [1, 0, 0], [1, 0, 0]]])          # repair
R = np.array([[4, 2, 0], [7, 5, 0], [-2, -4, -12]])        # reward[action][state]

for gamma in [0.95, 0.3]:
    V, rounds = np.zeros(3), 0
    while True:
        Q = R + gamma * P @ V                              # value of each action in each state
        new, rounds = Q.max(axis=0), rounds + 1
        if np.abs(new - V).max() < 1e-8: break
        V = new
    print(f"\ngamma {gamma} ({rounds} rounds)")
    for s in range(3):
        print(f"  {states[s]:<7} value {V[s]:6.2f}  best action: {actions[Q[:, s].argmax()]}")
# --- checks
assert np.allclose(P.sum(axis=2), 1)
