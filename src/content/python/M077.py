import numpy as np

def precision(recs, rel, k): return len(set(recs[:k]) & rel) / k
def recall(recs, rel, k): return len(set(recs[:k]) & rel) / len(rel)
def ndcg(recs, rel, k):
    dcg = sum(1 / np.log2(i + 2) for i, r in enumerate(recs[:k]) if r in rel)      # i starts at 0
    return dcg / sum(1 / np.log2(i + 2) for i in range(min(k, len(rel))))

rel = {"A", "D", "F"}
for recs in [list("ABCDE"), list("ADBCE")]:
    print("".join(recs), f"P@5 {precision(recs, rel, 5):.2f}  R@5 {recall(recs, rel, 5):.3f}  NDCG@5 {ndcg(recs, rel, 5):.3f}")

rng = np.random.default_rng(0)
U, I, K = 300, 100, 10
taste, item = rng.normal(size=(U, 4)), rng.normal(size=(I, 4))
fame = rng.normal(0, 1.2, I)
like = rng.random((U, I)) < 1 / (1 + np.exp(-(taste @ item.T + fame - 2.5)))        # who likes what
seen = rng.random((U, I)) < 0.5                                                     # half is known, half is tested
popular = (like & seen).sum(axis=0)
guess = taste @ item.T + fame + rng.normal(0, 1, (U, I))                            # a good but imperfect personal model
print("\nrecommender   P@10   R@10   NDCG@10  coverage")
for name, score in {"most popular": np.tile(popular, (U, 1)), "personal": guess}.items():
    rows, shown = [], set()
    for u in range(U):
        recs = [i for i in np.argsort(-score[u], kind="stable") if not seen[u, i]][:K]    # never recommend known items
        rel_u = set(np.flatnonzero(like[u] & ~seen[u]))
        shown |= set(recs)
        if rel_u: rows.append((precision(recs, rel_u, K), recall(recs, rel_u, K), ndcg(recs, rel_u, K)))
    print(f"{name:<12}  " + "  ".join(f"{v:.3f}" for v in np.mean(rows, axis=0)) + f"    {len(shown) / I:.0%}")
# --- checks
assert round(ndcg(list("ABCDE"), rel, 5), 3) == .671 and round(ndcg(list("ADBCE"), rel, 5), 3) == .765
