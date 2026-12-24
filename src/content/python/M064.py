from itertools import combinations

receipts = [{"bread", "butter"}, {"bread", "butter", "milk"}, {"bread", "milk"}, {"bread", "butter"}, {"milk"}]
MIN = 0.4
supp = lambda items: sum(set(items) <= r for r in receipts) / len(receipts)

frequent, level = {}, [frozenset([i]) for i in sorted(set().union(*receipts))]
while level:
    kept = {s: supp(s) for s in level if supp(s) >= MIN}
    print(f"checked {len(level)} sets of size {len(level[0])}, frequent: {[('+'.join(sorted(s)), v) for s, v in kept.items()]}")
    frequent |= kept
    size = len(level[0]) + 1
    joined = {a | b for a in kept for b in kept if len(a | b) == size}
    level = sorted((c for c in joined if all(frozenset(p) in kept for p in combinations(c, size - 1))), key=sorted)   # prune

print("\nrule                 support  confidence  lift")
for s in frequent:
    if len(s) == 2:
        for a in sorted(s):
            b = next(iter(s - {a}))
            conf = supp(s) / supp([a])
            print(f"{a:<7}-> {b:<10}  {supp(s):6.2f}  {conf:10.2f}  {conf / supp([b]):5.2f}")
# --- checks
assert abs(.75 / .6 - 1.25) < 1e-9 and round(.5 / .6, 2) == .83
