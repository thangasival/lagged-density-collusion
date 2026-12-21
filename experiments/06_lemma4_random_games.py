"""Lemma 4: with unique best responses f1, f2, the best-response graph is weakly acyclic iff every cycle of
g = f1 o f2 is a fixed point. Checked against brute-force reachability on random asymmetric games."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import random
def weakly_acyclic(f1, f2, n1, n2):
    prof = [(p, q) for p in range(n1) for q in range(n2)]
    good = {(p, q) for p, q in prof if f1[q] == p and f2[p] == q}; changed = True
    while changed:
        changed = False
        for p, q in prof:
            if (p, q) not in good and ((f1[q], q) in good or (p, f2[p]) in good): good.add((p, q)); changed = True
    return len(good) == len(prof)
def criterion(f1, f2, n1):
    g = [f1[f2[p]] for p in range(n1)]
    for p in range(n1):
        seen = []; x = p
        while x not in seen: seen.append(x); x = g[x]
        if g[x] != x: return False          # orbit enters a cycle of length > 1
    return True
random.seed(2026); N = 30000; agree = wa = 0
for _ in range(N):
    n1, n2 = random.randint(2, 8), random.randint(2, 8)
    f1 = [random.randrange(n1) for _ in range(n2)]; f2 = [random.randrange(n2) for _ in range(n1)]
    a, b = weakly_acyclic(f1, f2, n1, n2), criterion(f1, f2, n1)
    agree += a == b; wa += a
print(f"random games: {N}; weakly acyclic: {wa}; criterion agrees with brute force: {agree}/{N}")
