"""Price-war threshold beta_pun over the full set of reachable punishment states (Lemma 5), the exact condition
beta <= min{beta*, beta_pun} checked against the independent automaton verifier, and Observation 1
(beta_pun >= beta* whenever Assumption R holds)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from ldc.model import Game
from ldc.thresholds import beta_star, beta_pun, exact_threshold, spe_threshold, prims, CALIBRATIONS
QUICK = os.environ.get('LDC_QUICK', '0') == '1'
tot = bind = reg = reg_ok = 0; mx = 0.0; nchk = 0; binding = []
for mu, a in (CALIBRATIONS[:2] if QUICK else CALIBRATIONS):
    G = Game(a=a, mu=mu); q, base, lam = prims(G)
    for dl in (0.8, 0.9, 0.95, 0.99):
        for L in range(1, 5):
            for k in range(1, 2 * L + 2):
                bs, bp = beta_star(G, L, k, dl), beta_pun(G, L, k, dl); ex = min(bs, bp); tot += 1
                if bp < bs: bind += 1; binding.append((mu, a, dl, L, k, round(float(bs), 3), round(float(bp), 3)))
                R = G.P[0] >= G.c0 + bs * abs(lam['HL'])                 # Assumption R at beta*
                reg += R; reg_ok += R and bp >= bs
                if L <= 3 and k <= 6 and (not QUICK or nchk < 20):
                    sp = spe_threshold(G, L, k, dl); mx = max(mx, abs(sp - ex)); nchk += 1
        print(f"mu={mu} a={a} done", flush=True)
print(f"cells (k = 1..2L+1, L = 1..4): {tot}; price-war constraint binds first: {bind}")
print(f"cells satisfying Assumption R: {reg}; beta_pun >= beta* in {reg_ok}/{reg}")
print(f"automaton verifier vs min(beta*, beta_pun) on {nchk} cells (L <= 3, k <= 6): max |diff| = {mx:.2e}")
for c in binding: print("  binding:", c)
