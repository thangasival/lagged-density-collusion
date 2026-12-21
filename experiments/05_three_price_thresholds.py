"""Table 4: three-price grid {pN, pMid, pM}; collude at pM, punish at price pp for L periods; lag k.
Revision 2: one-shot deviations to ANY price are checked at EVERY state of the reachable product automaton
(phase x last-k price profiles, all 9 profiles allowed), by value iteration."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.optimize import brentq
from ldc.model import Game
G = Game(); pN, pM = G.P; PR = [pN, (pN + pM) / 2, pM]; d = G.d; c0 = G.c0; qHH = d(pM, pM)
def automaton(L, k, pp):
    def step(s, a1, a2):
        ph, buf = s; pres = 2 if ph == 0 else pp
        ph2 = L if (a1 != pres or a2 != pres) else max(ph - 1, 0)
        return (ph2, (buf + ((a1, a2),))[1:] if k else ())
    start = (0, tuple([(2, 2)] * k)); idx = {start: 0}; S = [start]; i = 0
    while i < len(S):
        for a1 in range(3):
            for a2 in range(3):
                t = step(S[i], a1, a2)
                if t not in idx: idx[t] = len(S); S.append(t)
        i += 1
    n = len(S); nxt = np.zeros((n, 3), int); base = np.zeros((n, 3)); qv = np.zeros((n, 3)); lv = np.zeros((n, 3)); fol = np.zeros(n, int)
    for i, (ph, buf) in enumerate(S):
        pres = 2 if ph == 0 else pp; fol[i] = pres
        for a1 in range(3):
            q = d(PR[a1], PR[pres]); ref = d(PR[buf[0][0]], PR[buf[0][1]]) if k else q
            base[i, a1] = q * (PR[a1] - c0); qv[i, a1] = q; lv[i, a1] = np.log(ref / qHH); nxt[i, a1] = idx[step((ph, buf), a1, pres)]
    return n, nxt, base, qv, lv, fol
def margin(aut, dl, b):
    n, nxt, base, qv, lv, fol = aut; r = base + b * qv * lv; ii = np.arange(n); V = np.zeros(n)
    for _ in range(200000):
        Vn = r[ii, fol] + dl * V[nxt[ii, fol]]
        if np.abs(Vn - V).max() < 1e-13: V = Vn; break
        V = Vn
    m = np.inf
    for a in range(3):
        mask = fol != a
        m = min(m, (V[mask] - (r[mask, a] + dl * V[nxt[mask, a]])).min())
    return m
def thr(L, k, pp, dl=0.95):
    aut = automaton(L, k, pp)
    if margin(aut, dl, 1e-7) < 0: return float('nan')
    hi = 0.05
    while margin(aut, dl, hi) > 0 and hi < 10: hi *= 1.5
    return brentq(lambda b: margin(aut, dl, b), 1e-7, hi, xtol=1e-7)
print("punish price | L | k=0     k=1     k=2     k=3")
for pp, name in ((0, 'pN (Nash)'), (1, 'pMid')):
    for L in (1, 2, 3):
        print(f"{name:12s} | {L} | " + "  ".join(f"{thr(L, k, pp):.4f}" for k in range(4)), flush=True)
