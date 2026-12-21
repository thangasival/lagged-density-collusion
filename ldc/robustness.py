"""Exact sigma_L thresholds under alternative cost specifications, from the automaton checker (no closed forms).
spec 'log-HH'  : c = c0 - beta ln(q_ref / q_HH)                 (baseline, the paper's model)
spec 'log-LL'  : c = c0 - beta ln(q_ref / q_LL)                 (normalized at the competitive volume)
spec 'linear'  : c = c0 - beta (q_ref - q_HH) / q_HH            (linear density economies)
spec 'regrid'  : baseline cost, but the low price is re-solved for each beta as the symmetric static Nash price at the
                 war-phase cost c0 - beta ln(q_LL / q_HH) (fixed point); the high price stays the joint-profit price."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from .thresholds import reachable


def _prices(G, spec, b):
    pL, pH = (float(p) for p in G.P)
    if spec != 'regrid' or b == 0: return pL, pH
    qHH = G.d(pH, pH)
    for _ in range(200):
        c = G.c0 - b * np.log(G.d(pL, pL) / qHH)
        br = lambda p2: minimize_scalar(lambda p: -G.d(p, p2) * (p - c), bounds=(c, c + 5), method='bounded', options={'xatol': 1e-12}).x
        pn = pL
        for _ in range(100): pn = br(pn)
        if abs(pn - pL) < 1e-10: break
        pL = pn
    return pL, pH


def _cost(G, spec, b, qref, qHH, qLL):
    if spec in ('log-HH', 'regrid'): return G.c0 - b * np.log(qref / qHH)
    if spec == 'log-LL': return G.c0 - b * np.log(qref / qLL)
    if spec == 'linear': return G.c0 - b * (qref - qHH) / qHH
    raise ValueError(spec)


def margin(G, L, k, dl, b, spec, states=None):
    P = _prices(G, spec, b); d = G.d; qHH = d(P[1], P[1]); qLL = d(P[0], P[0])
    states, step = states if states is not None else reachable(L, k)
    idx = {s: i for i, s in enumerate(states)}; n = len(states)
    nxt = np.zeros((n, 2), int); r = np.zeros((n, 2))
    for i, (ph, buf) in enumerate(states):
        pres = 1 if ph == 0 else 0
        for c, a1 in enumerate((pres, 1 - pres)):
            q = d(P[a1], P[pres]); ref = d(P[buf[0][0]], P[buf[0][1]]) if k else q
            r[i, c] = q * (P[a1] - _cost(G, spec, b, ref, qHH, qLL)); nxt[i, c] = idx[step((ph, buf), a1, pres)]
    V = np.zeros(n)
    for _ in range(200000):
        Vn = r[:, 0] + dl * V[nxt[:, 0]]
        if np.abs(Vn - V).max() < 1e-13: V = Vn; break
        V = Vn
    return (V - (r[:, 1] + dl * V[nxt[:, 1]])).min()


def threshold(G, L, k, dl, spec):
    st = reachable(L, k)
    f = lambda b: margin(G, L, k, dl, b, spec, st)
    if f(1e-7) < 0: return float('nan')
    hi = 0.05
    while f(hi) > 0 and hi < 20: hi *= 1.5
    return brentq(f, 1e-7, hi, xtol=1e-7)
