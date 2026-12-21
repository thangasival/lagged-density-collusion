"""sigma_L on the product-automaton state (public phase, last B action profiles): exploration-adjusted best-response
margins and thresholds. This is the state used by the learner src/dqaut.c."""
import numpy as np
from scipy.optimize import brentq


def _tables(G, L, B, k, b):
    NB = 4 ** B; NS = (L + 1) * NB; P = [float(p) for p in G.P]; qHH = float(G.dbar)
    swp = lambda p: ((p & 1) << 1) | (p >> 1)
    def sws(s):
        bb = s % NB; return (s // NB) * NB + sum(swp((bb // 4 ** i) % 4) * 4 ** i for i in range(B))
    def nxt(s, a1, a2):
        ph, bb = divmod(s, NB); pres = 1 if ph == 0 else 0
        ph2 = L if (a1 != pres or a2 != pres) else max(ph - 1, 0)
        return ph2 * NB + (bb * 4 + 2 * a1 + a2) % NB
    R = np.zeros((NS, 2, 2)); N = np.zeros((NS, 2, 2), int)
    for s in range(NS):
        for i in (0, 1):
            for j in (0, 1):
                q = G.d(P[i], P[j]); qr = q
                if k: z = ((s % NB) // 4 ** (k - 1)) % 4; qr = G.d(P[z >> 1], P[z & 1])
                R[s, i, j] = q * (P[i] - (G.c0 - b * np.log(qr / qHH))); N[s, i, j] = nxt(s, i, j)
    sig = np.array([1 if s // NB == 0 else 0 for s in range(NS)])
    SW = np.array([sws(s) for s in range(NS)])
    return R, N, sig, SW


def sigma_margin(G, L, B, k, b, dl=0.95, eps=0.05):
    """Smallest advantage of sigma_L's action over the other action, over all reachable states, against sigma_L played eps-greedily."""
    R, N, sig, SW = _tables(G, L, B, k, b); NS = len(sig)
    pr = np.zeros((NS, 2)); a = sig[SW]; pr[np.arange(NS), a] = 1 - eps / 2; pr[np.arange(NS), 1 - a] = eps / 2
    V = np.zeros(NS)
    for _ in range(100000):
        Q = (pr[:, None, :] * (R + dl * V[N])).sum(2); Vn = Q.max(1)
        if abs(Vn - V).max() < 1e-13: break
        V = Vn
    M = Q[np.arange(NS), sig] - Q[np.arange(NS), 1 - sig]
    return M[reachable(N, B)].min()


def reachable(N, B):
    """States reachable from (phase 0, all (H,H)) under arbitrary action profiles (the theory's history set)."""
    start = 4 ** B - 1; seen = {start}; stack = [start]
    while stack:
        s = stack.pop()
        for t in N[s].ravel():
            if t not in seen: seen.add(int(t)); stack.append(int(t))
    return np.array(sorted(seen))


def sigma_threshold(G, L, B, k, dl=0.95, eps=0.05):
    if sigma_margin(G, L, B, k, 1e-6, dl, eps) < 0: return float('nan')
    hi = 0.05
    while sigma_margin(G, L, B, k, hi, dl, eps) > 0 and hi < 5: hi *= 1.5
    return brentq(lambda b: sigma_margin(G, L, B, k, b, dl, eps), 1e-6, hi, xtol=1e-6)
