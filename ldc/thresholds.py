"""Forgiveness thresholds for the L-period punishment strategy sigma_L with a k-period lagged density cost
c_t = c0 - beta * ln(q_{t-k} / q_HH).

Revision 2 (after review): histories are the buffers reachable after ARBITRARY finite deviation sequences by
either firm (product automaton phase x last-k action profiles, built by breadth-first search). The first
version used only histories left by a single deviation from steady cooperation; that set is incomplete for
k >= L+2 (cooperative constraint) and outside Assumption R (price-war constraint).

beta_star(G, L, k, dl)        closed form N_L / max_h D(h) over all reachable cooperative histories (Theorem 1, Lemma 3)
beta_star_enum(G, L, k, dl)   same quantity by explicit enumeration of the automaton (cross-check)
beta_pun(G, L, k, dl)         closed form min -A_j / B_j(h) over all reachable punishment states
exact_threshold(G, L, k, dl)  min{beta*, beta_pun}
spe_threshold(G, L, k, dl)    independent verifier: largest beta at which no one-shot deviation is profitable at
                              any reachable state (value iteration on the automaton; no closed form used)
"""
import itertools
import numpy as np
from .model import Game


def prims(G):
    """Volumes q_z, base payoffs (constant cost) and log-volume ratios lambda_z = ln(q_z / q_HH)."""
    pL, pH = G.P; d = G.d; c0 = G.c0
    q = {'HH': d(pH, pH), 'LH': d(pL, pH), 'HL': d(pH, pL), 'LL': d(pL, pL)}
    base = {z: q[z] * ((pL if z[0] == 'L' else pH) - c0) for z in q}
    lam = {z: np.log(q[z] / q['HH']) for z in q}
    return q, base, lam


def _NL(G, L, dl):
    q, base, lam = prims(G)
    return (base['HH'] - base['LL']) * sum(dl ** t for t in range(1, L + 1)) - (base['LH'] - base['HH'])


def _D(G, L, k, dl, h):
    """D(h) for a cooperative-state deviation; h[t] = lambda of own volume at time t-k (t = 0..k-1)."""
    q, base, lam = prims(G)
    qdev = lambda t: q['LH'] if t == 0 else (q['LL'] if t <= L else q['HH'])
    ldev = lambda t: lam['LH'] if t == 0 else (lam['LL'] if 1 <= t <= L else 0.0)
    tail = sum(dl ** t * qdev(t) * ldev(t - k) for t in range(k, k + L + 1))
    return sum(dl ** t * h[t] * (qdev(t) - q['HH']) for t in range(k)) + tail


def worst_history(G, L, k, j):
    """Lemma 3: the D-maximizing reachable buffer with j cooperative periods since the last war.
    Position s periods back: s <= j -> (H,H); j < s <= j+L -> clean war (L,L); s > j+L -> (L,H),
    i.e. own low price while the rival priced high (rival deviations during punishment)."""
    q, base, lam = prims(G); h = []
    for t in range(k):
        s = k - t
        h.append(0.0 if s <= j else (lam['LL'] if s <= j + L else lam['LH']))
    return h


def beta_star(G, L, k, dl):
    """beta*(L,k) = N_L / max_j D(worst_history(j)) (Theorem 1 with Lemma 3)."""
    Dmax = max(_D(G, L, k, dl, worst_history(G, L, k, j)) for j in range(0, k + 1))
    return _NL(G, L, dl) / Dmax


def beta_star_limit(G, L, dl):
    """lim_{k->inf} beta*(L,k): all coefficient-bearing positions hold lambda_LH and the tail vanishes."""
    q, base, lam = prims(G)
    return _NL(G, L, dl) / (lam['LH'] * ((q['LH'] - q['HH']) + (q['LL'] - q['HH']) * sum(dl ** t for t in range(1, L + 1))))


def beta_star_single_cycle(G, L, k, dl):
    """First-version formula (single-deviation histories only). Kept to document the correction."""
    q, base, lam = prims(G)
    N = _NL(G, L, dl); best = _D(G, L, k, dl, [0.0] * k)
    for role in ('LH', 'HL'):
        seq = [lam[role]] + [lam['LL']] * L + [0.0] * (k + 1)
        for pos in range(L + 1, L + 1 + k + 1):
            hist = [seq[pos - k + t] if 0 <= pos - k + t < len(seq) else 0.0 for t in range(k)]
            best = max(best, _D(G, L, k, dl, hist))
    return N / best


# ---------------------------------------------------------------- reachable product automaton
def _zone(a1, a2): return ('H' if a1 else 'L') + ('H' if a2 else 'L')


def reachable(L, k):
    """All (phase, buffer) states reachable from steady cooperation under arbitrary action profiles.
    buffer = last k action profiles (own, rival), oldest first; phase 0 = cooperate, j > 0 = j war periods left."""
    def step(s, a1, a2):
        ph, buf = s; pres = 1 if ph == 0 else 0
        ph2 = L if (a1 != pres or a2 != pres) else max(ph - 1, 0)
        return (ph2, (buf + ((a1, a2),))[1:] if k else ())
    start = (0, tuple([(1, 1)] * k)); seen = {start}; order = [start]; i = 0
    while i < len(order):
        for a1 in (0, 1):
            for a2 in (0, 1):
                t = step(order[i], a1, a2)
                if t not in seen: seen.add(t); order.append(t)
        i += 1
    return order, step


def beta_star_enum(G, L, k, dl):
    q, base, lam = prims(G); states, _ = reachable(L, k)
    Dmax = max(_D(G, L, k, dl, [lam[_zone(*p)] for p in buf]) for ph, buf in states if ph == 0)
    return _NL(G, L, dl) / Dmax


# ---------------------------------------------------------------- price-war threshold (exact)
def _vol(q, path, t): return q[path[t]] if t < len(path) else q['HH']
def _lamv(lam, path, s): return lam[path[s]] if 0 <= s < len(path) else 0.0


def delta_gain(G, L, k, dl, b, j, h, T=600):
    """Exact gain Delta_j(h) from cutting price with j punishment periods left and buffer h (lambda values).
    Delta is affine in b: Delta = A_j + b * B_j(h)."""
    q, base, lam = prims(G); pL, pH = G.P; c0 = G.c0
    dev = ['HL'] + ['LL'] * L; conf = ['LL'] * j; D = 0.0
    for t in range(T):
        qd, qc = _vol(q, dev, t), _vol(q, conf, t)
        pd = pH if (t < len(dev) and dev[t][0] == 'H') else (pL if t < len(dev) else pH)
        pc = pL if t < len(conf) else pH
        if t < k: ld = lc = h[t]
        else: ld, lc = _lamv(lam, dev, t - k), _lamv(lam, conf, t - k)
        D += dl ** t * (qd * (pd - c0 + b * ld) - qc * (pc - c0 + b * lc))
    return D


def pun_states(G, L, k):
    """All reachable punishment states (j, h) for player 1; h_t = lambda of own volume at time t-k."""
    q, base, lam = prims(G); states, _ = reachable(L, k)
    return {(ph, tuple(lam[_zone(*p)] for p in buf)) for ph, buf in states if ph > 0}


def worst_pun_history(G, L, k, dl, j):
    """Lemma 5: D-gain-maximizing reachable buffer in a war state with j periods left. The last L-j periods are
    conforming war periods (L,L); every older position is free and takes lambda_LH where its coefficient
    (q_dev - q_conf) is positive and lambda_HL where it is negative."""
    q, base, lam = prims(G); h = []
    qd = lambda t: q['HL'] if t == 0 else (q['LL'] if t <= L else q['HH'])
    qc = lambda t: q['LL'] if t < j else q['HH']
    for t in range(k):
        s = k - t
        if s <= L - j: h.append(lam['LL'])
        else:
            c = qd(t) - qc(t)
            h.append(lam['LH'] if c > 0 else (lam['HL'] if c < 0 else 0.0))
    return tuple(h)


def beta_pun(G, L, k, dl):
    """Closed form: min over j = 1..L of -A_j / B_j(h*_j) with h*_j from worst_pun_history (B > 0 only)."""
    best = np.inf
    for j in range(1, L + 1):
        h = worst_pun_history(G, L, k, dl, j)
        A = delta_gain(G, L, k, dl, 0.0, j, h); B = delta_gain(G, L, k, dl, 1.0, j, h) - A
        if B > 0: best = min(best, -A / B)
    return best


def beta_pun_enum(G, L, k, dl):
    """Same quantity by enumerating every reachable punishment state (cross-check; feasible for k <= 7)."""
    best = np.inf
    for j, h in pun_states(G, L, k):
        A = delta_gain(G, L, k, dl, 0.0, j, h); B = delta_gain(G, L, k, dl, 1.0, j, h) - A
        if B > 0: best = min(best, -A / B)
    return best


def trough_condition(G, L, dl):
    """Condition C: beta* strictly decreases on L+1 <= k <= 2L+1 iff
    (lambda_LH - lambda_LL)(q_LL - q_HH) > delta^L (1 - delta) q_HH Lambda,  Lambda = lambda_LH + lambda_LL sum_{s=1}^L delta^s."""
    q, base, lam = prims(G); Lam = lam['LH'] + lam['LL'] * sum(dl ** s for s in range(1, L + 1))
    return (lam['LH'] - lam['LL']) * (q['LL'] - q['HH']) > dl ** L * (1 - dl) * q['HH'] * Lam


def exact_threshold(G, L, k, dl):
    return min(beta_star(G, L, k, dl), beta_pun(G, L, k, dl))


# ---------------------------------------------------------------- independent verifier
def _automaton(G, L, k):
    pL, pH = G.P; P = (pL, pH); d = G.d; qHH = d(pH, pH)
    states, step = reachable(L, k); idx = {s: i for i, s in enumerate(states)}; n = len(states)
    nxt = np.zeros((n, 2), int); base = np.zeros((n, 2)); qv = np.zeros((n, 2)); lv = np.zeros((n, 2))
    for i, (ph, buf) in enumerate(states):
        pres = 1 if ph == 0 else 0
        for c, a1 in enumerate((pres, 1 - pres)):          # c = 0 follow sigma_L, c = 1 one-shot deviation
            q = d(P[a1], P[pres]); ref = d(P[buf[0][0]], P[buf[0][1]]) if k else q
            base[i, c] = q * (P[a1] - G.c0); qv[i, c] = q; lv[i, c] = np.log(ref / qHH)
            nxt[i, c] = idx[step((ph, buf), a1, pres)]
    return nxt, base, qv, lv


def spe_margin(G, L, k, dl, b, aut=None):
    nxt, base, qv, lv = aut if aut is not None else _automaton(G, L, k)
    r = base + b * qv * lv; V = np.zeros(len(r))
    for _ in range(200000):
        Vn = r[:, 0] + dl * V[nxt[:, 0]]
        if np.abs(Vn - V).max() < 1e-13: V = Vn; break
        V = Vn
    return (V - (r[:, 1] + dl * V[nxt[:, 1]])).min()


def spe_threshold(G, L, k, dl):
    from scipy.optimize import brentq
    aut = _automaton(G, L, k)
    if spe_margin(G, L, k, dl, 1e-7, aut) < 0: return float('nan')
    hi = 0.05
    while spe_margin(G, L, k, dl, hi, aut) > 0 and hi < 20: hi *= 1.5
    return brentq(lambda b: spe_margin(G, L, k, dl, b, aut), 1e-7, hi, xtol=1e-9)


CALIBRATIONS = [(0.25, 2.0), (0.15, 2.0), (0.5, 2.0), (0.25, 2.5), (0.35, 2.0), (0.2, 1.8)]   # (mu, a)
