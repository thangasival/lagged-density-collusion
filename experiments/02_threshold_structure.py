"""Theorem 1, Lemma 3 and Propositions 1-3 (revision 2, full history set).
(a) closed form beta*(L,k) vs explicit enumeration of all reachable cooperative histories vs the independent
    automaton verifier (spe_threshold, which also includes price-war deviations), base calibration;
(b) Table 2: beta*(L,k) for L = 1..3, k = 0..10, and the long-lag limit;
(c) structural results over 6 calibrations x 4 discount factors x L = 1..6 (144 configurations), k up to 80;
(d) minimum punishment length, static and one-period lag (Section 4.6)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from ldc.model import Game
from ldc.thresholds import (beta_star, beta_star_enum, beta_star_limit, beta_star_single_cycle, exact_threshold,
                            spe_threshold, trough_condition, prims, CALIBRATIONS)
QUICK = os.environ.get('LDC_QUICK', '0') == '1'
G = Game()
print("(a) base calibration: closed form | enumeration | first-version formula | min{beta*, beta_pun} | automaton verifier")
for dl in (0.95, 0.99):
    for L in (1, 2, 3):
        for k in range(0, (L + 3) if QUICK else min(2 * L + 2, 7) + 1):
            bc, be, b1 = beta_star(G, L, k, dl), beta_star_enum(G, L, k, dl), beta_star_single_cycle(G, L, k, dl)
            print(f" d={dl} L={L} k={k} | {bc:.4f} | {be:.4f} | {b1:.4f} | {exact_threshold(G, L, k, dl):.4f} | {spe_threshold(G, L, k, dl):.4f}", flush=True)
print("\n(b) Table 2: beta*(L,k), base calibration, delta = 0.95")
for L in (1, 2, 3):
    print(f" L={L}: " + "  ".join(f"{beta_star(G, L, k, 0.95):.3f}" for k in range(11)) + f"   limit {beta_star_limit(G, L, 0.95):.3f}")
print("\n(c) structural results over 144 configurations (k = 1..80)")
n = p1 = p2 = p3 = pc = tr = low = lim = 0; lows = []; ex3 = []
for mu, a in CALIBRATIONS:
    Gc = Game(a=a, mu=mu)
    for d in (0.8, 0.9, 0.95, 0.99):
        for L in range(1, 7):
            b = [beta_star(Gc, L, k, d) for k in range(81)]; n += 1
            p1 += all(b[k] > b[0] for k in range(1, L + 2))                 # Prop 1(i): any lag k <= L+1 raises
            p2 += all(b[k] > b[k - 1] for k in range(1, L + 1))             # Prop 2: rises up to k = L
            dr = b[L + 1] < b[L]; p3 += dr                                  # Prop 3: drop at k = L+1
            if not dr: ex3.append((mu, a, d, L))
            c = trough_condition(Gc, L, d); pc += c
            tr += c and all(b[k + 1] < b[k] for k in range(L + 1, 2 * L + 1)) and all(b[k + 1] > b[k] for k in range(2 * L + 1, 80))
            lim += beta_star_limit(Gc, L, d) > b[0]
            if min(b[1:]) < b[0]:
                low += 1; lows.append((mu, a, d, L, int(np.argmin(b[1:])) + 1, round(min(b[1:]), 4), round(b[0], 4)))
print(f"configurations {n}; Prop 1(i) {p1}/{n}; Prop 2 {p2}/{n}; Prop 3 {p3}/{n} (exceptions {ex3})")
print(f"condition C holds {pc}/{n}; trough exactly at k = 2L+1 and rising afterwards {tr}/{n}; limit above static {lim}/{n}")
print(f"some lag lowers the threshold below static: {low}/{n}")
for r in lows: print("  lag lowers (mu, a, delta, L, argmin k, min beta*, static):", r)
print("\n(d) minimum punishment length (delta = 0.95): static vs one-period lag")
q, base, lam = prims(G); pL, pH = G.P; c0 = G.c0; dl = 0.95
for b in (0.10, 0.15, 0.30, 0.50):
    pay = lambda z: q[z] * ((pL if z[0] == 'L' else pH) - (c0 - b * lam[z]))
    T0, R0, P0 = pay('LH'), pay('HH'), pay('LL')
    Ls = next((L for L in range(1, 200) if T0 - R0 <= (R0 - P0) * sum(dl ** t for t in range(1, L + 1))), None)
    Ll = next((L for L in range(1, 200) if beta_star(G, L, 1, dl) >= b), None)
    print(f" beta={b:.2f}: L_min static = {Ls}, L_min lag k=1 = {Ll}")
