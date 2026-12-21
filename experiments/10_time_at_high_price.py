"""Table 8: long-run share of periods at (pH, pH) under eps-greedy play of a fixed strategy pair
(stationary distribution of the induced Markov chain), plus Section 5.4 grim-trigger learning shares."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game, SW, nxt
from ldc.learning import wsls_threshold, sim, runs, kv
def time_high(p, q, eps):
    M = np.zeros((4, 4))
    for si in range(4):
        for a1 in (0, 1):
            for a2 in (0, 1):
                pa1 = (1 - eps / 2) if a1 == p[si] else eps / 2
                pa2 = (1 - eps / 2) if a2 == q[SW[si]] else eps / 2
                M[si, nxt(si, a1, a2)] += pa1 * pa2
    w, v = np.linalg.eig(M.T); st = np.real(v[:, np.argmin(abs(w - 1))]); st /= st.sum()
    return st[3]                                    # state (H,H)
pairs = {'WSLS/WSLS': (1, 0, 0, 1), 'GT/GT': (0, 0, 0, 1), 'AllD/AllD': (0, 0, 0, 0)}
print("(a) time at high price")
for eps in (0.01, 0.05, 0.10):
    print(f"eps={eps:.2f} " + "  ".join(f"{n}={time_high(s, s, eps):.3f}" for n, s in pairs.items()))
print("\n(b) GT and WSLS shares with K = 100,000, between the thresholds")
jobs = []
for mu, a in [(0.25, 2.0), (0.15, 2.0)]:
    G = Game(a=a, mu=mu); b = (wsls_threshold(G, 'static') + wsls_threshold(G, 'lag')) / 2
    for mode in (0, 1): jobs.append((mu, a, b, mode, G.P))
def run(j):
    mu, a, b, mode, P = j
    return j, sim('dqgt', b, mode, 0.95, 0.05, 100000, 60, runs(600), P[0], P[1], a, mu, 0, 0)
with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
    for j, o in ex.map(run, jobs):
        mu, a, b, mode, P = j
        print(f"mu={mu} a={a} beta={b:.4f} {'lagged' if mode else 'static'} GT={kv(o, 'GT'):.4f} WSLS={kv(o, 'WSLS'):.4f}", flush=True)
