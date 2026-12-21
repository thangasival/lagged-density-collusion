"""Exact basins of attraction of the memory-one strategy game (two prices, eps-greedy evaluation), as functions
of beta, static vs lagged costs. Two update rules on the 256-profile best-response chain:
  sequential: one randomly chosen firm moves to its best response (Meylahn 2025, 2026);
  inertia:    both firms move simultaneously, each switching to its best response with probability 1 - lambda
              (lambda = 0.1), the infinite-batch limit of the simulated learner.
Output: results/exact_basins.json and a printed table at the WSLS windows of Table 5."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import itertools, json, numpy as np
from ldc.model import Game, STR, SW, nxt, best_response
from ldc.learning import wsls_threshold
W, GT, AD = (1, 0, 0, 1), (0, 0, 0, 1), (0, 0, 0, 0)
prof = list(itertools.product(STR, STR)); idx = {pq: i for i, pq in enumerate(prof)}
def basins(G, b, dl, eps, mode, lam=0.1):
    R = G.R(b, mode); BR = {pi: best_response(pi, R, dl, eps)[0] for pi in STR}
    Ts = np.zeros((256, 256)); Ti = np.zeros((256, 256))
    for (p, q), i in idx.items():
        Ts[i, idx[(BR[q], q)]] += .5; Ts[i, idx[(p, BR[p])]] += .5
        o1 = [(p, 1.0)] if BR[q] == p else [(BR[q], 1 - lam), (p, lam)]
        o2 = [(q, 1.0)] if BR[p] == q else [(BR[p], 1 - lam), (q, lam)]
        for x, u in o1:
            for y, v in o2: Ti[i, idx[(x, y)]] += u * v
    out = {}
    for nm, T in (('sequential', Ts), ('inertia', Ti)):
        dist = np.ones(256) / 256 @ np.linalg.matrix_power(T, 4096)
        out[nm] = {'WSLS': float(dist[idx[(W, W)]]), 'GT': float(dist[idx[(GT, GT)]]), 'AllD': float(dist[idx[(AD, AD)]]),
                   'unconverged': float(1 - sum(dist[idx[(p, q)]] for p in STR for q in STR if BR[q] == p and BR[p] == q))}
    return out
res = {'window': [], 'curves': []}
print("(a) WSLS windows of Table 5 (delta = 0.95, eps = 0.05), beta midway between thresholds")
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5), (0.5, 2.0)]:
    G = Game(a=a, mu=mu); bs, bl = wsls_threshold(G, 'static'), wsls_threshold(G, 'lag'); b = (bs + bl) / 2
    for mode in ('static', 'lag'):
        r = basins(G, b, 0.95, 0.05, mode); res['window'].append(dict(mu=mu, a=a, beta=b, cost=mode, **r))
        print(f" mu={mu} a={a} beta={b:.4f} {mode:6s} sequential WSLS={r['sequential']['WSLS']:.4f} GT={r['sequential']['GT']:.4f} | "
              f"inertia WSLS={r['inertia']['WSLS']:.4f} GT={r['inertia']['GT']:.4f} unconverged={r['inertia']['unconverged']:.4f}", flush=True)
print("\n(b) basin curves, base calibration, eps = 0.05")
G = Game()
for dl in (0.9, 0.95, 0.99):
    for b in np.round(np.linspace(0, 0.20, 41), 4):
        for mode in ('static', 'lag'):
            r = basins(G, b, dl, 0.05, mode); res['curves'].append(dict(delta=dl, beta=float(b), cost=mode, **r))
    print(f" delta={dl} done", flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'exact_basins.json'), 'w'), indent=1)
