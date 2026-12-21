"""Table 7 / Figure 2: WSLS share between thresholds by batch size K (synchronized batches)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, runs, kv
dl, eps = 0.95, 0.05; jobs = []
for mu, a in [(0.25, 2.0), (0.15, 2.0)]:
    G = Game(a=a, mu=mu); bs, bl = wsls_threshold(G, 'static'), wsls_threshold(G, 'lag')
    for mode in (0, 1):
        for K in (500, 2000, 5000, 20000, 100000): jobs.append((mu, a, (bs + bl) / 2, mode, K, G.P))
jobs.sort(key=lambda j: -j[4])
def run(j):
    mu, a, b, mode, K, P = j
    return j, sim('dqasync', b, mode, dl, eps, K, 60, runs(600), P[0], P[1], a, mu, 0, 0)
with ThreadPoolExecutor(os.cpu_count() or 2) as ex: res = list(ex.map(run, jobs))
for j, o in sorted(res, key=lambda x: (x[0][0], x[0][3], x[0][4])):
    mu, a, b, mode, K, P = j
    print(f"mu={mu} a={a} beta={b:.4f} {'lagged' if mode else 'static'} K={K:6d} WSLS={kv(o, 'WSLS'):.4f}")
