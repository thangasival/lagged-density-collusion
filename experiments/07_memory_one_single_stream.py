"""Table 5: WSLS share of runs (memory one, two prices), control (beta = 0.5 beta_s) and between the
exploration-adjusted static and lagged thresholds. 600 runs, K = 20,000, 60 batches, eps = 0.05."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, runs
dl, eps = 0.95, 0.05; jobs = []
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5), (0.5, 2.0)]:
    G = Game(a=a, mu=mu); bs, bl = wsls_threshold(G, 'static'), wsls_threshold(G, 'lag')
    for tag, b in (('control', 0.5 * bs), ('between', (bs + bl) / 2)):
        for mode in (0, 1): jobs.append((mu, a, bs, bl, tag, b, mode, G.P))
def run(j):
    mu, a, bs, bl, tag, b, mode, P = j
    return j, sim('dqm2', b, mode, dl, eps, 20000, 60, runs(600), P[0], P[1], 0.0, 0.1, a, mu)
with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
    for j, o in ex.map(run, jobs):
        mu, a, bs, bl, tag, b, mode, P = j
        print(f"mu={mu} a={a} window {bs:.4f}->{bl:.4f} | {tag:8s} beta={b:.4f} {'lagged' if mode else 'static'} WSLS={o[4]} collusion={o[3]}", flush=True)
