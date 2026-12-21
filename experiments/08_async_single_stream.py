"""Table 6: WSLS share between thresholds, synchronized vs asynchronous batches (jitter j = 0.3, random offset)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, runs, kv
dl, eps = 0.95, 0.05; jobs = []
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]:
    G = Game(a=a, mu=mu); bs, bl = wsls_threshold(G, 'static'), wsls_threshold(G, 'lag')
    for tag, b in (('control', 0.5 * bs), ('between', (bs + bl) / 2)):
        for mode in (0, 1):
            for asy in (0, 1): jobs.append((mu, a, tag, b, mode, asy, G.P))
def run(j):
    mu, a, tag, b, mode, asy, P = j
    return j, sim('dqasync', b, mode, dl, eps, 20000, 60, runs(600), P[0], P[1], a, mu, 0.3, asy)
with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
    for j, o in ex.map(run, jobs):
        mu, a, tag, b, mode, asy, P = j
        print(f"mu={mu} a={a} | {tag:8s} beta={b:.4f} {'lagged' if mode else 'static'} {'async' if asy else 'sync '} WSLS={kv(o, 'WSLS'):.4f}", flush=True)
