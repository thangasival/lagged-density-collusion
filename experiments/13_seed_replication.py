"""Seed-replicated learning results with confidence intervals (Tables 5-7 of the revision).
Each cell is run with S independent explicit seeds (seed is not derived from beta). We report the pooled share,
the across-seed standard deviation and a 95% t-interval over seeds, and the binomial interval for comparison."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, json
from scipy import stats
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, runs, kv
S = int(os.environ.get('LDC_SEEDS', '10')); dl, eps = 0.95, 0.05; R = runs(600)
cal = {}
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5), (0.5, 2.0)]:
    G = Game(a=a, mu=mu); bs, bl = wsls_threshold(G, 'static'), wsls_threshold(G, 'lag'); cal[(mu, a)] = (G.P, bs, bl)
jobs = []
for (mu, a), (P, bs, bl) in cal.items():                               # Table 5
    for tag, b in (('control', 0.5 * bs), ('between', (bs + bl) / 2)):
        for mode in (0, 1):
            for s in range(1, S + 1): jobs.append(('T5', mu, a, tag, b, mode, 20000, 0, 0.0, s))
for (mu, a) in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]:                 # Table 6
    P, bs, bl = cal[(mu, a)]
    for mode in (0, 1):
        for j in ((0.3, 0.6, 0.9) if mu == 0.15 else (0.3,)):
            for s in range(1, S + 1): jobs.append(('T6', mu, a, 'between', (bs + bl) / 2, mode, 20000, 1, j, s))
for (mu, a) in [(0.25, 2.0), (0.15, 2.0)]:                              # Table 7
    P, bs, bl = cal[(mu, a)]
    for mode in (0, 1):
        for K in (500, 2000, 5000, 20000, 100000):
            for s in range(1, min(S, 5) + 1): jobs.append(('T7', mu, a, 'between', (bs + bl) / 2, mode, K, 0, 0.0, s))
jobs.sort(key=lambda j: -j[6])
def run(j):
    t, mu, a, tag, b, mode, K, asy, jit, s = j; P = cal[(mu, a)][0]
    if t == 'T5': o = sim('dqm2', b, mode, dl, eps, K, 60, R, P[0], P[1], 0.0, 0.1, a, mu, s); w = float(o[4])
    else: o = sim('dqasync', b, mode, dl, eps, K, 60, R, P[0], P[1], a, mu, jit, asy, s); w = kv(o, 'WSLS')
    return j, w
with ThreadPoolExecutor(os.cpu_count() or 2) as ex: res = list(ex.map(run, jobs))
agg = {}
for j, w in res: agg.setdefault(j[:9], []).append(w)
out = []
for k in sorted(agg, key=str):
    t, mu, a, tag, b, mode, K, asy, jit = k; v = np.array(agg[k]); n = len(v); m = v.mean(); sd = v.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else float('nan')
    pb = m; hb = 1.96 * np.sqrt(max(pb, 1 / (R * n)) * (1 - pb) / (R * n))
    z = m / (sd / np.sqrt(n)) if sd > 0 else float('inf')
    rec = dict(table=t, mu=mu, a=a, cell=tag, beta=round(b, 5), cost='lagged' if mode else 'static', K=K,
               sync='async' if asy else 'sync', jitter=jit, seeds=n, runs_per_seed=R, mean=round(m, 4), sd_seed=round(sd, 4),
               ci_seed=[round(m - h, 4), round(m + h, 4)], ci_binom=[round(max(0, m - hb), 4), round(m + hb, 4)], z_seed=round(z, 2) if np.isfinite(z) else None,
               raw=[round(x, 4) for x in v])
    out.append(rec)
    print(f"{t} mu={mu} a={a} {tag:8s} beta={b:.4f} {rec['cost']:6s} K={K:6d} {rec['sync']} j={jit} | mean={m:.4f} sd={sd:.4f} "
          f"CI_seed=[{m-h:.4f},{m+h:.4f}] CI_binom=[{max(0,m-hb):.4f},{m+hb:.4f}] z={rec['z_seed']}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'seed_replication.json'), 'w'), indent=1)
