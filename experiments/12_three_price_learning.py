"""Table 10: three-price learning (9 states, 3 actions). W3 = price pM after (pM,pM) or (pN,pN), else pN.
Thresholds for W3 under eps-greedy play are computed here. Learning uses S explicit seeds (not derived from beta)
x 400 runs per cell; mean and 95% t-interval across seeds."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, collections
from scipy.optimize import brentq
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import sim, runs, kv, summarize
S = int(os.environ.get('LDC_SEEDS', '10'))
SW3 = [3 * (s % 3) + s // 3 for s in range(9)]
W3 = tuple(2 if s in (8, 0) else 0 for s in range(9))
def R3(G, PR, b, mode):
    d = G.d; qHH = d(PR[2], PR[2]); R = np.zeros((9, 3, 3))
    for s in range(9):
        x, y = divmod(s, 3)
        for i in range(3):
            for j in range(3):
                q = d(PR[i], PR[j]); qr = d(PR[x], PR[y]) if mode == 'lag' else q
                R[s, i, j] = q * (PR[i] - (G.c0 - b * np.log(qr / qHH)))
    return R
def margin(pi2, R, g, eps):
    pr = np.full((9, 3), eps / 3)
    for s in range(9): pr[s, pi2[SW3[s]]] += 1 - eps
    V = np.zeros(9)
    for _ in range(20000):
        Q = np.array([[sum(pr[s, a2] * (R[s, a1, a2] + g * V[3 * a1 + a2]) for a2 in range(3)) for a1 in range(3)] for s in range(9)])
        Vn = Q.max(1)
        if abs(Vn - V).max() < 1e-12: break
        V = Vn
    return min(Q[s, pi2[s]] - max(Q[s, a] for a in range(3) if a != pi2[s]) for s in range(9))
jobs = []
for mu, a in [(0.15, 2.0), (0.25, 2.5)]:
    G = Game(a=a, mu=mu); pN, pM = G.P; PR = [pN, (pN + pM) / 2, pM]
    bs, bl = [brentq(lambda b: margin(W3, R3(G, PR, b, m), 0.95, 0.05), 1e-4, 1.5, xtol=1e-5) for m in ('static', 'lag')]
    print(f"mu={mu} a={a}: W3 thresholds static={bs:.4f} lagged={bl:.4f}", flush=True)
    for tag, b in (('control', 0.5 * bs), ('between', (bs + bl) / 2)):
        for mode in (0, 1):
            for seed in range(1, S + 1): jobs.append((mu, a, tag, b, mode, seed, pN, pM))
def run(j):
    mu, a, tag, b, mode, seed, pN, pM = j
    o = sim('dq3', b, mode, 0.95, 0.05, 20000, 60, runs(400), a, mu, pN, pM, seed)
    return j, kv(o, 'W3'), kv(o, 'timeHigh')
agg = collections.defaultdict(list)
with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
    for j, w, t in ex.map(run, jobs): agg[j[:5]].append((w, t))
out = []
for (mu, a, tag, b, mode), v in sorted(agg.items()):
    rec = dict(mu=mu, a=a, cell=tag, beta=round(b, 5), cost='lagged' if mode else 'static',
               W3=summarize([x[0] for x in v], runs(400)), time_high=summarize([x[1] for x in v], runs(400))); out.append(rec)
    print(f"mu={mu} a={a} {tag:8s} beta={b:.4f} {rec['cost']:6s} W3={rec['W3']['mean']:.3f} {rec['W3']['ci_seed']} "
          f"time_high={rec['time_high']['mean']:.3f} {rec['time_high']['ci_seed']}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'three_price_learning.json'), 'w'), indent=1)
