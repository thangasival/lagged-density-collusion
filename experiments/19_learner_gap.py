"""Section 5.1: why the memory-one learner reaches about two-thirds of the exact WSLS basin (src/dqdiag.c).
Between the thresholds (lagged costs), 10 explicit seeds x 600 runs, three resolvable calibrations:
mode 0 = the learner (identical draws to dqm2), mode 1 = the same dynamics with exact best responses,
mode 2 = the learner with a neutral prior for unvisited state-action pairs. Also reports how often the estimated
greedy action differs from the exact best response, by state, and the share of those errors made where one of the two
actions had fewer than 5 visits in the batch. Writes results/learner_gap.json."""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, runs, summarize
S = int(os.environ.get('LDC_SEEDS', '10')); R = runs(600)
jobs = []
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]:
    G = Game(a=a, mu=mu); bs, bl = wsls_threshold(G, 'static'), wsls_threshold(G, 'lag'); P = [float(p) for p in G.P]
    for m in (0, 1, 2):
        for s in range(1, S + 1): jobs.append((mu, a, (bs + bl) / 2, m, s, P))
def run(j):
    mu, a, b, m, s, P = j
    o = sim('dqdiag', b, 1, 0.95, 0.05, 20000, 60, R, P[0], P[1], 0, 0.1, a, mu, s, m)
    return {t.split('=')[0]: float(t.split('=')[1]) for t in o if '=' in t}
with ThreadPoolExecutor(os.cpu_count() or 2) as ex: res = list(ex.map(run, jobs))
out = {}
names = {0: 'learner', 1: 'exact best responses', 2: 'neutral prior'}
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]:
    for m in (0, 1, 2):
        rs = [r for j, r in zip(jobs, res) if j[:2] == (mu, a) and j[3] == m]
        d = {'wsls': summarize([r['wsls'] for r in rs], R)}
        if m != 1:
            for st in range(4):
                d[f'wrong{st}'] = sum(r[f'wrong{st}'] for r in rs) / len(rs); d[f'rare{st}'] = sum(r[f'rare{st}'] for r in rs) / len(rs)
        out[f"mu{mu}_a{a}_mode{m}"] = d
        w = d['wsls']; extra = '' if m == 1 else '  wrong choice by state (LL, LH, HL, HH): ' + ' '.join(f"{d[f'wrong{st}']:.4f}" for st in range(4)) + \
            '  share of wrong choices with a rare pair: ' + ' '.join(f"{d[f'rare{st}']:.2f}" for st in range(4))
        print(f"mu={mu} a={a} {names[m]:22s} WSLS={w['mean']:.3f} [{w['ci_seed'][0]:.3f}, {w['ci_seed'][1]:.3f}]{extra}", flush=True)
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/learner_gap.json', 'w'), indent=1)
