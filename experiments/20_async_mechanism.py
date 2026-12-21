"""Section 5.2: mechanism behind high WSLS shares under asynchronous batches in the control cells (src/dqasyncdiag.c).
beta = beta_s / 2, jitter 0.3, 5 explicit seeds x 600 runs. Modes: 0 learner; 1 exact best response to the rival's
current policy; 2 exact best response to the rival's time-weighted play during the batch; 3 the same, weighted by the
firm's own visits to each state (what the estimated model averages over). Synchronous oracle (mode 2, no jitter) for
reference. Writes results/async_mechanism.json."""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, runs, kv, summarize
S = int(os.environ.get('LDC_SEEDS', '5')); R = runs(600)
jobs = []
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]:
    G = Game(a=a, mu=mu); bs = wsls_threshold(G, 'static'); P = [float(p) for p in G.P]
    for lag in (0, 1):
        for asy, m in ((1, 0), (1, 1), (1, 2), (1, 3), (0, 2)):
            for s in range(1, S + 1): jobs.append((mu, a, lag, asy, m, s, 0.5 * bs, P))
def run(j):
    mu, a, lag, asy, m, s, b, P = j
    o = sim('dqasyncdiag', b, lag, 0.95, 0.05, 20000, 60, R, P[0], P[1], a, mu, 0.3 if asy else 0.0, asy, s, m)
    return kv(o, 'WSLS')
with ThreadPoolExecutor(os.cpu_count() or 2) as ex: res = list(ex.map(run, jobs))
names = {(1, 0): 'async learner', (1, 1): 'async, BR to current', (1, 2): 'async, BR to time mix', (1, 3): 'async, BR to visit mix', (0, 2): 'sync, exact BR'}
out = {}
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]:
    for lag in (0, 1):
        for key in names:
            v = [r for j, r in zip(jobs, res) if j[:5] == (mu, a, lag) + key]
            d = summarize(v, R); out[f"mu{mu}_a{a}_lag{lag}_async{key[0]}_mode{key[1]}"] = d
            print(f"mu={mu} a={a} {'lagged' if lag else 'static'} {names[key]:24s} WSLS={d['mean']:.3f} [{d['ci_seed'][0]:.3f}, {d['ci_seed'][1]:.3f}]", flush=True)
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/async_mechanism.json', 'w'), indent=1)
