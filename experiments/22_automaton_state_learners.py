"""Section 5.7: the batch learner on the product-automaton state (src/dqaut.c), base calibration.
L = 1 with a one-profile buffer (k in {0,1}); L = 2 with a two-profile buffer (k in {0,1,2}). Cells: a control below every
eps-threshold, and for L = 2 a cell where sigma_2 is an eps-equilibrium at k in {1,2} only (0.21) and one where it is
an eps-equilibrium at k = 2 only (0.2365). 10 explicit seeds x 200 runs. Writes results/automaton_state_learners.json."""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import sim, runs, summarize
G = Game(); P = [float(p) for p in G.P]; S = int(os.environ.get('LDC_SEEDS', '10')); R = runs(200)
cells = [(1, 1, k, b) for b in (0.046, 0.105) for k in (0, 1)] + [(2, 2, k, b) for b in (0.095, 0.21, 0.2365) for k in (0, 1, 2)]
jobs = [c + (s,) for c in cells for s in range(1, S + 1)]
def run(j):
    L, B, k, b, s = j
    o = sim('dqaut', L, B, k, b, 0.95, 0.05, 20000, 60, R, P[0], P[1], 2.0, 0.25, s)
    return {t.split('=')[0]: float(t.split('=')[1]) for t in o if '=' in t}
with ThreadPoolExecutor(os.cpu_count() or 2) as ex: res = list(ex.map(run, jobs))
out = {}
print("L B k beta    sigma_L share       forgiving collusion       time at high price")
for c in cells:
    rs = [r for j, r in zip(jobs, res) if j[:4] == c]
    d = {m: summarize([r[m] for r in rs], R) for m in ('sigmaL', 'forgiving', 'timeHigh')}
    out["L%d_B%d_k%d_b%s" % c] = d
    print(f"{c[0]} {c[1]} {c[2]} {c[3]:.4f}  " + "  ".join(f"{d[m]['mean']:.4f} [{d[m]['ci_seed'][0]:.4f},{d[m]['ci_seed'][1]:.4f}]" for m in ('sigmaL', 'forgiving', 'timeHigh')), flush=True)
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/automaton_state_learners.json', 'w'), indent=1)
