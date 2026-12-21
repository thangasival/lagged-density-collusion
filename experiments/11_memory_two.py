"""Table 10: memory-two learning (16 states, 65,536 strategies per firm), base calibration.
Path-based collusion (final pair started at (pH,pH) is back at (pH,pH) after 8 periods) and time at the high price.
Explicit seeds (not derived from beta): S seeds x 200 runs per cell; mean and 95% t-interval across seeds."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import sim, runs, kv, summarize
S = int(os.environ.get('LDC_SEEDS', '10')); R = runs(200)
G = Game(); P = G.P
jobs = [(b, mode, s) for mode in (0, 1) for b in (0.0, 0.10, 0.20, 0.25, 0.30) for s in range(1, S + 1)]
def run(j):
    b, mode, s = j; o = sim('dqm_m2t', b, mode, 0.95, 0.05, 20000, 60, R, P[0], P[1], s)
    return j, kv(o, 'coll'), kv(o, 'timeshareHH')
with ThreadPoolExecutor(os.cpu_count() or 2) as ex: res = list(ex.map(run, jobs))
out = []
for mode in (0, 1):
    for b in (0.0, 0.10, 0.20, 0.25, 0.30):
        c = [r[1] for r in res if r[0][:2] == (b, mode)]; t = [r[2] for r in res if r[0][:2] == (b, mode)]
        rec = dict(cost='lagged' if mode else 'static', beta=b, collusion=summarize(c, R), time_high=summarize(t, R)); out.append(rec)
        print(f"{rec['cost']:6s} beta={b:.2f} collusion={rec['collusion']['mean']:.3f} {rec['collusion']['ci_seed']} "
              f"time_high={rec['time_high']['mean']:.3f} {rec['time_high']['ci_seed']} seed range [{min(t):.3f}, {max(t):.3f}]", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'memory_two.json'), 'w'), indent=1)
