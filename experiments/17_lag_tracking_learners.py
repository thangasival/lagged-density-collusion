"""Memory-two learner whose state contains the cost-lag buffer (src/dqmk.c), lag k in {0,1,2} (Section 5.6).
Seed-replicated (explicit seeds); seed-level 95% t-intervals.
Writes results/lag_tracking_learners.json."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ldc.model import Game
from ldc.learning import summarize, QUICK
G = Game(); pL, pH = (float(p) for p in G.P)
BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin', 'dqmk')
cells = [(2, k, b, 10, 200) for b in (0.10, 0.20) for k in (0, 1, 2)]
if QUICK: cells = [(M, k, b, 2, 20) for (M, k, b, _, _) in cells]
def one(job):
    M, k, b, seed, runs = job
    out = subprocess.run([BIN, str(M), str(k), str(b), '0.95', '0.05', '20000', '60', str(runs), repr(pL), repr(pH), '2.0', '0.25', str(seed)],
                         capture_output=True, text=True, check=True).stdout.split()
    return {t.split('=')[0]: float(t.split('=')[1]) for t in out}
jobs = [(M, k, b, sd, runs) for (M, k, b, ns, runs) in cells for sd in range(1, ns + 1)]
with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex: res = list(ex.map(one, jobs))
os.makedirs('results', exist_ok=True)
json.dump({'jobs': jobs, 'raw': res}, open('results/lag_tracking_learners_raw.json', 'w'))
out = {}
print("memory lag beta   collusive         forgiving         timeHigh")
for (M, k, b, ns, runs) in cells:
    rs = [r for j, r in zip(jobs, res) if j[:3] == (M, k, b)]
    S = {m: summarize([r[m] for r in rs], runs) for m in ('coll', 'forgiving', 'timeHigh')}
    out[f"M{M}_k{k}_b{b}"] = S
    print(f"  {M}     {k}  {b:.2f}  " + "  ".join(f"{S[m]['mean']:.4f} [{S[m]['ci_seed'][0]:.4f},{S[m]['ci_seed'][1]:.4f}]" for m in ('coll', 'forgiving', 'timeHigh')), flush=True)
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/lag_tracking_learners.json', 'w'), indent=1)
