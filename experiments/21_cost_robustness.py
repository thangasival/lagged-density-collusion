"""Section 7: robustness of the lag pattern to the cost specification and the price grid (ldc/robustness.py; exact
automaton checker, no closed forms). (a) base calibration, delta = 0.95, thresholds by lag; (b) over the six
calibrations and delta in {0.95, 0.99}: does the threshold rise above static for 1 <= k <= L+1, peak at k = L
among k <= L+1, and drop at k = L+1? Writes results/cost_robustness.json."""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from ldc.model import Game
from ldc.robustness import threshold
from ldc.thresholds import CALIBRATIONS
SPECS = ['log-HH', 'log-LL', 'linear', 'regrid']
def cell(j):
    mu, a, dl, spec, L, k = j
    return j, threshold(Game(a=a, mu=mu), L, k, dl, spec)
jobs = [(0.25, 2.0, 0.95, s, L, k) for s in SPECS for L in (1, 2, 3) for k in range(0, 2 * L + 2 if L < 3 else 6)]
jobs += [(mu, a, dl, s, L, k) for (mu, a) in CALIBRATIONS for dl in (0.95, 0.99) for s in SPECS[1:] for L in (1, 2, 3)
         for k in range(0, L + 2) if not (mu == 0.25 and a == 2.0 and dl == 0.95)]
with ProcessPoolExecutor(os.cpu_count() or 2) as ex: res = dict(ex.map(cell, jobs))
out = {'|'.join(map(str, j)): v for j, v in res.items()}
json.dump(out, open('results/cost_robustness.json', 'w'), indent=1)
print("(a) base calibration, delta = 0.95: threshold by lag k")
for s in SPECS:
    for L in (1, 2, 3):
        ks = [k for k in range(0, 2 * L + 2 if L < 3 else 6)]
        print(f"{s:7s} L={L}: " + " ".join(f"{res[(0.25, 2.0, 0.95, s, L, k)]:.3f}" for k in ks))
print("\n(b) pattern checks over 6 calibrations x delta {0.95, 0.99} (12 configurations per L)")
for s in SPECS[1:]:
    for L in (1, 2, 3):
        rise = peak = drop = tot = 0
        for (mu, a) in CALIBRATIONS:
            for dl in (0.95, 0.99):
                t = [res[(mu, a, dl, s, L, k)] for k in range(L + 2)]
                if any(x != x for x in t): continue
                tot += 1
                rise += all(t[k] > t[0] for k in range(1, L + 2))
                peak += max(range(L + 2), key=lambda k: t[k]) == L
                drop += t[L + 1] < t[L]
        print(f"{s:7s} L={L}: above static for 1<=k<=L+1 {rise}/{tot}, peak at k=L {peak}/{tot}, drop at L+1 {drop}/{tot}")
