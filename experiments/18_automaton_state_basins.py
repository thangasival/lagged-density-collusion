"""Matching test on the theory's own state (Section 5.7): strategies are one price per reachable state of
(public phase of sigma_L, last B action profiles). (a) exploration-adjusted thresholds of sigma_L, which equal Table 2
at eps = 0; (b) exact best-response basins over all strategies on that state (src/autbasins.c), B = 2, k in {0,1,2}.
Writes results/automaton_state_basins.json."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ldc.model import Game
from ldc.autstate import sigma_threshold
from ldc.thresholds import exact_threshold
G = Game(); pL, pH = (float(p) for p in G.P)
BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin', 'autbasins')
print("(a) sigma_L thresholds on the automaton state, delta = 0.95 (eps = 0 vs Table 2; eps = 0.05 used below)")
thr = {}
for L in (1, 2, 3):
    e0 = [sigma_threshold(G, L, max(k, 1), k, eps=0.0) for k in range(4)]
    e5 = [sigma_threshold(G, L, max(k, 1), k) for k in range(4)]
    th = [float(exact_threshold(G, L, k, 0.95)) for k in range(4)]
    thr[L] = dict(eps0=e0, eps005=e5, theory=th)
    print(f"L={L}  eps=0: " + " ".join(f"{x:.4f}" for x in e0) + "   Table 2: " + " ".join(f"{x:.4f}" for x in th)
          + "   eps=0.05: " + " ".join(f"{x:.4f}" for x in e5), flush=True)
betas = [round(0.025 * i, 3) for i in range(1, 15)]
jobs = [(L, 2, k, b) for L in (1, 2, 3) for k in (0, 1, 2) for b in betas]
def one(j):
    L, B, k, b = j
    line = subprocess.run([BIN, str(L), str(B), str(k), str(b), '0.95', '0.05', repr(pL), repr(pH), '2.0', '0.25'],
                          capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return {t.split('=')[0]: float(t.split('=')[1]) for t in line.split()[1:]}
with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex: res = list(ex.map(one, jobs))
out = {'thresholds': thr, 'cells': {f"L{j[0]}_B{j[1]}_k{j[2]}_b{j[3]}": r for j, r in zip(jobs, res)}}
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/automaton_state_basins.json', 'w'), indent=1)
print("\n(b) exact basins, B = 2: basin of (sigma_L, sigma_L) / basin of collusive equilibria with an L-period war / expected time at (H,H)")
for L in (1, 2, 3):
    print(f"L={L}   beta   " + "   ".join(f"k={k}: sigma  P_L   time " for k in (0, 1, 2)))
    for b in betas:
        r = [out['cells'][f"L{L}_B2_k{k}_b{b}"] for k in (0, 1, 2)]
        key = 'P%d' % L if L < 4 else 'P4plus'
        print(f"        {b:.3f}  " + "   ".join(f"{x['basin_sigma']:.4f} {x[key]:.4f} {x['expected_timeHigh']:.4f}" for x in r))
print("max nonconverged:", max(r['nonconverged'] for r in res), " min margin:", min(r['min_margin'] for r in res))
print("\n(c) cells where only the matched lag supports sigma_L: L = 2 at beta = 0.2365; L = 1 at beta = 0.105 (B = 2)")
for L, b in ((2, 0.2365), (1, 0.105)):
    for k in (0, 1, 2):
        r = one((L, 2, k, b))
        out['cells'][f"L{L}_B2_k{k}_b{b}"] = r
        print(f"L={L} k={k} beta={b}: sigma eq={int(r['sigma_eq'])} basin_sigma={r['basin_sigma']:.4f} P{L}={r['P%d' % L]:.4f} timeHigh={r['expected_timeHigh']:.4f}")
json.dump(out, open('results/automaton_state_basins.json', 'w'), indent=1)
