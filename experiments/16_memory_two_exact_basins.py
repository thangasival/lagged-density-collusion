"""Exact best-response basins over all 2^16 memory-two strategies, lag k in {0,1,2} (src/m2basins.c).
Basins of collusive equilibria (on-path (H,H) from all-(H,H)) grouped by the response to a one-period undercut:
L1 = one punishment period (WSLS-like), L2 = two, L3plus, grim = never returns to (H,H). Writes results/memory_two_exact.json."""
import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ldc.model import Game
G = Game(); pL, pH = (float(p) for p in G.P)
BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin', 'm2basins')
betas = [round(0.025 * i, 3) for i in range(0, 19)]
out = {}
print("beta  lag  collusive  L1      L2      L3+     grim    E[timeHigh]  WSLS-eq")
for b in betas:
    for k in (0, 1, 2):
        line = subprocess.run([BIN, str(b), str(k), '0.95', '0.05', repr(pL), repr(pH), '2.0', '0.25'],
                              capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        d = {t.split('=')[0]: float(t.split('=')[1]) for t in line.split()[1:]}
        out[f"{b}_{k}"] = d
        print(f"{b:5.3f}  {k}   {d['basin_collusive']:.4f}    {d['L1']:.4f}  {d['L2']:.4f}  {d['L3plus']:.4f}  {d['grim']:.4f}  {d['expected_timeHigh']:.4f}       {int(d['wsls_is_eq'])}", flush=True)
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/memory_two_exact.json', 'w'), indent=1)

# Thresholds (eps = 0) of sigma_L encoded on the last L profiles (high after (H,H) or after L consecutive (L,L)),
# as a memory-three strategy so that the lag buffer is in the state for k <= 3. Compare with Table 2 (automaton sigma_L).
import numpy as np
from scipy.optimize import brentq
d, qHH = G.d, float(G.dbar)
def encoded_margin(L, k, b, M=3, g=0.95, eps=0.0):
    NS = 4 ** M; dig = lambda s, i: (s // 4 ** i) % 4; swp = lambda p: ((p & 1) << 1) | (p >> 1)
    sws = lambda s: sum(swp(dig(s, i)) * 4 ** i for i in range(M))
    sig = np.array([1 if dig(s, 0) == 3 or all(dig(s, i) == 0 for i in range(L)) else 0 for s in range(NS)])
    R = np.zeros((NS, 2, 2)); N = np.zeros((NS, 2, 2), int); pr = np.zeros((NS, 2))
    for s in range(NS):
        a = sig[sws(s)]; pr[s, a] = 1 - eps / 2; pr[s, 1 - a] = eps / 2
        for i in (0, 1):
            for j in (0, 1):
                q = d(G.P[i], G.P[j]); qr = q
                if k: z = dig(s, k - 1); qr = d(G.P[z >> 1], G.P[z & 1])
                R[s, i, j] = q * (G.P[i] - (G.c0 - b * np.log(qr / qHH))); N[s, i, j] = (s * 4 + 2 * i + j) % NS
    V = np.zeros(NS)
    for _ in range(20000):
        Q = (pr[:, None, :] * (R + g * V[N])).sum(2); Vn = Q.max(1)
        if abs(Vn - V).max() < 1e-12: break
        V = Vn
    return (Q[np.arange(NS), sig] - Q[np.arange(NS), 1 - sig]).min()
print("\nencoded sigma_L thresholds (eps = 0), k = 0..3")
for L in (1, 2, 3):
    print(f"L={L}: " + "  ".join(f"{brentq(lambda b: encoded_margin(L, k, b), 0.01, 0.9):.3f}" for k in range(4)))
