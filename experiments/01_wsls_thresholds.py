"""Table 1: WSLS (L = 1) forgiveness thresholds, static (k = 0) vs one-period lag (k = 1), delta = 0.95.
Closed form beta*(1,k) is checked against the exact best-response margin (eps = 0)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.optimize import brentq
from ldc.model import Game, best_response
from ldc.thresholds import beta_star
W = (1, 0, 0, 1)
def exact(G, dl, mode):
    def f(b):
        br, m = best_response(W, G.R(b, mode), dl, 0.0)
        return m if br == W else -m
    return brentq(f, 1e-4, 1.0, xtol=1e-6)
print("calibration        | beta*(1,0) static  exact | beta*(1,1) lagged  exact | ratio")
for mu, a in [(0.25, 2.0), (0.15, 2.0), (0.5, 2.0), (0.25, 2.5)]:
    G = Game(a=a, mu=mu); dl = 0.95
    bs, bl = beta_star(G, 1, 0, dl), beta_star(G, 1, 1, dl)
    print(f"mu={mu:.2f} a={a:.1f}     | {bs:.4f}            {exact(G, dl, 'static'):.4f} | {bl:.4f}            {exact(G, dl, 'lag'):.4f} | {bl/bs:.2f}")
