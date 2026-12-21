"""Helpers for the learning experiments: exploration-adjusted WSLS thresholds and C-simulator calls."""
import os, subprocess
from scipy.optimize import brentq
from .model import best_response

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, 'bin')
# LDC_QUICK=1 divides run counts by 20 for a fast smoke test (results are then noisy).
QUICK = os.environ.get('LDC_QUICK', '0') == '1'
WSLS = (1, 0, 0, 1)


def runs(n):
    return max(10, n // 20) if QUICK else n


def wsls_threshold(G, mode, dl=0.95, eps=0.05):
    """beta at which WSLS stops being a best response to itself under eps-greedy play."""
    def f(b):
        br, m = best_response(WSLS, G.R(b, mode), dl, eps)
        return m if br == WSLS else -m
    return brentq(f, 1e-4, 1.5, xtol=1e-5)


def sim(name, *args):
    exe = os.path.join(BIN, name)
    if not os.path.exists(exe):
        raise FileNotFoundError(f"{exe} not found: run `make` first")
    out = subprocess.run([exe] + [str(a) for a in args], capture_output=True, text=True, check=True).stdout
    return out.split()


def kv(tokens, key):
    """Value of a 'key=value' token in simulator output."""
    for t in tokens:
        if t.startswith(key + '='): return float(t.split('=')[1])
    raise KeyError(key)


def summarize(values, runs_per_seed):
    """Mean over seeds, across-seed SD and 95% t-interval (seed-level), as reported in the paper."""
    import numpy as np
    from scipy import stats
    v = np.asarray(values, float); n = len(v); m = float(v.mean()); sd = float(v.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float('nan')
    return dict(mean=round(m, 4), sd_seed=round(sd, 4), ci_seed=[round(m - h, 4), round(m + h, 4)],
                seeds=n, runs_per_seed=runs_per_seed, raw=[round(float(x), 4) for x in v])
