"""Section 5.2: asynchrony in the control cells (beta = beta_s / 2), sync vs async (jitter 0.3), 5 explicit seeds x 600 runs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from ldc.model import Game
from ldc.learning import wsls_threshold, sim, kv
jobs=[]
for mu,a in [(0.25,2.0),(0.15,2.0),(0.25,2.5)]:
    G=Game(a=a,mu=mu); bs=wsls_threshold(G,'static')
    for mode in (0,1):
        for asy in (0,1):
            for s in range(1,6): jobs.append((mu,a,0.5*bs,mode,asy,s,G.P))
def run(j):
    mu,a,b,mode,asy,s,P=j; o=sim('dqasync',b,mode,0.95,0.05,20000,60,600,P[0],P[1],a,mu,0.3 if asy else 0.0,asy,s); return j,kv(o,'coll'),kv(o,'WSLS')
agg={}
with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
    for j,c,w in ex.map(run,jobs): agg.setdefault(j[:5],[]).append((c,w))
for k,v in sorted(agg.items()):
    c=np.array([x[0] for x in v]); w=np.array([x[1] for x in v])
    print(f"mu={k[0]} a={k[1]} control beta={k[2]:.4f} {'lagged' if k[3] else 'static'} {'async' if k[4] else 'sync '} collusion={c.mean():.3f}±{c.std(ddof=1):.3f} WSLS={w.mean():.3f}±{w.std(ddof=1):.3f}")
