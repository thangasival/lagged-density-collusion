"""Table 3: asymmetric firms (delta = 0.95, eps = 0.05). Lemma 4 (composite-map criterion) vs brute-force weak acyclicity."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import itertools, numpy as np
from ldc.model import Game, S, SW, STR, NAME, nxt
def Rasym(G,b1,b2,c01,c02,mode):
    # returns R1[s,a1,a2] (player1 perspective state) and R2[s2,a2,a1] (player2 own-perspective)
    def r(si,a1,a2,b,c0):
        x,y=S[si]; q=G.d(G.P[a1],G.P[a2]); qr=G.d(G.P[x],G.P[y]) if mode=='lag' else q
        return q*(G.P[a1]-(c0-b*np.log(qr/G.dbar)))
    R1=np.array([[[r(si,a1,a2,b1,c01) for a2 in (0,1)] for a1 in (0,1)] for si in range(4)])
    R2=np.array([[[r(si,a1,a2,b2,c02) for a2 in (0,1)] for a1 in (0,1)] for si in range(4)])
    return R1,R2
def br(pi_opp,R,g,eps):
    pr=np.zeros((4,2))
    for si in range(4):
        a=pi_opp[SW[si]]; pr[si,a]+=1-eps/2; pr[si,1-a]+=eps/2
    V=np.zeros(4)
    for _ in range(20000):
        Q=np.array([[sum(pr[si,a2]*(R[si,a1,a2]+g*V[nxt(si,a1,a2)]) for a2 in (0,1)) for a1 in (0,1)] for si in range(4)])
        Vn=Q.max(1)
        if abs(Vn-V).max()<1e-12: break
        V=Vn
    return tuple(int(Q[i,1]>Q[i,0]) for i in range(4))
def analyze(R1,R2,g=0.95,eps=0.05):
    f1={q:br(q,R1,g,eps) for q in STR}; f2={p:br(p,R2,g,eps) for p in STR}
    NE=[(p,q) for p in STR for q in STR if f1[q]==p and f2[p]==q]
    # composite criterion: g = f1 o f2 on Pi1; find fixed-point basins
    gm={p:f1[f2[p]] for p in STR}
    def reaches_fixed(x):
        seen=[]
        while x not in seen: seen.append(x); x=gm[x]
        return gm[x]==x
    crit=all(reaches_fixed(f1[q]) or reaches_fixed(gm[p]) for p in STR for q in STR)
    # brute-force weak acyclicity on profile graph
    prof=list(itertools.product(STR,STR)); NEs=set(NE)
    good=set(NEs); changed=True
    succ={(p,q):[(f1[q],q),(p,f2[p])] for p,q in prof}
    while changed:
        changed=False
        for x in prof:
            if x not in good and any(y in good for y in succ[x]): good.add(x); changed=True
    return NE,crit,len(good)==len(prof)
G=Game()
print("case                              | #NE | composite criterion | brute weak acyclicity | NE list")
for lab,(b1,b2,c01,c02) in {"symmetric b=0.10":(0.10,0.10,1,1),"density asym b1=.15 b2=.05":(0.15,0.05,1,1),
                             "cost asym c0 1.00 vs 1.05":(0.10,0.10,1.0,1.05),"strong asym b1=.25 b2=0":(0.25,0.0,1,1)}.items():
    for mode in ('static','lag'):
        R1,R2=Rasym(G,b1,b2,c01,c02,mode); NE,crit,brute=analyze(R1,R2)
        print(f"{lab:30s} {mode:6s}| {len(NE):3d} | {crit!s:19s} | {brute!s:21s} | {[(NAME.get(p,p),NAME.get(q,q)) for p,q in NE]}",flush=True)
