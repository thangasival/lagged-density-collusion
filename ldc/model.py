"""Logit duopoly with a density-dependent unit cost and memory-one strategies (two prices)."""
import numpy as np, itertools
from scipy.optimize import minimize_scalar, brentq
S=[(0,0),(0,1),(1,0),(1,1)]                 # (own,opp) last actions; 0=low price, 1=high price
SW=[0,2,1,3]                                 # index of swapped state
STR=list(itertools.product((0,1),repeat=4))  # strategy: action per own-perspective state
NAME={(0,0,0,0):'AllD',(1,0,0,1):'WSLS',(0,0,0,1):'GT',(0,1,0,1):'TFT'}
class Game:
    def __init__(s,a=2.0,a0=0.0,mu=0.25,c0=1.0):
        s.a,s.a0,s.mu,s.c0=a,a0,mu,c0
        d=lambda p1,p2: np.exp((a-p1)/mu)/(np.exp((a-p1)/mu)+np.exp((a-p2)/mu)+np.exp(a0/mu))
        s.d=d
        # Bertrand-Nash and joint-profit prices (constant cost c0)
        br=lambda p2: minimize_scalar(lambda p:-d(p,p2)*(p-c0),bounds=(c0,c0+5),method='bounded').x
        pn=c0+0.3
        for _ in range(200): pn=br(pn)
        pm=minimize_scalar(lambda p:-d(p,p)*(p-c0),bounds=(c0,c0+5),method='bounded').x
        s.P=[pn,pm]; s.dbar=d(pm,pm)
    def R(s,b,mode):
        """R[si,a1,a2]: player-1 reward in state si (own perspective)."""
        R=np.zeros((4,2,2))
        for si,(x,y) in enumerate(S):
            for a1 in (0,1):
                for a2 in (0,1):
                    q=s.d(s.P[a1],s.P[a2])
                    qref=s.d(s.P[x],s.P[y]) if mode=='lag' else q
                    R[si,a1,a2]=q*(s.P[a1]-(s.c0-b*np.log(qref/s.dbar)))
        return R
def nxt(si,a1,a2): return S.index((a1,a2))
def best_response(pi2,R,g,eps):
    # opponent plays pi2 eps-greedily (from its perspective = swapped state); P1 computes Q* (Q-learning target)
    pr2=np.zeros((4,2))
    for si in range(4):
        a=pi2[SW[si]]; pr2[si,a]+=1-eps/2; pr2[si,1-a]+=eps/2
    V=np.zeros(4)
    for _ in range(20000):
        Q=np.array([[sum(pr2[si,a2]*(R[si,a1,a2]+g*V[nxt(si,a1,a2)]) for a2 in (0,1)) for a1 in (0,1)] for si in range(4)])
        Vn=Q.max(1)
        if np.abs(Vn-V).max()<1e-12: break
        V=Vn
    return tuple(int(Q[i,1]>Q[i,0]) for i in range(4)), np.abs(Q[:,1]-Q[:,0]).min()
def analyze(G,b,g,eps,mode):
    R=G.R(b,mode)
    BR={pi:best_response(pi,R,g,eps)[0] for pi in STR}
    NE=[(p,q) for p in STR for q in STR if BR[q]==p and BR[p]==q]
    idx={pq:i for i,pq in enumerate(itertools.product(STR,STR))}; n=len(idx); T=np.zeros((n,n))
    for (p,q),i in idx.items():
        T[i,idx[(BR[q],q)]]+=.5; T[i,idx[(p,BR[p])]]+=.5
    dist=np.ones(n)/n@np.linalg.matrix_power(T,1024)
    def coop(p,q):
        si=3
        for _ in range(8): si=nxt(si,p[si],q[SW[si]])
        return si==3
    basin={f"{NAME.get(p,p)}/{NAME.get(q,q)}":dist[idx[(p,q)]] for p,q in NE if dist[idx[(p,q)]]>1e-9}
    coll=sum(dist[idx[(p,q)]] for p,q in NE if coop(p,q))
    return dict(NE=NE,BR=BR,basin=basin,coll=coll,brW=NAME.get(BR[(1,0,0,1)],str(BR[(1,0,0,1)])))
