// Exact best-response map and basins of attraction for memory-two strategies (16 states, 2^16 strategies per firm),
// two prices, lagged density cost with lag k in {0,1,2} (the lag buffer is part of the memory-two state).
// Best response: greedy policy of Q* against the rival's strategy played eps-greedily (as in ldc.model.best_response).
// Basins: sequential best-response dynamics with a uniformly random first mover from uniformly random initial
// strategies (Meylahn 2025, 2026). With unique best responses f, player-1 strategies follow the orbit of g = f o f, so
//   basin(x*, f(x*)) = 1/2 P_q[orbit_g(f(q)) ends at x*] + 1/2 P_p[orbit_g(p) ends at x*].
// Usage: m2basins beta lag delta eps pL pH a mu
// Output: one line per equilibrium with basin > 0 or collusive: x y basin timeHigh punishLen onPathCollusive,
//         then a summary line.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define NS 16
#define NSTR 65536
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],qHH,R[NS][2][2];
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static inline int swp(int pr){return ((pr&1)<<1)|(pr>>1);}
static inline int sws(int s){return 4*swp(s>>2)+swp(s&3);}
static inline int nxt(int s,int a1,int a2){return 4*(s&3)+2*a1+a2;}
static inline int act(int strat,int s){return (strat>>s)&1;}
static double eps,g;
static int f[NSTR];
static double margin_min=1e9;
static int best_response(int opp){
  // opponent's action prob in my state s: opponent plays act(opp, sws(s)) with prob 1-eps/2
  double V[NS]={0},Vn[NS],Q[NS][2];
  for(int it=0;it<20000;it++){double mx=0;
    for(int s=0;s<NS;s++){int ao=act(opp,sws(s));
      for(int x=0;x<2;x++){double v=0; for(int y=0;y<2;y++){double py=(y==ao)?1-eps/2:eps/2; v+=py*(R[s][x][y]+g*V[nxt(s,x,y)]);} Q[s][x]=v;}
      Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<NS;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-13)break;}
  int br=0; for(int s=0;s<NS;s++){ if(Q[s][1]>Q[s][0]) br|=1<<s; double m=fabs(Q[s][1]-Q[s][0]); if(m<margin_min)margin_min=m;}
  return br;
}
static double time_high(int x,int y){
  double Mx[NS][NS]={{0}}; for(int st=0;st<NS;st++){int st2=sws(st); for(int a1=0;a1<2;a1++)for(int a2=0;a2<2;a2++){
    double p1=(a1==act(x,st))?1-eps/2:eps/2, p2=(a2==act(y,st2))?1-eps/2:eps/2; Mx[st][nxt(st,a1,a2)]+=p1*p2;}}
  double v[NS],w[NS]; for(int i=0;i<NS;i++)v[i]=1.0/NS;
  for(int it=0;it<20000;it++){for(int j=0;j<NS;j++){w[j]=0;for(int i=0;i<NS;i++)w[j]+=v[i]*Mx[i][j];} for(int j=0;j<NS;j++)v[j]=w[j];}
  double cc=0; for(int st=0;st<NS;st++) if((st&3)==3) cc+=v[st]; return cc;
}
// response to a one-period undercut by firm 1 from (HH,HH): punishment length = number of non-(H,H) periods among the
// next 24; returns 99 if play has not settled back at (H,H) for the last 8 of 32 periods (no forgiveness).
static int punish_len(int x,int y){int st=nxt(15,0,act(y,sws(15))),non=0,tail=1;
  for(int t=1;t<=32;t++){st=nxt(st,act(x,st),act(y,sws(st))); if(t<=24 && (st&3)!=3) non++; if(t>24 && (st&3)!=3) tail=0;}
  return tail? non : 99;}
static int on_path(int x,int y){int st=15; for(int t=0;t<16;t++) st=nxt(st,act(x,st),act(y,sws(st))); return (st&3)==3;}
int main(int argc,char**argv){
  if(argc<9){fprintf(stderr,"usage: m2basins beta lag delta eps pL pH a mu\n");return 1;}
  double beta=atof(argv[1]); int lag=atoi(argv[2]); g=atof(argv[3]); eps=atof(argv[4]);
  P[0]=atof(argv[5]);P[1]=atof(argv[6]); a=atof(argv[7]); mu=atof(argv[8]); qHH=dem(P[1],P[1]);
  for(int s=0;s<NS;s++)for(int i=0;i<2;i++)for(int j=0;j<2;j++){
    double q=dem(P[i],P[j]),qr=q; int z=-1; if(lag==1) z=s&3; else if(lag==2) z=s>>2;
    if(z>=0) qr=dem(P[z>>1],P[z&1]);
    R[s][i][j]=q*(P[i]-(c0-beta*log(qr/qHH)));}
  for(int y=0;y<NSTR;y++) f[y]=best_response(y);
  static int gg[NSTR],absorb[NSTR]; for(int x=0;x<NSTR;x++){gg[x]=f[f[x]]; absorb[x]=-2;}
  // absorb[x] = fixed point of g reached from x, or -1 if the orbit ends in a cycle of length > 1
  static int stack[NSTR];
  for(int x=0;x<NSTR;x++){ if(absorb[x]!=-2) continue; int n=0,y=x;
    while(absorb[y]==-2){ absorb[y]=-3; stack[n++]=y; y=gg[y]; }
    int res; if(absorb[y]==-3){ res = (gg[y]==y)? y : -1; } else res=absorb[y];
    for(int i=0;i<n;i++) absorb[stack[i]]=res; }
  static double bas[NSTR]; for(int x=0;x<NSTR;x++) bas[x]=0;
  for(int q=0;q<NSTR;q++){int r=absorb[f[q]]; if(r>=0) bas[r]+=0.5/NSTR;}
  for(int p=0;p<NSTR;p++){int r=absorb[p]; if(r>=0) bas[r]+=0.5/NSTR;}
  double tot=0,coll=0,forg=0,thw=0,nonconv,byL[5]={0}; int neq=0,ncoll=0;
  // WSLS embedded at memory two: H iff own and rival matched in the last profile
  int W=0; for(int s=0;s<NS;s++){int l=s&3; if((l>>1)==(l&1)) W|=1<<s;}
  for(int x=0;x<NSTR;x++) if(gg[x]==x){ neq++; int y=f[x]; double b=bas[x]; tot+=b;
      int op=on_path(x,y); double th=time_high(x,y); int pl=punish_len(x,y);
      if(op){ncoll++; coll+=b; if(pl<99 && pl>=1) forg+=b; int gi=(pl==99)?4:(pl>=3?3:pl); byL[gi]+=b;} thw+=b*th;
      if(getenv("M2_VERBOSE")) printf("EQ x=%d y=%d basin=%.6f timeHigh=%.4f punishLen=%d onPath=%d wsls=%d\n",x,y,b,th,pl,op,(x==W&&y==W)); }
  nonconv=1-tot;
  printf("SUMMARY beta=%.4f lag=%d equilibria=%d collusive_eq=%d basin_collusive=%.6f basin_forgiving=%.6f L0=%.6f L1=%.6f L2=%.6f L3plus=%.6f grim=%.6f expected_timeHigh=%.6f nonconverged=%.6f min_margin=%.2e wsls_is_eq=%d\n",
         beta,lag,neq,ncoll,coll,forg,byL[0],byL[1],byL[2],byL[3],byL[4],thw,nonconv,margin_min,(f[W]==W));
  return 0;}
