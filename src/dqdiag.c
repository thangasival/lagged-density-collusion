// Diagnostic version of dqm2 (memory one, two prices) for the gap between the learner and the exact basin.
// mode 0: the learner of dqm2 (unvisited state-action pairs: zero reward, uniform transitions).
// mode 1: oracle: the estimated greedy policy is replaced by the exact eps-best response (infinite-batch limit).
// mode 2: the learner with a neutral prior: an unvisited (s,a) takes the other action's estimates in that state.
// Also reports, over all updates of mode 0/2, how often the estimated greedy action differs from the exact best
// response, by state, and how often the estimated pair (s, a) behind a wrong choice had fewer than 5 visits.
// Usage: dqdiag beta lag delta eps K batches runs pL pH tol eta a mu seed mode
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],dbar,R[4][2][2];
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static unsigned long long rs=88172645463325252ULL;
static inline double U(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
static inline int sw(int s){return ((s&1)<<1)|(s>>1);}
static int MODE=0;
static void solve(double rsum[4][2],double cnt[4][2],double tr[4][2][4],double g,double Q[4][2]){
  double V[4]={0},rh[4][2],ph[4][2][4];
  for(int s=0;s<4;s++)for(int x=0;x<2;x++){double n=cnt[s][x]; rh[s][x]=n>0?rsum[s][x]/n:0;
    for(int t=0;t<4;t++) ph[s][x][t]=n>0?tr[s][x][t]/n:0.25;
    if(MODE==2 && n==0 && cnt[s][1-x]>0){double m=cnt[s][1-x]; rh[s][x]=rsum[s][1-x]/m;
      // same rival behaviour; own action x moves to profile (x, rival)
      for(int t=0;t<4;t++) ph[s][x][t]=0; for(int t=0;t<4;t++) ph[s][x][2*x+(t&1)]+=tr[s][1-x][t]/m;}}
  for(int it=0;it<5000;it++){double Vn[4],mx=0;
    for(int s=0;s<4;s++){for(int x=0;x<2;x++){double v=rh[s][x];for(int t=0;t<4;t++)v+=g*ph[s][x][t]*V[t];Q[s][x]=v;}
      Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<4;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-10)break;}
}
static int exact_br(int opp,double g,double eps,int br[4]){  // eps-greedy opponent strategy opp (bits by state)
  double V[4]={0},Q[4][2];
  for(int it=0;it<100000;it++){double Vn[4],mx=0;
    for(int s=0;s<4;s++){int ao=(opp>>sw(s))&1; for(int x=0;x<2;x++){double v=0; for(int y=0;y<2;y++){double py=(y==ao)?1-eps/2:eps/2; v+=py*(R[s][x][y]+g*V[2*x+y]);} Q[s][x]=v;}
      Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<4;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-13)break;}
  int b=0; for(int s=0;s<4;s++){br[s]=Q[s][1]>Q[s][0]; b|=br[s]<<s;} return b;}
int main(int argc,char**argv){
  double beta=atof(argv[1]); int lag=atoi(argv[2]); double g=atof(argv[3]),eps=atof(argv[4]);
  int K=atoi(argv[5]),B=atoi(argv[6]),runs=atoi(argv[7]); P[0]=atof(argv[8]);P[1]=atof(argv[9]);
  double tol=atof(argv[10]),lam=atof(argv[11]); a=atof(argv[12]); mu=atof(argv[13]); dbar=dem(P[1],P[1]); rs+=(unsigned long long)(beta*1e6)+lag*7919+K; if(argc>14){ unsigned long long sd=strtoull(argv[14],0,10); rs=88172645463325252ULL^(sd*0x9E3779B97F4A7C15ULL+lag*7919ULL+1ULL); for(int w=0;w<64;w++)U(); }
  for(int s=0;s<4;s++){int x=s>>1,y=s&1;for(int i=0;i<2;i++)for(int j=0;j<2;j++){
    double q=dem(P[i],P[j]),qr=lag?dem(P[x],P[y]):q; R[s][i][j]=q*(P[i]-(c0-beta*log(qr/dbar)));}}
  if(argc>15) MODE=atoi(argv[15]);
  int BR[16][4]; for(int o=0;o<16;o++) exact_br(o,g,eps,BR[o]);
  long nupd=0,nwrong[4]={0},nrare[4]={0},nst[4]={0};
  int coll=0,wsls=0;
  for(int r=0;r<runs;r++){
    int pi[2][4]; for(int k=0;k<2;k++)for(int s=0;s<4;s++)pi[k][s]=U()<0.5;
    int s1=(int)(U()*4);
    for(int b=0;b<B;b++){
      double rsum[2][4][2]={{{0}}},cnt[2][4][2]={{{0}}},tr[2][4][2][4]={{{{0}}}};
      for(int t=0;t<K;t++){int s2=sw(s1),a1=pi[0][s1],a2=pi[1][s2];
        if(U()<eps)a1=U()<0.5; if(U()<eps)a2=U()<0.5;
        int n1=2*a1+a2,n2=sw(n1);
        rsum[0][s1][a1]+=R[s1][a1][a2]; cnt[0][s1][a1]++; tr[0][s1][a1][n1]++;
        rsum[1][s2][a2]+=R[s2][a2][a1]; cnt[1][s2][a2]++; tr[1][s2][a2][n2]++;
        s1=n1;}
      int newpi[2][4];
      for(int k=0;k<2;k++){double Q[4][2]; solve(rsum[k],cnt[k],tr[k],g,Q); int ok=1;
        int opp=0; for(int s=0;s<4;s++) opp|=pi[1-k][s]<<s;
        for(int s=0;s<4;s++){newpi[k][s]=Q[s][1]>Q[s][0];
          if(MODE==1){ newpi[k][s]=BR[opp][s]; Q[s][BR[opp][s]]=1; Q[s][1-BR[opp][s]]=0; }
          else { nst[s]++; if(newpi[k][s]!=BR[opp][s]){ nwrong[s]++; if(cnt[k][s][BR[opp][s]]<5||cnt[k][s][1-BR[opp][s]]<5) nrare[s]++; } }
          if(Q[s][1-pi[k][s]]>Q[s][pi[k][s]]+tol) ok=0;}
        nupd++;
        if(ok||U()<lam) for(int s=0;s<4;s++) newpi[k][s]=pi[k][s];}
      for(int k=0;k<2;k++)for(int s=0;s<4;s++)pi[k][s]=newpi[k][s];
    }
    int s=3; for(int t=0;t<8;t++){s=2*pi[0][s]+pi[1][sw(s)];} if(s==3)coll++;
    int w=1; int W[4]={1,0,0,1}; for(int k=0;k<2;k++)for(int q=0;q<4;q++) if(pi[k][q]!=W[q]) w=0; wsls+=w;
  }
  printf("beta=%.4f lag=%d K=%d mode=%d coll=%.4f wsls=%.4f",beta,lag,K,MODE,(double)coll/runs,(double)wsls/runs);
  if(MODE!=1) for(int s=0;s<4;s++) printf(" wrong%d=%.5f rare%d=%.3f",s,nst[s]?(double)nwrong[s]/nst[s]:0,s,nwrong[s]?(double)nrare[s]/nwrong[s]:0);
  printf("\n"); return 0;}
