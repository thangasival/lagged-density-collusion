// Diagnostic version of dqasync (asynchronous batches, memory one) for the mechanism behind high WSLS shares.
// mode 0: the learner of dqasync.
// mode 1: oracle-current: at each update the firm adopts the exact eps-best response to the rival's current policy.
// mode 2: oracle-mixture: the exact eps-best response to the rival as it played during the batch, i.e. a stationary
//         randomized rival whose probability of p_H in each state is the time-weighted share of the batch in which
//         the rival's policy prescribed p_H there (then eps-greedy). This isolates batches that span a rival switch.
// mode 3: oracle-visits: as mode 2 but each state's share is weighted by the firm's visits to that state, which is
//         what the firm's estimated model actually averages over.
// Both oracles keep the learner's rule: no switch if the current policy is already a best response, inertia eta.
// Usage: dqasyncdiag beta lag delta eps K batches runs pL pH a mu jitter async seed mode
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],dbar,R[4][2][2];
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static unsigned long long rs=88172645463325252ULL;
static inline double U(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
static inline int sw(int s){return ((s&1)<<1)|(s>>1);}
static void solve(double rsum[4][2],double cnt[4][2],double tr[4][2][4],double g,double Q[4][2]){
  double V[4]={0},rh[4][2],ph[4][2][4];
  for(int s=0;s<4;s++)for(int x=0;x<2;x++){double n=cnt[s][x]; rh[s][x]=n>0?rsum[s][x]/n:0;
    for(int t=0;t<4;t++) ph[s][x][t]=n>0?tr[s][x][t]/n:0.25;}
  for(int it=0;it<5000;it++){double Vn[4],mx=0;
    for(int s=0;s<4;s++){for(int x=0;x<2;x++){double v=rh[s][x];for(int t=0;t<4;t++)v+=g*ph[s][x][t]*V[t];Q[s][x]=v;}Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<4;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-10)break;}
}
static int exact_br(const double ph[4],double g,double eps,int br[4],int cur[4]){ // ph[s]: rival's P(p_H) in my state s
  double V[4]={0},Q[4][2];
  for(int it=0;it<100000;it++){double Vn[4],mx=0;
    for(int s=0;s<4;s++){double pH=ph[s]*(1-eps/2)+(1-ph[s])*eps/2;
      for(int x=0;x<2;x++){Q[s][x]=pH*(R[s][x][1]+g*V[2*x+1])+(1-pH)*(R[s][x][0]+g*V[2*x]);} Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<4;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-13)break;}
  int ok=1; for(int s=0;s<4;s++){br[s]=Q[s][1]>Q[s][0]; if(Q[s][1-cur[s]]>Q[s][cur[s]]) ok=0;} return ok;}
int main(int argc,char**argv){
  double beta=atof(argv[1]); int lag=atoi(argv[2]); double g=atof(argv[3]),eps=atof(argv[4]);
  int K=atoi(argv[5]),B=atoi(argv[6]),runs=atoi(argv[7]); P[0]=atof(argv[8]);P[1]=atof(argv[9]);
  double lam=0.1; a=atof(argv[10]); mu=atof(argv[11]); double jit=atof(argv[12]); int async=atoi(argv[13]);
  dbar=dem(P[1],P[1]); rs+=(unsigned long long)(beta*1e6)+lag*7919+K+async*104729; if(argc>14){ unsigned long long sd=strtoull(argv[14],0,10); rs=88172645463325252ULL^(sd*0x9E3779B97F4A7C15ULL+lag*7919ULL+1ULL); for(int w=0;w<64;w++)U(); }
  for(int s=0;s<4;s++){int x=s>>1,y=s&1;for(int i=0;i<2;i++)for(int j=0;j<2;j++){
    double q=dem(P[i],P[j]),qr=lag?dem(P[x],P[y]):q; R[s][i][j]=q*(P[i]-(c0-beta*log(qr/dbar)));}}
  int MODE=argc>15?atoi(argv[15]):0; int coll=0,wsls=0;
  for(int r=0;r<runs;r++){
    int pi[2][4]; for(int k=0;k<2;k++)for(int s=0;s<4;s++)pi[k][s]=U()<0.5;
    int Kk[2]; long cntdown[2];
    for(int k=0;k<2;k++){Kk[k]=async?(int)(K*(1.0+jit*(2*U()-1))):K;}
    cntdown[0]=Kk[0]; cntdown[1]=async?(long)(U()*K)+Kk[1]:Kk[1];   // firm 2 starts at a random offset
    double rsum[2][4][2]={{{0}}},cnt[2][4][2]={{{0}}},tr[2][4][2][4]={{{{0}}}},mix[2][4]={{0}},len[2]={0},mixv[2][4]={{0}},vis[2][4]={{0}};
    long T=(long)B*K; int s1=(int)(U()*4);
    for(long t=0;t<T;t++){
      int s2=sw(s1),a1=pi[0][s1],a2=pi[1][s2];
      if(U()<eps)a1=U()<0.5; if(U()<eps)a2=U()<0.5;
      int n1=2*a1+a2,n2=sw(n1);
      rsum[0][s1][a1]+=R[s1][a1][a2];cnt[0][s1][a1]++;tr[0][s1][a1][n1]++;
      rsum[1][s2][a2]+=R[s2][a2][a1];cnt[1][s2][a2]++;tr[1][s2][a2][n2]++;
      for(int k=0;k<2;k++){len[k]++; for(int q=0;q<4;q++) mix[k][q]+=pi[1-k][sw(q)];}   // rival's prescription in my state q
      mixv[0][s1]+=pi[1][s2]; vis[0][s1]++; mixv[1][s2]+=pi[0][s1]; vis[1][s2]++;
      s1=n1;
      int snap[2][4]; for(int k=0;k<2;k++)for(int q=0;q<4;q++) snap[k][q]=pi[k][q];
      for(int k=0;k<2;k++){ if(--cntdown[k]==0){
        double Q[4][2]; int ok=1,np[4];
        if(MODE==0){ solve(rsum[k],cnt[k],tr[k],g,Q);
          for(int s=0;s<4;s++){np[s]=Q[s][1]>Q[s][0]; if(Q[s][1-pi[k][s]]>Q[s][pi[k][s]]) ok=0;} }
        else { double ph[4]; for(int q=0;q<4;q++) ph[q]= MODE==1 ? snap[1-k][sw(q)] : MODE==2 ? mix[k][q]/len[k] : (vis[k][q]>0? mixv[k][q]/vis[k][q] : snap[1-k][sw(q)]);
          ok=exact_br(ph,g,eps,np,pi[k]); }
        len[k]=0; for(int q=0;q<4;q++){mix[k][q]=0;mixv[k][q]=0;vis[k][q]=0;}
        if(!(ok||U()<lam)) for(int s=0;s<4;s++) pi[k][s]=np[s];
        for(int s=0;s<4;s++)for(int x=0;x<2;x++){rsum[k][s][x]=0;cnt[k][s][x]=0;for(int z=0;z<4;z++)tr[k][s][x][z]=0;}
        if(async) Kk[k]=(int)(K*(1.0+jit*(2*U()-1)));      // fresh batch length each time
        cntdown[k]=Kk[k]; } }
    }
    int s=3; for(int t=0;t<8;t++) s=2*pi[0][s]+pi[1][sw(s)]; if(s==3)coll++;
    int w=1,W[4]={1,0,0,1}; for(int k=0;k<2;k++)for(int q=0;q<4;q++) if(pi[k][q]!=W[q]) w=0; wsls+=w;
  }
  printf("%.4f %d async=%d mode=%d coll=%.4f WSLS=%.4f\n",beta,lag,async,MODE,(double)coll/runs,(double)wsls/runs); return 0;}
