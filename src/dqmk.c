// Model-based sample-batch Decentralized Q-learning with memory M (1..3) and cost lag k (0..M), two prices.
// State = last M action profiles (own, rival), so the lag buffer is part of the state whenever k <= M (Markov).
// Usage: dqmk M lag beta delta eps K batches runs pL pH a mu seed
// Output: coll (final pair stays at (H,H) for 12 periods from all-(H,H)), forgiving (coll and returns to (H,H)
//         within 12 periods after a one-period undercut by firm 1), timeHigh (long-run share of (H,H) under eps-greedy
//         play of the final pair).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define MAXS 64
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],qHH,R[MAXS][2][2];
static int M,NS,lag;
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static unsigned long long rs=88172645463325252ULL;
static inline double U(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
static inline int swp(int pr){return ((pr&1)<<1)|(pr>>1);}
static int sws(int s){int r=0,m=1;for(int i=0;i<M;i++){r+=swp((s/m)%4)*m;m*=4;}return r;}
static inline int nxt(int s,int a1,int a2){return (s*4+2*a1+a2)%NS;}
static inline int digit(int s,int i){int m=1;for(int j=0;j<i;j++)m*=4;return (s/m)%4;} // i=0: last profile
static void solve(double rsum[][2],double cnt[][2],double tr[][2][MAXS],double g,double Q[][2]){
  static double rh[MAXS][2],ph[MAXS][2][MAXS]; double V[MAXS]={0},Vn[MAXS];
  for(int s=0;s<NS;s++)for(int x=0;x<2;x++){double n=cnt[s][x]; rh[s][x]=n>0?rsum[s][x]/n:0;
    for(int t=0;t<NS;t++) ph[s][x][t]=n>0?tr[s][x][t]/n:1.0/NS;}
  for(int it=0;it<8000;it++){double mx=0;
    for(int s=0;s<NS;s++){for(int x=0;x<2;x++){double v=rh[s][x];for(int t=0;t<NS;t++)if(ph[s][x][t]>0)v+=g*ph[s][x][t]*V[t];Q[s][x]=v;}Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<NS;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-10)break;}
}
int main(int argc,char**argv){
  if(argc<14){fprintf(stderr,"usage: dqmk M lag beta delta eps K batches runs pL pH a mu seed\n");return 1;}
  M=atoi(argv[1]); lag=atoi(argv[2]); double beta=atof(argv[3]),g=atof(argv[4]),eps=atof(argv[5]);
  int K=atoi(argv[6]),B=atoi(argv[7]),runs=atoi(argv[8]); P[0]=atof(argv[9]);P[1]=atof(argv[10]); a=atof(argv[11]); mu=atof(argv[12]);
  unsigned long long sd=strtoull(argv[13],0,10); double lam=0.1;
  if(M<1||M>3||lag<0||lag>M){fprintf(stderr,"need 1<=M<=3, 0<=lag<=M\n");return 1;}
  NS=1; for(int i=0;i<M;i++) NS*=4;
  rs=88172645463325252ULL^(sd*0x9E3779B97F4A7C15ULL+lag*7919ULL+M*104729ULL+1ULL); for(int w=0;w<64;w++)U();
  qHH=dem(P[1],P[1]);
  for(int s=0;s<NS;s++)for(int i=0;i<2;i++)for(int j=0;j<2;j++){
    double q=dem(P[i],P[j]),qr=q; if(lag){int z=digit(s,lag-1); qr=dem(P[z>>1],P[z&1]);}
    R[s][i][j]=q*(P[i]-(c0-beta*log(qr/qHH)));}
  int coll=0,forg=0; double share=0; int HHs=NS-1;
  static double rsum[2][MAXS][2],cnt[2][MAXS][2],tr[2][MAXS][2][MAXS];
  for(int r=0;r<runs;r++){
    int pi[2][MAXS]; for(int k=0;k<2;k++)for(int s=0;s<NS;s++)pi[k][s]=U()<0.5;
    int s1=(int)(U()*NS);
    for(int b=0;b<B;b++){
      for(int k=0;k<2;k++)for(int s=0;s<NS;s++)for(int x=0;x<2;x++){rsum[k][s][x]=0;cnt[k][s][x]=0;for(int t=0;t<NS;t++)tr[k][s][x][t]=0;}
      for(int t=0;t<K;t++){int s2=sws(s1),a1=pi[0][s1],a2=pi[1][s2];
        if(U()<eps)a1=U()<0.5;
        if(U()<eps)a2=U()<0.5;
        int n1=nxt(s1,a1,a2),n2=sws(n1);
        rsum[0][s1][a1]+=R[s1][a1][a2];cnt[0][s1][a1]++;tr[0][s1][a1][n1]++;
        rsum[1][s2][a2]+=R[s2][a2][a1];cnt[1][s2][a2]++;tr[1][s2][a2][n2]++; s1=n1;}
      int np[2][MAXS];
      for(int k=0;k<2;k++){double Q[MAXS][2]; solve(rsum[k],cnt[k],tr[k],g,Q); int ok=1;
        for(int s=0;s<NS;s++){np[k][s]=Q[s][1]>Q[s][0]; if(Q[s][1-pi[k][s]]>Q[s][pi[k][s]]) ok=0;}
        if(ok||U()<lam) for(int s=0;s<NS;s++) np[k][s]=pi[k][s];}
      for(int k=0;k<2;k++)for(int s=0;s<NS;s++)pi[k][s]=np[k][s];
    }
    { static double Mx[MAXS][MAXS]; for(int i=0;i<NS;i++)for(int j=0;j<NS;j++)Mx[i][j]=0;
      for(int st=0;st<NS;st++){int st2=sws(st); for(int a1=0;a1<2;a1++)for(int a2=0;a2<2;a2++){
        double p1=(a1==pi[0][st])?1-eps/2:eps/2, p2=(a2==pi[1][st2])?1-eps/2:eps/2; Mx[st][nxt(st,a1,a2)]+=p1*p2;}}
      double v[MAXS],w[MAXS]; for(int i=0;i<NS;i++)v[i]=1.0/NS;
      for(int it=0;it<20000;it++){for(int j=0;j<NS;j++){w[j]=0;for(int i=0;i<NS;i++)w[j]+=v[i]*Mx[i][j];} for(int j=0;j<NS;j++)v[j]=w[j];}
      double cc=0; for(int st=0;st<NS;st++) if(digit(st,0)==3) cc+=v[st]; share+=cc; }
    int s=HHs; for(int t=0;t<12;t++) s=nxt(s,pi[0][s],pi[1][sws(s)]);
    if(digit(s,0)==3){coll++; int st=nxt(HHs,0,pi[1][sws(HHs)]); int back=0;
      for(int t=0;t<12;t++){st=nxt(st,pi[0][st],pi[1][sws(st)]); if(digit(st,0)==3){back=1;break;}} forg+=back;}
  }
  printf("M=%d lag=%d beta=%.4f coll=%.4f forgiving=%.4f timeHigh=%.4f\n",M,lag,beta,(double)coll/runs,(double)forg/runs,share/runs);
  return 0;}
