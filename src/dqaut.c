// Model-based sample-batch Decentralized Q-learning on the product-automaton state of Section 4:
// state = (public punishment phase of sigma_L, last B action profiles). The phase restarts at L after any departure
// from sigma_L's prescription, exactly as in the theory, so sigma_L ("price high iff phase 0") is representable.
// The cost lag k <= B reads the buffer. Usage: dqaut L B lag beta delta eps K batches runs pL pH a mu seed
// Output: sigmaL (both policies equal sigma_L in every reachable state), coll (final pair stays at (H,H) for 12 periods from all-(H,H)), forgiving (coll and returns to (H,H)
//         within 12 periods after a one-period undercut by firm 1), timeHigh (long-run share of (H,H) under eps-greedy
//         play of the final pair).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define MAXS 256
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],qHH,R[MAXS][2][2];
static int M,NS,lag,LP,NB;
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static unsigned long long rs=88172645463325252ULL;
static inline double U(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
static inline int swp(int pr){return ((pr&1)<<1)|(pr>>1);}
static int sws(int s){int b=s%NB,r=0,m=1;for(int i=0;i<M;i++){r+=swp((b/m)%4)*m;m*=4;}return (s/NB)*NB+r;}
static inline int nxt(int s,int a1,int a2){int ph=s/NB,b=s%NB,pres=(ph==0);
  int ph2=(a1!=pres||a2!=pres)?LP:(ph>0?ph-1:0); return ph2*NB+(b*4+2*a1+a2)%NB;}
static inline int digit(int s,int i){int m=1;for(int j=0;j<i;j++)m*=4;return ((s%NB)/m)%4;} // i=0: last profile
// Estimated MDP: the next state is determined by the executed own action and the rival's action, so transition
// counts are kept per rival action (sparse), and value iteration costs O(NS) per sweep.
static int NX[MAXS][2][2];
static void solve(double rsum[][2],double cnt[][2],double tr[][2][2],double g,double Q[][2]){
  static double rh[MAXS][2],ph[MAXS][2][2]; double V[MAXS]={0},Vn[MAXS];
  for(int s=0;s<NS;s++)for(int x=0;x<2;x++){double n=cnt[s][x]; rh[s][x]=n>0?rsum[s][x]/n:0;
    for(int y=0;y<2;y++) ph[s][x][y]=n>0?tr[s][x][y]/n:0.5;}
  for(int it=0;it<8000;it++){double mx=0;
    for(int s=0;s<NS;s++){for(int x=0;x<2;x++){double v=rh[s][x];for(int y=0;y<2;y++)v+=g*ph[s][x][y]*V[NX[s][x][y]];Q[s][x]=v;}Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<NS;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-10)break;}
}
int main(int argc,char**argv){
  if(argc<15){fprintf(stderr,"usage: dqaut L B lag beta delta eps K batches runs pL pH a mu seed\n");return 1;}
  LP=atoi(argv[1]); M=atoi(argv[2]); lag=atoi(argv[3]); double beta=atof(argv[4]),g=atof(argv[5]),eps=atof(argv[6]);
  int K=atoi(argv[7]),B=atoi(argv[8]),runs=atoi(argv[9]); P[0]=atof(argv[10]);P[1]=atof(argv[11]); a=atof(argv[12]); mu=atof(argv[13]);
  unsigned long long sd=strtoull(argv[14],0,10); double lam=0.1;
  NB=1; for(int i=0;i<M;i++) NB*=4; NS=(LP+1)*NB;
  if(LP<1||M<1||M>3||lag<0||lag>M||NS>MAXS){fprintf(stderr,"need L>=1, 1<=B<=3, 0<=lag<=B, (L+1)4^B<=256\n");return 1;}
  rs=88172645463325252ULL^(sd*0x9E3779B97F4A7C15ULL+lag*7919ULL+(M*131+LP)*104729ULL+1ULL); for(int w=0;w<64;w++)U();
  qHH=dem(P[1],P[1]);
  for(int s=0;s<NS;s++)for(int i=0;i<2;i++)for(int j=0;j<2;j++){
    double q=dem(P[i],P[j]),qr=q; if(lag){int z=digit(s,lag-1); qr=dem(P[z>>1],P[z&1]);}
    R[s][i][j]=q*(P[i]-(c0-beta*log(qr/qHH)));}
  int coll=0,forg=0,sig=0; double share=0; int HHs=NB-1; // phase 0, all (H,H)
  static double rsum[2][MAXS][2],cnt[2][MAXS][2],tr[2][MAXS][2][2];
  for(int q=0;q<NS;q++)for(int x=0;x<2;x++)for(int y=0;y<2;y++) NX[q][x][y]=nxt(q,x,y);
  // reachable states from (phase 0, all (H,H)) under arbitrary profiles: sigma_L is compared on these only
  static int reach[MAXS],stk[MAXS]; int ns=0; for(int q=0;q<NS;q++)reach[q]=0; reach[NB-1]=1; stk[ns++]=NB-1;
  while(ns){int q=stk[--ns]; for(int x=0;x<2;x++)for(int y=0;y<2;y++){int t=NX[q][x][y]; if(!reach[t]){reach[t]=1;stk[ns++]=t;}}}
  for(int r=0;r<runs;r++){
    int pi[2][MAXS]; for(int k=0;k<2;k++)for(int s=0;s<NS;s++)pi[k][s]=U()<0.5;
    int s1=(int)(U()*NS);
    for(int b=0;b<B;b++){
      for(int k=0;k<2;k++)for(int s=0;s<NS;s++)for(int x=0;x<2;x++){rsum[k][s][x]=0;cnt[k][s][x]=0;tr[k][s][x][0]=tr[k][s][x][1]=0;}
      for(int t=0;t<K;t++){int s2=sws(s1),a1=pi[0][s1],a2=pi[1][s2];
        if(U()<eps)a1=U()<0.5;
        if(U()<eps)a2=U()<0.5;
        int n1=nxt(s1,a1,a2),n2=sws(n1);
        rsum[0][s1][a1]+=R[s1][a1][a2];cnt[0][s1][a1]++;tr[0][s1][a1][a2]++;
        rsum[1][s2][a2]+=R[s2][a2][a1];cnt[1][s2][a2]++;tr[1][s2][a2][a1]++; s1=n1; (void)n2;}
      int np[2][MAXS];
      for(int k=0;k<2;k++){double Q[MAXS][2]; solve(rsum[k],cnt[k],tr[k],g,Q); int ok=1;
        for(int s=0;s<NS;s++){np[k][s]=Q[s][1]>Q[s][0]; if(Q[s][1-pi[k][s]]>Q[s][pi[k][s]]) ok=0;}
        if(ok||U()<lam) for(int s=0;s<NS;s++) np[k][s]=pi[k][s];}
      for(int k=0;k<2;k++)for(int s=0;s<NS;s++)pi[k][s]=np[k][s];
    }
    { double v[MAXS],w[MAXS],pp[MAXS][4]; int nn[MAXS][4];
      for(int st=0;st<NS;st++){int st2=sws(st); for(int a1=0;a1<2;a1++)for(int a2=0;a2<2;a2++){
        pp[st][2*a1+a2]=((a1==pi[0][st])?1-eps/2:eps/2)*((a2==pi[1][st2])?1-eps/2:eps/2); nn[st][2*a1+a2]=nxt(st,a1,a2);}}
      for(int i=0;i<NS;i++)v[i]=1.0/NS;
      for(int it=0;it<20000;it++){double mx=0; for(int j=0;j<NS;j++)w[j]=0;
        for(int i=0;i<NS;i++)for(int c=0;c<4;c++) w[nn[i][c]]+=v[i]*pp[i][c];
        for(int j=0;j<NS;j++){mx=fmax(mx,fabs(w[j]-v[j]));v[j]=w[j];} if(mx<1e-14)break;}
      double cc=0; for(int st=0;st<NS;st++) if(digit(st,0)==3) cc+=v[st]; share+=cc; }
    int s=HHs; for(int t=0;t<12;t++) s=nxt(s,pi[0][s],pi[1][sws(s)]);
    {int isS=1; for(int k=0;k<2;k++)for(int q=0;q<NS;q++) if(reach[q] && pi[k][q]!=(q/NB==0)) isS=0; sig+=isS;}
    if(digit(s,0)==3){coll++; int st=nxt(HHs,0,pi[1][sws(HHs)]); int back=0;
      for(int t=0;t<12;t++){st=nxt(st,pi[0][st],pi[1][sws(st)]); if(digit(st,0)==3){back=1;break;}} forg+=back;}
  }
  printf("L=%d B=%d lag=%d beta=%.4f coll=%.4f forgiving=%.4f timeHigh=%.4f sigmaL=%.4f\n",LP,M,lag,beta,(double)coll/runs,(double)forg/runs,share/runs,(double)sig/runs);
  return 0;}
