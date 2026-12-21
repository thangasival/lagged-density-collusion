// Model-based sample-batch DQ, memory two (16 states). Reports collusion share and P2-like share.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],dbar,R[16][2][2];
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static unsigned long long rs=88172645463325252ULL;
static inline double U(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
static inline int swp(int pr){return ((pr&1)<<1)|(pr>>1);}
static inline int sws(int s){return 4*swp(s>>2)+swp(s&3);}
static void solve(double rsum[16][2],double cnt[16][2],double tr[16][2][16],double g,double Q[16][2]){
  static double rh[16][2],ph[16][2][16]; double V[16]={0};
  for(int s=0;s<16;s++)for(int x=0;x<2;x++){double n=cnt[s][x]; rh[s][x]=n>0?rsum[s][x]/n:0;
    for(int t=0;t<16;t++) ph[s][x][t]=n>0?tr[s][x][t]/n:1.0/16;}
  for(int it=0;it<6000;it++){double mx=0,Vn[16];
    for(int s=0;s<16;s++){for(int x=0;x<2;x++){double v=rh[s][x];for(int t=0;t<16;t++)v+=g*ph[s][x][t]*V[t];Q[s][x]=v;}Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<16;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-10)break;}
}
int main(int argc,char**argv){
  double beta=atof(argv[1]); int lag=atoi(argv[2]); double g=atof(argv[3]),eps=atof(argv[4]);
  int K=atoi(argv[5]),B=atoi(argv[6]),runs=atoi(argv[7]); P[0]=atof(argv[8]);P[1]=atof(argv[9]); double lam=0.1;
  dbar=dem(P[1],P[1]); rs+=(unsigned long long)(beta*1e6)+lag*7919+K; if(argc>10){ unsigned long long sd=strtoull(argv[10],0,10); rs=88172645463325252ULL^(sd*0x9E3779B97F4A7C15ULL+lag*7919ULL+1ULL); for(int w=0;w<64;w++)U(); }
  for(int s=0;s<16;s++){int l=s&3,x=l>>1,y=l&1;for(int i=0;i<2;i++)for(int j=0;j<2;j++){
    double q=dem(P[i],P[j]),qr=lag?dem(P[x],P[y]):q; R[s][i][j]=q*(P[i]-(c0-beta*log(qr/dbar)));}}
  int coll=0,p2=0,wsls=0,forg=0; double share=0;
  // P2: play H iff last==CC or (last==DD and prev==DD) ; WSLS(mem1 embedded): H iff own==opp in last
  int P2[16],W[16]; for(int s=0;s<16;s++){int l=s&3,pv=s>>2; P2[s]=(l==3)||(l==0&&pv==0); W[s]=((l>>1)==(l&1));}
  for(int r=0;r<runs;r++){
    int pi[2][16]; for(int k=0;k<2;k++)for(int s=0;s<16;s++)pi[k][s]=U()<0.5;
    int s1=(int)(U()*16);
    for(int b=0;b<B;b++){
      static double rsum[2][16][2],cnt[2][16][2],tr[2][16][2][16];
      for(int k=0;k<2;k++)for(int s=0;s<16;s++)for(int x=0;x<2;x++){rsum[k][s][x]=0;cnt[k][s][x]=0;for(int t=0;t<16;t++)tr[k][s][x][t]=0;}
      for(int t=0;t<K;t++){int s2=sws(s1),a1=pi[0][s1],a2=pi[1][s2];
        if(U()<eps)a1=U()<0.5; if(U()<eps)a2=U()<0.5;
        int n1=4*(s1&3)+2*a1+a2,n2=sws(n1);
        rsum[0][s1][a1]+=R[s1][a1][a2];cnt[0][s1][a1]++;tr[0][s1][a1][n1]++;
        rsum[1][s2][a2]+=R[s2][a2][a1];cnt[1][s2][a2]++;tr[1][s2][a2][n2]++; s1=n1;}
      int np[2][16];
      for(int k=0;k<2;k++){double Q[16][2]; solve(rsum[k],cnt[k],tr[k],g,Q); int ok=1;
        for(int s=0;s<16;s++){np[k][s]=Q[s][1]>Q[s][0]; if(Q[s][1-pi[k][s]]>Q[s][pi[k][s]]) ok=0;}
        if(ok||U()<lam) for(int s=0;s<16;s++) np[k][s]=pi[k][s];}
      for(int k=0;k<2;k++)for(int s=0;s<16;s++)pi[k][s]=np[k][s];
    }
    { double M[16][16]={{0}}; for(int st=0;st<16;st++){int st2=sws(st); for(int a1=0;a1<2;a1++)for(int a2=0;a2<2;a2++){double p1=(a1==pi[0][st])?1-eps/2:eps/2, p2=(a2==pi[1][st2])?1-eps/2:eps/2; M[st][4*(st&3)+2*a1+a2]+=p1*p2;}}
      double v[16],w[16]; for(int i=0;i<16;i++)v[i]=1.0/16; for(int it=0;it<20000;it++){for(int j=0;j<16;j++){w[j]=0;for(int i=0;i<16;i++)w[j]+=v[i]*M[i][j];} for(int j=0;j<16;j++)v[j]=w[j];}
      double cc=0; for(int st=0;st<16;st++) if((st&3)==3) cc+=v[st]; share+=cc; }
    int s=15; for(int t=0;t<12;t++){s=4*(s&3)+2*pi[0][s]+pi[1][sws(s)];} if((s&3)==3){coll++; int st=15; int a1=0,a2=pi[1][sws(st)]; st=4*(st&3)+2*a1+a2; int back=0; for(int t=0;t<12;t++){st=4*(st&3)+2*pi[0][st]+pi[1][sws(st)]; if((st&3)==3){back=1;break;}} forg+=back;}
    // classify by on-path response to a unilateral deviation from CC,CC: count punishment length
    int isP2=1,isW=1; for(int k=0;k<2;k++)for(int q=0;q<16;q++){ if(pi[k][q]!=P2[q]) isP2=0; if(pi[k][q]!=W[q]) isW=0;}
    p2+=isP2; wsls+=isW;
  }
  printf("%.4f %d coll=%.4f forgiving=%.4f timeshareHH=%.4f\n",beta,lag,(double)coll/runs,(double)forg/runs,share/runs); return 0;}
