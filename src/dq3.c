// Model-based sample-batch DQ, three prices, memory one (9 states, 3 actions). Static vs lagged density.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[3],qHH,R[9][3][3];
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static unsigned long long rs=88172645463325252ULL;
static inline double U(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (rs>>11)*(1.0/9007199254740992.0);}
static inline int sw(int s){return 3*(s%3)+s/3;}
static void solve(double rsum[9][3],double cnt[9][3],double tr[9][3][9],double g,double Q[9][3]){
  double V[9]={0},rh[9][3],ph[9][3][9];
  for(int s=0;s<9;s++)for(int x=0;x<3;x++){double n=cnt[s][x]; rh[s][x]=n>0?rsum[s][x]/n:0; for(int t=0;t<9;t++)ph[s][x][t]=n>0?tr[s][x][t]/n:1.0/9;}
  for(int it=0;it<5000;it++){double Vn[9],mx=0;
    for(int s=0;s<9;s++){double m=-1e9;for(int x=0;x<3;x++){double v=rh[s][x];for(int t=0;t<9;t++)v+=g*ph[s][x][t]*V[t];Q[s][x]=v;if(v>m)m=v;}Vn[s]=m;}
    for(int s=0;s<9;s++){mx=fmax(mx,fabs(Vn[s]-V[s]));V[s]=Vn[s];} if(mx<1e-10)break;}
}
int main(int argc,char**argv){
  double beta=atof(argv[1]); int lag=atoi(argv[2]); double g=atof(argv[3]),eps=atof(argv[4]);
  int K=atoi(argv[5]),B=atoi(argv[6]),runs=atoi(argv[7]); a=atof(argv[8]); mu=atof(argv[9]); P[0]=atof(argv[10]); P[2]=atof(argv[11]); P[1]=(P[0]+P[2])/2;
  unsigned long long seed=atoi(argv[12]); double lam=0.1; qHH=dem(P[2],P[2]);
  rs=88172645463325252ULL^(seed*0x9E3779B97F4A7C15ULL+lag*7919ULL+1ULL); for(int w=0;w<64;w++)U(); /* explicit seed, not derived from beta */
  for(int s=0;s<9;s++){int x=s/3,y=s%3; for(int i=0;i<3;i++)for(int j=0;j<3;j++){double q=dem(P[i],P[j]),qr=lag?dem(P[x],P[y]):q; R[s][i][j]=q*(P[i]-(c0-beta*log(qr/qHH)));}}
  int W3[9]; for(int s=0;s<9;s++) W3[s]=(s==8||s==0)?2:0;
  int w3=0; double share=0;
  for(int r=0;r<runs;r++){
    int pi[2][9]; for(int k=0;k<2;k++)for(int s=0;s<9;s++)pi[k][s]=(int)(U()*3);
    int s1=(int)(U()*9);
    for(int b=0;b<B;b++){
      double rsum[2][9][3]={{{0}}},cnt[2][9][3]={{{0}}},tr[2][9][3][9]={{{{0}}}};
      for(int t=0;t<K;t++){int s2=sw(s1),a1=pi[0][s1],a2=pi[1][s2];
        if(U()<eps)a1=(int)(U()*3); if(U()<eps)a2=(int)(U()*3);
        int n1=3*a1+a2,n2=sw(n1);
        rsum[0][s1][a1]+=R[s1][a1][a2];cnt[0][s1][a1]++;tr[0][s1][a1][n1]++;
        rsum[1][s2][a2]+=R[s2][a2][a1];cnt[1][s2][a2]++;tr[1][s2][a2][n2]++; s1=n1;}
      int np[2][9];
      for(int k=0;k<2;k++){double Q[9][3]; solve(rsum[k],cnt[k],tr[k],g,Q); int ok=1;
        for(int s=0;s<9;s++){int bx=0;for(int x=1;x<3;x++)if(Q[s][x]>Q[s][bx])bx=x; np[k][s]=bx; if(Q[s][bx]>Q[s][pi[k][s]]) ok=0;}
        if(ok||U()<lam) for(int s=0;s<9;s++) np[k][s]=pi[k][s];}
      for(int k=0;k<2;k++)for(int s=0;s<9;s++)pi[k][s]=np[k][s];
    }
    int w=1; for(int k=0;k<2;k++)for(int s=0;s<9;s++) if(pi[k][s]!=W3[s]) w=0; w3+=w;
    // long-run share at (pM,pM) under eps play
    double M[9][9]={{0}}; for(int s=0;s<9;s++){int s2=sw(s); for(int a1=0;a1<3;a1++)for(int a2=0;a2<3;a2++){double p1=(a1==pi[0][s])?1-eps+eps/3:eps/3,p2=(a2==pi[1][s2])?1-eps+eps/3:eps/3; M[s][3*a1+a2]+=p1*p2;}}
    double v[9],u[9]; for(int i=0;i<9;i++)v[i]=1.0/9; for(int it=0;it<20000;it++){for(int j=0;j<9;j++){u[j]=0;for(int i=0;i<9;i++)u[j]+=v[i]*M[i][j];} for(int j=0;j<9;j++)v[j]=u[j];}
    share+=v[8];
  }
  printf("%.4f %d W3=%.4f timeHigh=%.4f\n",beta,lag,(double)w3/runs,share/runs); return 0;}
