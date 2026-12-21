// Exact best-response map and basins over all strategies on the product-automaton state of Section 4:
// state = (public phase of sigma_L, last B action profiles), restricted to the n states reachable from
// (phase 0, all (H,H)); a strategy is one price per reachable state (2^n strategies, n <= 24).
// Best response: greedy policy of Q* against the rival's strategy played eps-greedily.
// Basins: sequential best-response dynamics, uniformly random first mover and initial strategies;
//   basin(x*, f(x*)) = 1/2 P_q[orbit_g(f(q)) ends at x*] + 1/2 P_p[orbit_g(p) ends at x*], g = f o f.
// Usage: autbasins L B lag beta delta eps pL pH a mu
// Output: SUMMARY line with the basin of (sigma_L, sigma_L), collusive basins by punishment length,
//         expected time at (H,H), share of initial pairs not absorbed at a fixed point, smallest action-value gap.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define MAXN 24
static double a=2.0,a0=0.0,mu=0.25,c0=1.0,P[2],qHH;
static int L,B,NB,lag,n;
static int sid[1024],code[MAXN],NXT[MAXN][2][2],SWS[MAXN];
static double R[MAXN][2][2],eps,g,margin_min=1e9;
static double dem(double p1,double p2){double e1=exp((a-p1)/mu),e2=exp((a-p2)/mu),e0=exp(a0/mu);return e1/(e1+e2+e0);}
static inline int swp(int pr){return ((pr&1)<<1)|(pr>>1);}
static int sws_code(int s){int b=s%NB,r=0,m=1;for(int i=0;i<B;i++){r+=swp((b/m)%4)*m;m*=4;}return (s/NB)*NB+r;}
static int nxt_code(int s,int a1,int a2){int ph=s/NB,b=s%NB,pres=(ph==0);
  int ph2=(a1!=pres||a2!=pres)?L:(ph>0?ph-1:0); return ph2*NB+(b*4+2*a1+a2)%NB;}
static inline int act(unsigned st,int s){return (st>>s)&1;}
static double Vw[MAXN];
static unsigned best_response(unsigned opp){
  double Q[MAXN][2],Vn[MAXN];
  for(int it=0;it<100000;it++){double mx=0;
    for(int s=0;s<n;s++){int ao=act(opp,SWS[s]);
      for(int x=0;x<2;x++){double v=0; for(int y=0;y<2;y++){double py=(y==ao)?1-eps/2:eps/2; v+=py*(R[s][x][y]+g*Vw[NXT[s][x][y]]);} Q[s][x]=v;}
      Vn[s]=fmax(Q[s][0],Q[s][1]);}
    for(int s=0;s<n;s++){mx=fmax(mx,fabs(Vn[s]-Vw[s]));Vw[s]=Vn[s];} if(mx<1e-12)break;}
  unsigned br=0; for(int s=0;s<n;s++){ if(Q[s][1]>Q[s][0]) br|=1u<<s; double m=fabs(Q[s][1]-Q[s][0]); if(m<margin_min)margin_min=m;}
  return br;
}
static double time_high(unsigned x,unsigned y){
  double v[MAXN],w[MAXN]; for(int i=0;i<n;i++)v[i]=1.0/n;
  for(int it=0;it<20000;it++){double mx=0; for(int j=0;j<n;j++)w[j]=0;
    for(int s=0;s<n;s++)for(int a1=0;a1<2;a1++)for(int a2=0;a2<2;a2++){
      double p=((a1==act(x,s))?1-eps/2:eps/2)*((a2==act(y,SWS[s]))?1-eps/2:eps/2); w[NXT[s][a1][a2]]+=v[s]*p;}
    for(int j=0;j<n;j++){mx=fmax(mx,fabs(w[j]-v[j]));v[j]=w[j];} if(mx<1e-14)break;}
  double c=0; for(int s=0;s<n;s++) if((code[s]%NB)%4==3) c+=v[s]; return c;
}
static int start;
static int on_path(unsigned x,unsigned y){int s=start; for(int t=0;t<20;t++) s=NXT[s][act(x,s)][act(y,SWS[s])]; return (code[s]%4)==3;}
// low periods after a one-period undercut by firm 1 from the start state; 99 if not back at (H,H) for good
static int punish_len(unsigned x,unsigned y){int s=NXT[start][0][act(y,SWS[start])],non=0,tail=1;
  for(int t=1;t<=40;t++){s=NXT[s][act(x,s)][act(y,SWS[s])]; if(t<=30 && (code[s]%4)!=3) non++; if(t>30 && (code[s]%4)!=3) tail=0;}
  return tail?non:99;}
int main(int argc,char**argv){
  if(argc<11){fprintf(stderr,"usage: autbasins L B lag beta delta eps pL pH a mu\n");return 1;}
  L=atoi(argv[1]); B=atoi(argv[2]); lag=atoi(argv[3]); double beta=atof(argv[4]); g=atof(argv[5]); eps=atof(argv[6]);
  P[0]=atof(argv[7]);P[1]=atof(argv[8]); a=atof(argv[9]); mu=atof(argv[10]); qHH=dem(P[1],P[1]);
  NB=1; for(int i=0;i<B;i++) NB*=4; int NS=(L+1)*NB;
  if(L<1||B<1||lag<0||lag>B||NS>1024){fprintf(stderr,"bad L/B/lag\n");return 1;}
  for(int s=0;s<NS;s++) sid[s]=-1;
  int stk[1024],ns=0; sid[NB-1]=0; code[0]=NB-1; n=1; stk[ns++]=NB-1;
  while(ns){int s=stk[--ns]; for(int x=0;x<2;x++)for(int y=0;y<2;y++){int t=nxt_code(s,x,y);
      if(sid[t]<0){ if(n>=MAXN){fprintf(stderr,"too many reachable states\n");return 1;} sid[t]=n; code[n++]=t; stk[ns++]=t;}}}
  start=0;
  for(int s=0;s<n;s++){ SWS[s]=sid[sws_code(code[s])]; if(SWS[s]<0){fprintf(stderr,"swap not reachable\n");return 1;}
    for(int x=0;x<2;x++)for(int y=0;y<2;y++){ NXT[s][x][y]=sid[nxt_code(code[s],x,y)];
      double q=dem(P[x],P[y]),qr=q; if(lag){int z=((code[s]%NB)/(int)pow(4,lag-1))%4; qr=dem(P[z>>1],P[z&1]);}
      R[s][x][y]=q*(P[x]-(c0-beta*log(qr/qHH)));}}
  unsigned NSTR=1u<<n;
  unsigned *f=malloc(sizeof(unsigned)*NSTR),*gg=malloc(sizeof(unsigned)*NSTR); int *ab=malloc(sizeof(int)*NSTR),*sk=malloc(sizeof(int)*NSTR);
  double *bas=calloc(NSTR,sizeof(double));
  for(int s=0;s<n;s++) Vw[s]=0;
  for(unsigned i=0;i<NSTR;i++){unsigned y=i^(i>>1); f[y]=best_response(y);}   // Gray order: warm starts
  for(unsigned x=0;x<NSTR;x++){gg[x]=f[f[x]]; ab[x]=-2;}
  for(unsigned x=0;x<NSTR;x++){ if(ab[x]!=-2) continue; int m=0; unsigned y=x;
    while(ab[y]==-2){ab[y]=-3; sk[m++]=y; y=gg[y];}
    int res; if(ab[y]==-3) res=(gg[y]==y)?(int)y:-1; else res=ab[y];
    for(int i=0;i<m;i++) ab[sk[i]]=res; }
  for(unsigned q=0;q<NSTR;q++){int r=ab[f[q]]; if(r>=0) bas[r]+=0.5/NSTR;}
  for(unsigned p=0;p<NSTR;p++){int r=ab[p]; if(r>=0) bas[r]+=0.5/NSTR;}
  unsigned SIG=0; for(int s=0;s<n;s++) if(code[s]/NB==0) SIG|=1u<<s;
  double tot=0,coll=0,byL[6]={0},th=0; int neq=0;
  for(unsigned x=0;x<NSTR;x++) if(gg[x]==x && bas[x]>0){ neq++; unsigned y=f[x]; double b=bas[x]; tot+=b; th+=b*time_high(x,y);
      if(on_path(x,y)){coll+=b; int pl=punish_len(x,y); int gi=(pl==99)?5:(pl>=4?4:pl); byL[gi]+=b;} }
  printf("SUMMARY L=%d B=%d lag=%d beta=%.4f states=%d sigma_eq=%d basin_sigma=%.6f basin_collusive=%.6f P1=%.6f P2=%.6f P3=%.6f P4plus=%.6f grim=%.6f expected_timeHigh=%.6f nonconverged=%.6f eq_with_basin=%d min_margin=%.2e\n",
    L,B,lag,beta,n,(f[SIG]==SIG),bas[SIG],coll,byL[1],byL[2],byL[3],byL[4],byL[5],th,1-tot,neq,margin_min);
  return 0;}
