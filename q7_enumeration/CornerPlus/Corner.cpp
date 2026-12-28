// Four adjacent 132-edge facets of Q7. Standalone C++17. No shared generation code.
// Test all local choices at each of the eight unexposed vertices. Only then fill Q3.
#ifdef NDEBUG
#error This checker requires assertions
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
using namespace std;
using byte_=unsigned char;
using F=array<byte_,64>; using Key=array<byte_,32>; using G=array<byte_,128>;
int wt(int x){return __builtin_popcount((unsigned)x);}
int pos(int x,int i,int a){return (x&((1<<i)-1)) | ((x>>i)<<(i+1)) | (a<<i);}
int drop(int x,int i){return (x&((1<<i)-1)) | ((x>>(i+1))<<i);}
Key side(const F& x,int i,int a){
 Key r{}; for(int k=0;k<32;k++)r[k]=drop(x[pos(k,i,a)],i); return r;
}
template<size_t n> void check(const array<byte_,n>& g,int m){
 int c=0;
 for(int x=0;x<(int)n;x++){
   assert(g[x]<n); c+=wt(g[x]);
   for(int i=1;i<(int)n;i*=2)if(g[x]&i){
     assert(g[x^i]&i);
     for(int j=1;j<i;j*=2)if(g[x]&j)assert(!(g[x^j]&i)||!(g[x^i]&j));
   }
 }assert(c==2*m);
}
// The anchor at bit 6 = 0 is fixed. Build literal, labelled 132-edge graphs
// whose bottom half is an exact match for an anchor side. Dedup by actual bytes.
map<Key,set<F>> joinIndex;
void build(const vector<F>& reps){
 for(auto& f:reps)for(int j=0;j<6;j++)for(int a=0;a<2;a++)joinIndex[side(f,j,a)];
 array<int,6> p={0,1,2,3,4,5};
 do{
   F table{};for(int x=1;x<64;x++)table[x]=table[x&(x-1)]|(1<<p[__builtin_ctz(x)]);
   for(auto& f:reps){
     F h{};for(int x=0;x<64;x++)h[table[x]]=table[f[x]];
     for(int z=0;z<64;z++){
       Key s{};for(int x=0;x<32;x++)s[x]=h[x^z]&31;
       auto it=joinIndex.find(s);if(it==joinIndex.end())continue;
       F w{};for(int x=0;x<64;x++)w[x]=h[x^z]; it->second.insert(w);
     }
   }
 }while(next_permutation(p.begin(),p.end()));
 size_t entries=0;
 for(auto& kv:joinIndex)for(auto& f:kv.second){check(f,132);entries++;}
 cout<<"anchor interfaces "<<joinIndex.size()<<", distinct labelled extensions "<<entries<<endl;
}
struct Cube {
 int edge[8][8]{}, axes[3]{};
 int possible[4096]{}, maxEdges[4096]{}, all=0;
 vector<int> exact;
 Cube(){
  for(int i=0;i<3;i++)for(int x=0;x<8;x++)if(!(x>>i&1)){
    int y=x^(1<<i);edge[x][y]=edge[y][x]=1<<all++;axes[i]|=edge[x][y];
  }
  assert(all==12);
  for(int m=0;m<4096;m++){
    bool good=true;
    for(int x=0;x<8;x++)for(int i:{1,2,4})for(int j:{1,2,4})if(i<j&&!(x&(i|j))){
      int sq=edge[x][x^i]|edge[x][x^j]|edge[x^i][x^i^j]|edge[x^j][x^i^j];
      if((m&sq)==sq)good=false;
    }
    if(good){exact.push_back(m);possible[m]=1;maxEdges[m]=wt(m);}
    for(int y=m;y;y&=y-1)maxEdges[m]=max(maxEdges[m],maxEdges[m^(y&-y)]);
  }
  assert(exact.size()==2902&&maxEdges[4095]==9);
 }
}cube;
struct Solve{
 int r[4]{},minInside[3]{},inside,mask[8]{},ord[8]{},parallel[8][8]{};
 vector<int> allowed[8];
 long long nodes=0, leaves=0;
 int base[7]{};
 int avail[9]{};
 // x=0..7 are the hidden vertices. The last four coordinates point into the known faces.
 Solve(const G& g,const array<int,7>& p,int flip){
   int v[8]{};
   for(int x=0;x<8;x++){
     v[x]=flip;for(int a=0;a<3;a++)if(x>>a&1)v[x]^=1<<p[a];
   }
   int exposed=0;
   for(int x=0;x<128;x++)for(int j=0;j<7;j++)if(!(x>>p[j]&1)&&(g[x]>>p[j]&1)){
     base[j]++;exposed++;
   }
   for(int a=0;a<4;a++)r[a]=43-base[3+a];
   for(int i=0;i<3;i++)minInside[i]=max(0,43-base[i]);
   inside=304-exposed-r[0]-r[1]-r[2]-r[3];
   for(int x=0;x<8;x++){
     ord[x]=x;
     for(int m=0;m<16;m++){
       bool good=true;
       for(int i=0;i<4;i++)if(m>>i&1)for(int j=0;j<i;j++)if(m>>j&1){
         int a=1<<p[3+i],b=1<<p[3+j];
         if((g[v[x]^a]&b)&&(g[v[x]^b]&a))good=false;
       }
       if(good)allowed[x].push_back(m);
     }
     for(int h=0;h<3;h++){
       int y=x^(1<<h);
       for(int a=0;a<4;a++)if(g[v[x]^(1<<p[3+a])]>>p[h]&1)parallel[x][y]|=1<<a;
     }
   }
   sort(ord,ord+8,[&](int a,int b){return make_pair(allowed[a].size(),a)<make_pair(allowed[b].size(),b);});
   for(int t=7;t>=0;t--){
     int best=0;for(int m:allowed[ord[t]])best=max(best,wt(m));
     avail[t]=avail[t+1]+best;
   }
 }
 // Once spokes at both ends are chosen, every inner edge is either permitted or forbidden.
 // A table gives the largest square-free subgraph of the remaining Q3.
 // mode 0 ignores inner edges, mode 1 only counts those not blocked by mixed
 // squares, mode 2 enforces square-freeness inside, mode 3 also enforces minima.
 bool search(int t,int remain,int mode){
   const bool enforceMinimum = (mode==3);
   nodes++;
   if(mode==1 && wt(remain)<inside)return false;
   if(mode>=2 && cube.maxEdges[remain]<inside)return false;
   if(enforceMinimum)for(int a=0;a<3;a++)if(wt(remain&cube.axes[a])<minInside[a])return false;
   int sum=0,need=0,ban=0;
   for(int a=0;a<4;a++){
     if(r[a]<0||r[a]>8-t)return false;
     sum+=r[a]; if(r[a]==8-t)need|=1<<a; if(!r[a])ban|=1<<a;
   }
   if(sum>avail[t])return false;
   if(t==8){
     leaves++;
     if(!enforceMinimum)return true;
     for(int m:cube.exact)if(wt(m)==inside&&(m&remain)==m){
       bool ok=true;for(int a=0;a<3;a++)if(wt(m&cube.axes[a])<minInside[a])ok=false;
       if(ok)return true;
     }
     return false;
   }
   int x=ord[t];
   for(int m:allowed[x])if((m&need)==need&&!(m&ban)){
     int pool=remain;
     for(int k=0;k<t;k++){
       int y=ord[k]; if(m&mask[y]&parallel[x][y])pool&=~cube.edge[x][y];
     }
     for(int a=0;a<4;a++)r[a]-=(m>>a)&1;
     mask[x]=m;
     bool ans=search(t+1,pool,mode);
     for(int a=0;a<4;a++)r[a]+=(m>>a)&1;
     if(ans)return true;
   }
   return false;
 }
 bool solve(int mode){return inside>=0&&search(0,4095,mode);}
};
long long frames=0,yes=0,loose=0,visited=0,leaves=0,spokes=0,capacity=0;
map<int,long long> byInside,byLoose;
void extend(G g,int t,const array<int,7>&p,int flip,const F& anchor){
 if(t==3){
   for(int x=0;x<128;x++)for(int j=0;j<7;j++)assert(((g[x]^g[x^(1<<j)])&(1<<j))==0);
   frames++; Solve z(g,p,flip); byInside[z.inside]++;
   // The four chosen sides must be complete and have the prescribed cardinality.
   for(int a=3;a<7;a++){
     int n=0;for(int x=0;x<128;x++)if(((x^flip)>>p[a]&1))n+=wt(g[x]&~(1<<p[a]));
     assert(n==264);
   }
   if(z.solve(0))spokes++;
   if(z.solve(1))capacity++;
   z.nodes=z.leaves=0;
   if(z.solve(2)){loose++;byLoose[z.inside]++;if(z.solve(3))yes++;}
   visited+=z.nodes;leaves+=z.leaves;return;
 }
 int i=p[3+t],a=1-(flip>>i&1);
 auto& choices=joinIndex.at(side(anchor,i,a));
 // Edges belonging to an already glued hyperplane must agree at both endpoints.
 int earlier=0;for(int l=3;l<3+t;l++)earlier|=1<<p[l];
 for(auto& w:choices){
   G next=g;bool ok=true;
   for(int y=0;y<64;y++){
     int x=pos(y,i,a),mask=pos(w[y],i,0);
     int shared=(x^flip)&earlier;
     int prev=shared? (127&~((shared&(shared-1))?0:shared)) : 0;
     if((g[x]^mask)&prev&~(1<<i)){ok=false;break;}
     next[x]|=mask;
   }
   if(ok)extend(next,t+1,p,flip,anchor);
 }
}
int main(int argc,char**argv){
 assert(argc==3);
 ifstream in(argv[1],ios::binary);assert(in);vector<F> reps;F h{};
 while(in.read((char*)h.data(),64)){check(h,132);reps.push_back(h);}
 assert(in.eof()&&!in.gcount()&&reps.size()==122);
 build(reps);
 for(auto& f:reps){
   G g{};copy(f.begin(),f.end(),g.begin());
   for(int d=0;d<64;d++)if(wt(d)==3)for(int b=d;;b=(b-1)&d){
     array<int,7> p{};int u=0,v=3;
     for(int i=0;i<6;i++)p[(d>>i&1)?v++:u++]=i;
     p[6]=6;extend(g,0,p,b|64,f);
     if(!b)break;
   }
 }
 cout<<"frames "<<frames<<", visited "<<visited<<", leaves "<<leaves<<", relaxed "<<loose<<", original "<<yes<<endl;
 for(auto [i,n]:byInside)cout<<"inner edges "<<i<<", frames "<<n<<", relaxed feasible "<<byLoose[i]<<endl;
 cout<<"Spokes only "<<spokes<<", inner edge capacity "<<capacity<<endl;
 assert(frames==5886&&loose==0&&yes==0&&spokes==39&&capacity==0);
 // Positive controls from the 19 known 43-minimum orbits. Hide every corner of every
 // set of four minimum directions, regardless of the side sizes.
 ifstream ctl(argv[2]);assert(ctl);string s;int rows=0,tests=0;
 while(ctl>>s){
   assert(s.size()==112);G g{};int k=0;
   for(int j=0;j<7;j++)for(int x=0;x<128;x++)if(!(x>>j&1)){
     if(stoi(s.substr(k/4,1),nullptr,16)&(8>>(k%4))){g[x]|=1<<j;g[x^(1<<j)]|=1<<j;} k++;
   }
   check(g,304);int D=0;
   for(int j=0;j<7;j++){
     int c=0;for(int x=0;x<128;x++)c+=g[x]>>j&1;
     if(c<86){D=0;break;}if(c==86)D|=1<<j;
   }
   if(!D)continue;
   rows++;
   for(int d=D;d;d=(d-1)&D)if(wt(d)==4)for(int b=d;;b=(b-1)&d){
     array<int,7> p{};int u=0,v=3;G erased{};
     for(int j=0;j<7;j++)p[(d>>j&1)?v++:u++]=j;
     for(int x=0;x<128;x++)if(((x^b)&d))for(int j=0;j<7;j++)if(((x^(1<<j)^b)&d))erased[x]|=g[x]&(1<<j);
     Solve z(erased,p,b);for(int mode=0;mode<=3;mode++)assert(z.solve(mode));tests++;
     if(!b)break;
   }
 }
 cout<<"Positive controls recovered "<<tests<<" from "<<rows<<" orbits"<<endl;
 assert(rows==19&&tests==304);
}
