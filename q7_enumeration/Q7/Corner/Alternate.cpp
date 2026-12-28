// Alternate checker adapted from Seams.cpp and CornerAudit.cpp in the Q7 census.
// The 122 seed graphs are from the earlier census. Main.cpp does not read them.
#ifdef NDEBUG
#error Assertions must be enabled
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <set>
using namespace std;
using U=uint32_t; using L=uint64_t;
using Five=array<uint8_t,32>; using Six=array<uint8_t,64>;
using Dir=array<U,5>;

int wt(U x){return __builtin_popcount(x);}
int add(int x,int i,int s){return x+(x>>i<<i)+(s<<i);}
int del(int x,int i){return (x&((1<<i)-1))|((x>>(i+1))<<i);}
int edgecount(const Five& g){int n=0;for(auto v:g)n+=wt(v&31);return n/2;}
struct Face{Five near,far;};
Face split(const Six& g,int i,int s){
    Face a;
    for(int x=0;x<32;x++){
        int y=add(x,i,s);
        a.near[x]=del(g[y],i);
        a.far[x]=del(g[y^(1<<i)],i)|((g[y]>>i&1)<<5);
    }
    return a;
}
struct Perm{Five to,from;};
Perm perm5[120];int pIndex[32768];
int code(const array<int,5>& t){
    int k=0;for(int j:t)k=k*8+j;return k;
}
void init(){
    array<int,5> a{0,1,2,3,4};int k=0;
    do{
        pIndex[code(a)]=k;auto &p=perm5[k++];
        for(int x=0;x<32;x++){
            int y=0;for(int i=0;i<5;i++)y|=(x>>i&1)<<a[i];
            p.to[x]=y;p.from[y]=x;
        }
    }while(next_permutation(a.begin(),a.end()));
}
struct View{int v,k;};
// Order origins by degree. Order coordinates by direction size, incidence
// at the chosen origin and neighbour degree. Try every tie in each ordering.
Five standard(const Five& a,vector<View>& views){
    Five best;best.fill(255);views.clear();
    int lo=6;array<int,5> d{};
    for(int m:a){lo=min(lo,wt(m));for(int j=0;j<5;j++)d[j]+=m>>j&1;}
    for(int v=0;v<32;v++)if(wt(a[v])==lo){
        array<int,5> key{},o{0,1,2,3,4};
        for(int i:o)key[i]=16*d[i]+8*(a[v]>>i&1)+wt(a[v^(1<<i)]);
        sort(o.begin(),o.end(),[&](int i,int j){return key[i]<key[j];});
        auto dfs=[&](auto& self,int t)->void{
            if(t==5){
                int k=pIndex[code(o)];auto &p=perm5[k];int x=0;
                while(x<32&&best[x]==p.from[a[v^p.to[x]]])x++;
                if(x<32){
                    if(best[x]<p.from[a[v^p.to[x]]])return;
                    views.clear();
                    for(;x<32;x++)best[x]=p.from[a[v^p.to[x]]];
                }
                views.push_back({v,k});return;
            }
            for(int j=t;j<5&&key[o[j]]==key[o[t]];j++){
                swap(o[t],o[j]);self(self,t+1);swap(o[t],o[j]);
            }
        }; dfs(dfs,0);
    }
    assert(!views.empty());return best;
}
Five normFar(const Five& r,View u){
    Five b; auto &p=perm5[u.k];
    for(int x=0;x<32;x++){int v=r[u.v^p.to[x]];b[x]=p.from[v&31]|(v&32);}
    return b;
}
struct Plane{
    Dir e{};U m=0;
    Plane()=default;
    Plane(const Five& r,View u){
        auto &p=perm5[u.k];
        for(int x=0;x<32;x++){
            int y=u.v^p.to[x],b=p.to[r[x]&31];
            if(r[x]&32)m|=U(1)<<y;
            for(int i=0;i<5;i++)if((b>>i&1)&&!(y>>i&1))e[i]|=U(1)<<y;
        }
    }
    L profile()const{L n=0;for(int i=4;i>=0;i--)n=n*256+wt(e[i]);return n;}
};
struct Group{L dirs;int c;vector<Plane> plane;};
struct Stock{array<vector<Five>,3> ext;array<vector<Group>,3> bags;};
struct Opening{Stock* stock;View u;};
struct Core{Six h; int size,aut=0;array<Opening,12> port;};
vector<Core> cores;
map<Five,Stock> dict;
auto start=chrono::steady_clock::now();
double sec(){return chrono::duration<double>(chrono::steady_clock::now()-start).count();}
void indexHigh(){
    vector<View> views;
    for(int e:{132}){
        ifstream in("seeds.bin",ios::binary);assert(in);
        Six h;while(in.read((char*)h.data(),64)){
            Core H{h,e,0,{}};pair<Five,Five> smallest;bool first=true;
            // A marked oriented facet and one of its five-frames fix a unique
            // six-frame, so the multiplicity of the least pair is |Aut(H)|.
            for(int a=0;a<12;a++){
                auto f=split(h,a/2,a%2);auto k=standard(f.near,views);
                auto &D=dict[k];H.port[a]={&D,views[0]};
                for(auto u:views){
                    auto b=normFar(f.far,u);
                    D.ext[e-130].push_back(b);auto label=make_pair(k,b);
                    if(first||label<smallest){smallest=label;first=false;H.aut=0;}
                    H.aut+=(label==smallest);
                }
            }
            assert(H.aut>0&&46080%H.aut==0);cores.push_back(H);
        }assert(in.eof()&&in.gcount()==0);
    }
    for(auto&[k,D]:dict)for(auto&v:D.ext){
        sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());
    }
    assert(cores.size()==122);
}
using Graph7=array<unsigned char,128>;
int pc(L x){return __builtin_popcountll(x);}
struct Check{
    L group[7]{},universe=0;
    int fixed[7]{},n=0;
    vector<L> nogood;
    // Seven direction intervals and an eighth interval on the sum.
    L sets[8]{};
    int lo[8]{},hi[8]{};
    bool dfs(L yes,L no)const{
        for(;;){
            if(yes&no)return false;
            L before=yes|no;
            for(int i=0;i<8;i++){
                L free=sets[i]&~(yes|no);
                int taken=pc(sets[i]&yes);
                if(taken>hi[i] || taken+pc(free)<lo[i])return false;
                if(taken==hi[i])no|=free;
                if(taken+pc(free)==lo[i])yes|=free;
            }
            for(L m:nogood)if(!(m&no)){
                L z=m&~yes;
                if(!z)return false;
                if((z&(z-1))==0)no|=z;
            }
            if((yes|no)==before)break;
        }
        L free=universe&~(yes|no);
        if(!free)return true;
        L z=free&-free;
        return dfs(yes|z,no)||dfs(yes,no|z);
    }
    void prepare(const Graph7& g,int normals,int opposite){
        // Unknown iff at least one endpoint lies in the opposite three-cube.
        assert(wt(normals)==4&&!(opposite&~normals));
        L var[128][7]{};
        for(int x=0;x<128;x++)for(int j=0;j<7;j++)if(!(x>>j&1)){
            int y=x^(1<<j);
            if((x&normals)==opposite||(y&normals)==opposite){
                L bit=L(1)<<n++;
                var[x][j]=var[y][j]=bit;group[j]|=bit;universe|=bit;
            }else{
                assert(((g[x]^g[y])&(1<<j))==0);
                fixed[j]+=g[x]>>j&1;
            }
        }
        assert(n==44);
        for(int x=0;x<128;x++)for(int i=0;i<7;i++)for(int j=0;j<i;j++)if(!(x&((1<<i)|(1<<j)))){
            L m=0;bool absent=false;
            auto addSide=[&](int v,int d){
                if(var[v][d])m|=var[v][d];
                else if(!(g[v]>>d&1))absent=true;
            };
            addSide(x,i);addSide(x,j);addSide(x^(1<<i),j);addSide(x^(1<<j),i);
            if(!absent){assert(m);nogood.push_back(m);}
        }
    }
    bool possible(int normals,int total,int otherMinimum){
        int used=0;
        for(int j=0;j<7;j++){
            used+=fixed[j];
            sets[j]=group[j];
            bool chosen=normals>>j&1;
            lo[j]=(chosen?43:otherMinimum)-fixed[j];
            hi[j]=(chosen?43:64)-fixed[j];
        }
        sets[7]=universe;
        lo[7]=total-used;
        hi[7]=44;
        return dfs(0,0);
    }
};
struct Patch{
    int k,side;
    Graph7 g{};
    bool fits(const Patch& b)const{
        int both=127^(1<<k)^(1<<b.k);
        for(int x=64;x<128;x++)if((x>>k&1)==side&&(x>>b.k&1)==b.side)
            if((g[x]^b.g[x])&both)return false;
        return true;
    }
};
int direct(){
    int count=0;array<int,4> win{};
    for(auto& h:cores)if(h.size==132){
        vector<Patch> faces[6];
        for(int k=0;k<6;k++)for(int side=0;side<2;side++){
            auto o=h.port[2*k+side];
            for(const auto& e:o.stock->ext[2]){
                Patch p{k,side};auto& perm=perm5[o.u.k];
                for(int x=0;x<64;x++)if((x>>k&1)==side){
                    int v=perm.from[del(x,k)^o.u.v];
                    int bits=e[v];
                    if(bits&32){p.g[x]|=64;p.g[x+64]|=64;}
                    for(int d=0;d<5;d++)if(bits>>d&1){
                        int axis=__builtin_ctz(perm.to[1<<d]);
                        p.g[x+64]|=1<<(axis+(axis>=k));
                    }
                }
                faces[k].push_back(p);
            }
        }
        for(int i=0;i<6;i++)for(int j=0;j<i;j++)for(int k=0;k<j;k++)
          for(const Patch& x:faces[i])for(const Patch& y:faces[j])if(x.fits(y))
            for(const Patch& z:faces[k])if(z.fits(x)&&z.fits(y)){
                Graph7 full{};
                for(int v=0;v<128;v++)
                    full[v]=(v<64?h.h[v]:0)|x.g[v]|y.g[v]|z.g[v];
                int norms=64|(1<<i)|(1<<j)|(1<<k);
                int opposite=norms^((x.side<<i)|(y.side<<j)|(z.side<<k));
                for(int axis:{6,i,j,k}){
                    int total=0;
                    for(int v=0;v<128;v++)if((v^opposite)>>axis&1)total+=wt(full[v]&~(1<<axis));
                    assert(total==264);
                }
                ++count;
                Check t;
                t.prepare(full,norms,opposite);
                win[0]+=t.possible(norms,304,0);
                win[1]+=t.possible(norms,303,0);
                win[2]+=t.possible(norms,302,43);
                win[3]+=t.possible(norms,301,43);
            }
    }
    cout<<"Independent frames "<<count<<"\n"
        <<"Unrestricted, at least 304 / 303: "<<win[0]<<" / "<<win[1]<<"\n"
        <<"Minimum 43, at least 302 / 301: "<<win[2]<<" / "<<win[3]<<"\n";
    assert(count==5886 && !win[0] && win[1] && !win[2] && win[3]);
    return count;
}
int main(){init();indexHigh();direct();}
