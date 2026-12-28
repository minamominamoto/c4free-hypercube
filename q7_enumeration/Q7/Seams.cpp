// Independent cofacial count. C++17. Uses only the six-cube catalogues as input.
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
constexpr L ones=0x0101010101ULL;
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
    for(int e:{132,131}){
        ifstream in("private/q6-"+to_string(e)+".bin",ios::binary);assert(in);
        Six h;while(in.read((char*)h.data(),64)){
            Core H{h,e};pair<Five,Five> smallest;bool first=true;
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
    L n=0;for(auto&[k,D]:dict)for(auto&v:D.ext){
        sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());n+=v.size();
    }
    assert(cores.size()==12236&&dict.size()==11515&&n==250090);
    cerr<<"high "<<cores.size()<<" faces "<<dict.size()<<" extensions "<<n<<" seconds "<<sec()<<endl;
}
constexpr U low[5]={0x55555555,0x33333333,0x0f0f0f0f,0x00ff00ff,0x0000ffff};
U change(U a,int j){return ((a&low[j])<<(1<<j))|((a&~low[j])>>(1<<j));}
L chooseN[33][33]{};
void binom(){
    for(int n=0;n<=32;n++){chooseN[n][0]=1;for(int k=1;k<=n;k++)chooseN[n][k]=chooseN[n-1][k]+chooseN[n-1][k-1];}
}
// Count size-r independent sets. Delete a vertex or take it and remove its neighbours.
// A disjoint greedy matching provides only an upper bound, never a completion.
L countIS(const Dir& E,U avail,int r){
    int z=wt(avail);if(r>z)return 0;if(!r)return 1;
    U f=avail,noniso=0;int slack=z-r;
    for(int i=0;i<5;i++){
        U pairs=E[i]&f&(f>>(1<<i));
        if((slack-=wt(pairs))<0)return 0;
        noniso|=pairs;f^=pairs|(pairs<<(1<<i));
    }
    if(!noniso)return chooseN[z][r];
    int v=__builtin_ctz(noniso);U bit=U(1)<<v,nb=0;
    for(int j=0;j<5;j++)if((E[j]>>(v&~(1<<j)))&1)nb|=U(1)<<(v^(1<<j));
    avail^=bit;
    return countIS(E,avail,r)+countIS(E,avail&~nb,r-1);
}
// All possible maps from a stored canonical five-face to a specified five-face.
struct Table{
    U D[4][256]{};
    U operator()(U z)const{return D[0][z&255]|D[1][z>>8&255]|D[2][z>>16&255]|D[3][z>>24];}
}tab[120][32];
void tables(){
    for(int k=0;k<120;k++)for(int v=0;v<32;v++)for(int s=0;s<4;s++)for(int b=1;b<256;b++)
        tab[k][v].D[s][b]=tab[k][v].D[s][b&(b-1)]|(U(1)<<(v^perm5[k].to[8*s+__builtin_ctz(b)]));
}
void lowStock(){
    // We never need to orient a 130-edge side unless its known section
    // is also present in some high facet. Exact five-face labels, no hash equality.
    ifstream in("private/q6-130.bin",ios::binary);assert(in);Six g;int n=0;vector<View> views;
    while(in.read((char*)g.data(),64)){
        ++n;for(int i=0;i<6;i++)for(int s=0;s<2;s++){
            auto f=split(g,i,s);auto k=standard(f.near,views);auto it=dict.find(k);
            if(it!=dict.end())for(auto u:views)it->second.ext[0].push_back(normFar(f.far,u));
        }
    }
    assert(in.eof()&&in.gcount()==0&&n==1311829);
    cerr<<"low indexed "<<n<<" seconds "<<sec()<<endl;
}
void materialize(){
    L total=0;
    for(auto& [k,D]:dict)for(int s=0;s<3;s++){
        auto& a=D.ext[s];
        if(s==0){sort(a.begin(),a.end());a.erase(unique(a.begin(),a.end()),a.end());}
        total+=a.size();map<pair<L,int>,vector<Plane>> occ;
        for(auto& b:a){Plane x(b,{0,0});occ[{x.profile(),wt(x.m)}].push_back(x);}
        vector<Five>().swap(a);
        for(auto&[j,w]:occ)D.bags[s].push_back({j.first,j.second,std::move(w)});
    }
    cerr<<"entries "<<total<<" seconds "<<sec()<<endl;
}
// Work in the coordinates of X. Send only Y and the fixed near data into this frame.
View relative(View x,View y){
    array<int,5> a{};auto& p=perm5[x.k];auto& q=perm5[y.k];
    for(int j=0;j<5;j++)a[j]=__builtin_ctz(p.from[q.to[1<<j]]);
    return {p.from[x.v^y.v],pIndex[code(a)]};
}
L profileMap(L d,View u){
    L r=0;for(int j=0;j<5;j++)r|=((d>>(8*j))&255)<<(8*__builtin_ctz(perm5[u.k].to[1<<j]));return r;
}
Plane orient(const Plane& x,View u){
    auto& f=tab[u.k][u.v];Plane y;y.m=f(x.m);
    for(int j=0;j<5;j++){
        int d=__builtin_ctz(perm5[u.k].to[1<<j]);U m=f(x.e[j]);
        y.e[d]=(u.v>>d&1)?m>>(1<<d):m;
    }
    return y;
}
struct Tot{
    L pairs=0,filtered=0,raw=0,weighted=0,groupPairs=0;
    void add(const Tot& t){pairs+=t.pairs;filtered+=t.filtered;raw+=t.raw;weighted+=t.weighted;groupPairs+=t.groupPairs;}
};
struct Report{
    map<array<int,4>,Tot> data;
    void add(const Report& r){for(auto&[k,t]:r.data)data[k].add(t);}
    void show()const{
        cout<<"first,primary_large,second,anchor,pairs,profile_pairs,after_profile,fixed_completions,marked_labelled\n";
        for(auto&[k,t]:data)cout<<k[0]<<","<<k[1]<<","<<k[2]<<","<<k[3]<<","<<t.pairs<<","<<t.groupPairs<<","<<t.filtered<<","<<t.raw<<","<<t.weighted<<"\n";
        cout.flush();
    }
};
// The smaller direction i is split into two facets A, B. H fixes the near half.
// Opposite i-facets live on *different* halves of H. Only their far i-links remain.
void run(const Core& H,int i,int a,int b,int second,Report& rep){
    int t=304-a-b;auto f=split(H.h,i,0);
    Plane P(f.near,{0,0}),Q(f.far,{0,0});
    int r=t-wt(Q.m);assert(r>0&&r<=32);
    auto &ct=rep.data[{t,max(a,b),second,H.size}];
    const auto &left=H.port[2*i+(a>b)],&right=H.port[2*i+(a<=b)];
    const auto& X=left.stock->bags[min(a,b)-130];const auto& Y=right.stock->bags[max(a,b)-130];
    auto home=relative(left.u,{0,0}),turn=relative(left.u,right.u);
    L base=profileMap(P.profile()+Q.profile(),home);U near=tab[home.k][home.v](Q.m);
    L xcnt=0,ycnt=0;for(auto& x:X)xcnt+=x.plane.size();for(auto& y:Y)ycnt+=y.plane.size();
    ct.pairs+=xcnt*ycnt;ct.groupPairs+=X.size()*Y.size();
    for(auto &y:Y){
        L need=base+profileMap(y.dirs,turn)+ones*(128-second);
        vector<Plane> other;
        for(auto &x:X){
            if(x.c+y.c!=second||((need+x.dirs)&(128*ones))!=128*ones)continue;
            ct.filtered+=x.plane.size()*y.plane.size();
            if(other.empty()){other.reserve(y.plane.size());for(auto& v:y.plane)other.push_back(orient(v,turn));}
            L mass=0;
            for(auto& B:other){
                U forbid=near&B.m;
                for(auto& A:x.plane){
                    U allowed=~(forbid&A.m);
                    if(wt(allowed)<r)continue;
                    Dir common;for(int j=0;j<5;j++)common[j]=A.e[j]&B.e[j];
                    mass+=countIS(common,allowed,r);
                }
            }
            ct.raw+=mass;ct.weighted+=mass*(645120/H.aut);
        }
    }
}
#ifndef LIB_SEAMS
int main(int argc,char**argv){
    assert(argc==4);int a=stoi(argv[1]),b=stoi(argv[2]),threads=stoi(argv[3]);
    assert((a==132&&(b==131||b==130))||(a==131&&(b==131||b==130)));
    init();binom();indexHigh();tables();if(min(a,b)==130)lowStock();materialize();int t=304-a-b;assert(t>=40&&t<=43&&threads>=1&&threads<=8);
    vector<Report> all(threads);atomic<int> job{0};vector<thread> workers;
    for(int j=0;j<threads;j++)workers.emplace_back([&,j](){
        for(;;){int h=job++;if(h>=cores.size())break;
            if(h%2000==0)cerr<<"anchors "<<h<<" seconds "<<sec()<<endl;
            for(int i=0;i<6;i++)for(int s=t;s<=min(43,(304-t)/6);s++){
                run(cores[h],i,a,b,s,all[j]);if(a!=b)run(cores[h],i,b,a,s,all[j]);
            }
        }
    });
    for(auto& worker:workers)worker.join();
    Report total;for(auto& z:all)total.add(z);total.show();cerr<<"seconds "<<sec()<<endl;
}
#endif
