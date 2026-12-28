// Construction side. Counts marks without reconstructing or deduplicating the target graphs.
#ifdef NDEBUG
#error Assertions must be enabled
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
using namespace std;
using U=uint64_t;
using Wide=__uint128_t;
using Byte=unsigned char;
using W=uint16_t;
U C[33][33];
int pop(unsigned x){return __builtin_popcount(x);}
template<int D> using Graph=array<Byte,1<<D>;
template<int D> using Mask=array<W,D>;
template<int D> using Profile=array<Byte,D>;
template<int D> struct Facet{Mask<D> g; unsigned weight;};
template<int D> using Buckets=map<Profile<D>,vector<Facet<D>>>;
template<int D> Mask<D> encode(const Graph<D> &g){
    Mask<D> m{};
    for(unsigned r=0;r<(1u<<(D-1));r++){
        unsigned x=r|(__builtin_parity(r)<<(D-1));
        for(int j=0;j<D;j++)m[j]|=(g[x]>>j&1)<<r;
    }
    return m;
}
template<int D> Profile<D> profile(const Mask<D> &m){
    Profile<D> p{};
    for(int j=0;j<D;j++)p[j]=pop(m[j]);
    return p;
}
// The even and odd endpoints use the same D-1 low bits. Only
// direction D-1 leaves these bits unchanged.
template<int D> inline unsigned move_bits(unsigned a,int j){
    constexpr unsigned low[]={0x5555,0x3333,0x0f0f,0x00ff};
    if(j==D-1)return a;
    unsigned s=1u<<j;
    return ((a&low[j])<<s)|((a>>s)&low[j]);
}
// Count by selecting even vertices. For a chosen row set X the column
// contribution is binom(available columns, k-|X|). Process whole families
// of row sets together whenever no edges remain. Never augment a matching.
template<int D> U ways(const Mask<D>& h,unsigned r,unsigned c,int k){
    if(k==0)return 1;
    int spare=pop(r)+pop(c)-k;
    if(spare<0)return 0;
    unsigned rr=r,cc=c;
    for(int j=0;j<D;j++){
        unsigned take=h[j]&rr&move_bits<D>(cc,j);
        rr^=take;
        cc^=move_bits<D>(take,j);
    }
    if(pop(r^rr)>spare)return 0; // disjoint edges force that many omissions
    if(rr==r)return C[pop(r)+pop(c)][k];
    unsigned seen=0,two=0,three=0,four=0;
    for(int j=0;j<D;j++){
        unsigned w=r&h[j]&move_bits<D>(c,j);
        four|=three&w;three|=two&w;two|=seen&w;seen|=w;
    }
    unsigned u=four?four:three?three:two?two:seen;
    u&=-u;
    unsigned neighbours=0;
    for(int j=0;j<D;j++)neighbours|=move_bits<D>(h[j]&u,j);
    neighbours&=c;
    U n=ways<D>(h,r^u,c,k);
    if(pop(neighbours)<=spare)
        n+=ways<D>(h,r^u,c^neighbours,k-1);
    return n;
}
template<int D> U independent(const Mask<D>& a,const Mask<D>& b,int t){
    Mask<D> h;
    for(int j=0;j<D;j++)h[j]=a[j]&b[j];
    constexpr unsigned all=(1u<<(1<<(D-1)))-1;
    return ways<D>(h,all,all,t);
}
// Exhaust all Q3 -> Q4 joins without any symmetry or sparsity assumption
// on either Q3. Keep every Q4 with at least 19 edges.
map<int,Buckets<4>> build4(){
    array<Graph<3>,4096> g{};
    array<vector<int>,4096> allowed;
    vector<int> legal;
    for(int mask=0;mask<4096;mask++){
        int k=0;
        for(int x=0;x<8;x++)for(int d:{1,2,4})if(!(x&d)){
            if(mask>>k&1){g[mask][x]|=d;g[mask][x^d]|=d;}
            ++k;
        }
        bool ok=true;
        for(int x=0;x<8;x++)for(int d:{1,2,4})
            if((g[mask][x]&d)&&(g[mask][x]&g[mask][x^d]&~d))
                for(int j:{1,2,4})if(j!=d&&(g[mask][x]&g[mask][x^d]&j)
                                          &&(g[mask][x^j]&d))ok=false;
        if(!ok)continue;
        legal.push_back(mask);
        for(int s=0;s<256;s++){
            bool good=true;
            for(int x=0;x<8&&good;x++)if(s>>x&1)
                for(int d:{1,2,4})if((g[mask][x]&d)&&(s>>(x^d)&1))good=false;
            if(good)allowed[mask].push_back(s);
        }
    }
    map<int,Buckets<4>> out;
    for(int a:legal)for(int b:legal){
        int base=pop(a)+pop(b);
        if(base<11)continue;
        for(int s:allowed[a&b]){
            int e=base+pop(s);
            if(e<19)continue;
            Graph<4> f;
            for(int x=0;x<8;x++){
                int bit=(s>>x&1)*8;
                f[x]=g[a][x]|bit;f[x+8]=g[b][x]|bit;
            }
            auto m=encode<4>(f);
            out[e][profile<4>(m)].push_back({m,1});
        }
    }
    cerr<<"Q3 legal labelled "<<legal.size()<<endl;
    for(auto &[e,p]:out){
        U count=0;for(auto &[key,grp]:p)count+=grp.size();
        cerr<<"Q4 e="<<e<<" labelled="<<count<<endl;
    }
    assert(out.rbegin()->first==24);
    return out;
}
// Use every distinct labelling for the larger facet. Use one representative
// with its orbit weight for the smaller facet. Files come from the previous
// dimension only. The order of records agrees with Ledger's weights files.
Buckets<5> build5(int e,string dir,bool expand){
    ifstream file(dir+"/q5-"+to_string(e)+".bin",ios::binary);
    ifstream w("weights-5-"+to_string(e)+".txt");
    assert(file&&w);
    Buckets<5> out;
    Graph<5> g;
    unsigned weight;
    while(file.read((char*)g.data(),32)){
        w>>weight; assert(w&&weight>0&&weight<=3840);
        if(!expand){
            auto m=encode<5>(g);
            out[profile<5>(m)].push_back({m,weight});
            continue;
        }
        vector<Mask<5>> orbit;
        array<int,5> p{0,1,2,3,4};
        do{
            Graph<5> f{},u;
            for(int x=0;x<32;x++)for(int i=0;i<5;i++)
                f[x]|=(x>>i&1)<<p[i];
            for(int t=0;t<32;t++){
                for(int x=0;x<32;x++)u[f[x]^t]=f[g[x]];
                orbit.push_back(encode<5>(u));
            }
        }while(next_permutation(p.begin(),p.end()));
        sort(orbit.begin(),orbit.end());
        orbit.erase(unique(orbit.begin(),orbit.end()),orbit.end());
        assert(orbit.size()==weight);
        for(const auto &m:orbit)out[profile<5>(m)].push_back({m,1});
    }
    assert(file.eof()&&file.gcount()==0&&!(w>>weight)&&w.eof());
    return out;
}
// No produced total depends on any proposed total at this dimension.
template<int D> void join(int e,int a,int b,const Buckets<D>& as,const Buckets<D>& bs,int jobs){
    int n=D+1,t=e-a-b;
    struct Task{const Facet<D>* a;const Facet<D>* b;size_t na,nb;};
    vector<Task> tasks;
    U pairs=0;
    for(auto &[pb,vb]:bs)for(auto &[pa,va]:as){
        bool ok=true;
        for(int j=0;j<D;j++)if(pb[j]+pa[j]<t)ok=false;
        if(!ok)continue;
        size_t run=max(size_t(1),size_t(250000)/va.size());
        for(size_t i=0;i<vb.size();i+=run){
            tasks.push_back({va.data(),vb.data()+i,va.size(),min(run,vb.size()-i)});
        }
        pairs+=va.size()*vb.size();
    }
    atomic<size_t> next(0);
    vector<Wide> out(jobs);
    vector<thread> pool;
    for(int worker=0;worker<jobs;worker++)pool.emplace_back([&,worker]{
        Wide sum=0;
        for(;;){
            size_t pos=next++;
            if(pos>=tasks.size())break;
            auto f=tasks[pos];
            for(size_t j=0;j<f.nb;j++){
                U subtotal=0;
                for(size_t i=0;i<f.na;i++)
                    subtotal+=independent<D>(f.a[i].g,f.b[j].g,t);
                sum+=Wide(subtotal)*f.b[j].weight;
            }
        }
        out[worker]=sum;
    });
    for(auto &thread:pool)thread.join();
    Wide result=accumulate(out.begin(),out.end(),Wide(0))*2*n;
    assert(result<=UINT64_MAX);
    cout<<n<<" "<<e<<" "<<t<<" "<<a<<" "<<b<<" "<<U(result)<<endl;
    cerr<<"Q"<<n<<" e="<<e<<" "<<a<<"+"<<b<<" t="<<t
        <<" pairs="<<pairs<<" marks="<<U(result)<<endl;
}
// A separate row subset sum, for small random trials and every t, no matching.
template<int D> void test(int rounds){
    constexpr unsigned N=1u<<(D-1),all=(1u<<N)-1;
    uint32_t seed=1;
    auto randbit=[&](){seed=1664525*seed+1013904223;return seed>>16;};
    while(rounds--){
        Mask<D> m;
        for(auto &x:m)x=randbit()&all;
        U hist[2*N+1]{};
        unsigned adj[N]{};
        for(unsigned x=0;x<N;x++)for(int j=0;j<D;j++)if(m[j]>>x&1)
            adj[x]|=1u<<(x^((1u<<j)&(N-1)));
        for(unsigned s=0;s<=all;s++){
            unsigned taken=0;
            for(unsigned i=s;i;i&=i-1)taken|=adj[__builtin_ctz(i)];
            int available=N-pop(taken);
            for(int k=0;k<=available;k++)hist[pop(s)+k]+=C[available][k];
        }
        for(unsigned t=0;t<=2*N;t++)assert(independent<D>(m,m,t)==hist[t]);
    }
}
int main(int argc,char**argv){
    assert(argc==4);
    int jobs=stoi(argv[3]); assert(1<=jobs&&jobs<=64);
    for(int i=0;i<=32;i++){
        C[i][0]=C[i][i]=1;
        for(int j=1;j<i;j++)C[i][j]=C[i-1][j-1]+C[i-1][j];
    }
    string mode=argv[1];
    if(mode=="test"){test<4>(500);test<5>(60);cerr<<"PASS row sums"<<endl;return 0;}
    if(mode=="5"){
        auto q=build4();
        for(int e=56;e>=53;e--)for(int t=e-48;t<=e/5;t++)
            for(int a=(e-t+1)/2;a<=24;a++)
                join<4>(e,a,e-t-a,q.at(a),q.at(e-t-a),jobs);
    }else{
        assert(mode=="6");
        map<int,Buckets<5>> A,B;
        for(int a:{56,55})A[a]=build5(a,argv[2],true);
        for(int b=56;b>=53;b--)B[b]=build5(b,argv[2],false);
        for(int e=132;e>=130;e--)for(int t=e-112;t<=e/6;t++)
            for(int a=(e-t+1)/2;a<=56;a++)
                join<5>(e,a,e-t-a,A.at(a),B.at(e-t-a),jobs);
    }
}
