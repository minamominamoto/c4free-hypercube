// Emit every completion in every anchored frame, with no proposed Q7 list.
// Use the face index from the original count. Everything after lookup is a new join.
// Compile in C++17 with assertions enabled. Run where private/q6-*.bin reside.
#define LIB_SEAMS
#include "../Q7/Seams.cpp"
#include <sstream>
#include <iomanip>
namespace build7 {
using Word = array<uint8_t,128>;
struct Bundle {
    int cross;
    array<int,5> n;
    vector<Plane> parts;
};
// Put both extension lists in H's native coordinates, independently.
vector<Bundle> native(const Opening& f, int size) {
    vector<Bundle> out;
    if (!f.stock) return out;
    for(const auto& group:f.stock->bags[size-130]) {
        Bundle b{}; b.cross=group.c;
        b.parts.reserve(group.plane.size());
        for (const auto& p:group.plane) b.parts.push_back(orient(p,f.u));
        for(int k=0;k<5;++k) b.n[k]=wt(b.parts.front().e[k]);
        out.push_back(std::move(b));
    }
    return out;
}
struct Record {
    int a,b,s,h,axis,aut;
    string hex;
    string text()const {
        ostringstream os;
        os << (304-a-b) << ',' << max(a,b) << ',' << s << ',' << h << ',' << axis
           << ',' << aut << ',' << hex;
        return os.str();
    }
};
using Ledger=vector<string>;
string makeword(const Six& h,int i,const Plane& a,const Plane& b,U chosen) {
    Word g{};
    copy(h.begin(),h.end(),g.begin());
    auto addEdge=[&](int u,int v) {
        assert(!(g[u]&(u^v)) && !(g[v]&(u^v)));
        g[u]|=u^v; g[v]|=u^v;
    };
    for(int x=0;x<32;++x) {
        int left=add(x,i,0), right=add(x,i,1);
        if ((chosen>>x)&1) addEdge(left+64,right+64);
        for(int side:{0,1}) {
            int v=side?right:left;
            const Plane& p=side?b:a;
            if ((p.m>>x)&1) addEdge(v,v+64);
            for(int k=0;k<5;k++) if((p.e[k]>>x)&1) {
                assert(!(x&(1<<k)));
                addEdge(v+64,add(x^(1<<k),i,side)+64);
            }
        }
    }
    ostringstream os;
    for(int d=1;d<128;d*=2) {
        L mask=0;
        for(int v=0;v<128;v++) if(!(v&d)) mask=2*mask+bool(g[v]&d);
        os << hex << setfill('0') << setw(16) << mask;
    }
    return os.str();
}
// Enumerate each independent subset, without the original countIS binomial shortcut.
// A matching forces at least its size in omissions. Branch on its last edge or,
// for an edgeless remainder, on an arbitrary vertex. Return the chosen vertices.
template<class F> void listSets(const Dir& e,U free,int need,U yes,const F& emit) {
    if (need==0) {emit(yes); return;}
    int budget=wt(free)-need;
    if(budget<0) return;
    U unmatched=free, last=0;
    for(int k=4;k>=0;--k) {
        int gap=1<<k;
        U m=e[k] & unmatched & (unmatched>>gap);
        if((budget-=wt(m))<0) return;
        if(m) last=m;
        unmatched &= ~(m | (m<<gap));
    }
    if(!last && need==wt(free)) {emit(yes|free);return;}
    int x=__builtin_ctz(last?last:free);
    U v=U(1)<<x;
    U block=0;
    for(int k=0;k<5;k++) {
        int w=x^(1<<k);
        if((e[k]>>min(x,w))&1) block|=U(1)<<w;
    }
    listSets(e,(free^v)&~block,need-1,yes|v,emit);
    listSets(e,free^v,need,yes,emit);
}
void join(const Core& core,int i,int a,int b,Ledger& records) {
    int t=304-a-b;
    auto X=native(core.port[2*i],a);
    if(X.empty()) return;
    auto Y=native(core.port[2*i+1],b);
    if(Y.empty()) return;
    auto f=split(core.h,i,0);
    Plane A(f.near,{0,0}), B(f.far,{0,0});
    int need=t-wt(B.m);
    array<int,5> common{};
    for(int k=0;k<5;k++) common[k]=wt(A.e[k])+wt(B.e[k]);
    for(const auto& x:X) for(const auto& y:Y) {
        int s=x.cross+y.cross;
        if(s<t || 6*s+t>304 || core.size<(s==44?130:131)) continue;
        bool ok=true;
        for(int k=0;k<5;k++) if(common[k]+x.n[k]+y.n[k]<s) ok=false;
        if(!ok) continue;
        for(const auto& p:x.parts) {
            U unavailable=B.m&p.m;
            for(const auto& q:y.parts) {
                U free=~(unavailable&q.m);
                if(wt(free)<need) continue;
                Dir e; for(int k=0;k<5;k++) e[k]=p.e[k]&q.e[k];
                listSets(e,free,need,0,[&](U chosen) {
                    Record r{a,b,s,core.size,i,core.aut,makeword(core.h,i,p,q,chosen)};
                    records.push_back(r.text());
                });
            }
        }
    }
}
void smallAnchors(Ledger& records) {
    ifstream in("private/q6-130.bin",ios::binary); assert(in);
    Six h; int scanned=0; vector<View> frames;
    while(in.read((char*)h.data(),64)) {
        ++scanned;
        Core H{h,130,0,{}};
        pair<Five,Five> best{};
        for(int a=0;a<12;a++) {
            auto f=split(h,a>>1,a&1);
            auto key=standard(f.near,frames);
            auto hit=dict.find(key);
            H.port[a]={hit==dict.end()?nullptr:&hit->second,frames[0]};
            for(auto v:frames) {
                auto code=make_pair(key,normFar(f.far,v));
                if(!H.aut || code<best) {best=code;H.aut=1;}
                else if(code==best) ++H.aut;
            }
        }
        assert(H.aut && 46080%H.aut==0);
        for(int i=0;i<6;i++) if(H.port[2*i].stock && H.port[2*i+1].stock)
            join(H,i,132,132,records);
    }
    assert(in.eof() && !in.gcount() && scanned==1311829);
    cerr<<"Small anchors: "<<records.size()<<" completions at "<<sec()<<" s\n";
}
} // namespace build7

int main(int argc,char** argv) {
    using namespace build7;
    assert(argc==2);
    int jobs=stoi(argv[1]); assert(1<=jobs && jobs<=8);
    init(); tables(); indexHigh(); materialize();
    Ledger all;
    smallAnchors(all);
    lowStock(); materialize();
    atomic<int> next{0};
    vector<thread> pool;
    vector<Ledger> results(jobs);
    for(int id=0;id<jobs;id++) pool.emplace_back([&,id](){
        for(;;) {
            int h=next++;
            if(h>=int(cores.size())) break;
            if(h%2000==0) cerr<<"Anchor "<<h<<" at "<<sec()<<" s\n";
            for(int i=0;i<6;i++) for(int a=130;a<=132;a++) for(int b=130;b<=132;b++)
                if(a+b>=261) join(cores[h],i,a,b,results[id]);
        }
    });
    for(auto& t:pool) t.join();
    for(auto& v:results) all.insert(all.end(),v.begin(),v.end());
    sort(all.begin(),all.end());
    assert(adjacent_find(all.begin(),all.end())==all.end());
    cout<<"first,primary_large,second,anchor,axis,anchor_stabilizer,word\n";
    for(auto& row:all) cout<<row<<'\n';
    cerr<<all.size()<<" distinct anchored completions in "<<sec()<<" s\n";
}
