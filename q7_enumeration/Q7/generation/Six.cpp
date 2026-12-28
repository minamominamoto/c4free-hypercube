#define SMALL_HELPERS
#include "Small.cpp"
// List Q6 at 130 up to cube symmetry from the leading Q5 classes.
using V=uint64_t;
int pop(V a){return __builtin_popcountll(a);}
struct Layer{
    U dirs[5]{};
    int count[5]{};
    G<5> g;int n;
    Layer(const G<5>&h):g(h){
        n=0;
        for(int i=0;i<5;i++){
            for(int x=0;x<32;x++)if(h[x]>>i&1) dirs[i]|=1u<<x;
            count[i]=pc(dirs[i])/2;n+=count[i];
        }
    }
};
vector<Layer> all5[57];
using Shape=array<int,10>;
template<int n>pair<G<n>,int> canon(const G<n>&g){
    array<Shape,n> label{};array<int,n> idx{};
    for(int i=0;i<n;i++){
        idx[i]=i;
        for(int x=0;x<(1<<n);x++)if((g[x]>>i)&1){
            label[i][0]++;
            label[i][pc(g[x])]++;
            label[i][8]+=pc(g[x]&g[x^(1<<i)]);
        }
    }
    sort(idx.begin(),idx.end(),[&](int i,int j){return label[i]<label[j];});
    int low=100;for(int x:g)low=min(low,pc(x));int stab=0;
    G<n> best;best.fill(255);
    auto visit=[&](auto&self,int k)->void{
        if(k==n){
            G<n> p{},inv{},z{};
            for(int i=1;i<(1<<n);i++)p[i]=p[i&(i-1)]|(1<<idx[lo(i)]);
            for(int i=0;i<(1<<n);i++)inv[p[i]]=i;
            for(int i=0;i<(1<<n);i++)z[i]=inv[g[p[i]]];
            for(int t=0;t<(1<<n);t++)if(pc(z[t])==low){
                int j=0;while(j<(1<<n)&&best[j]==z[j^t])j++;
                if(j==(1<<n)){stab++;continue;}
                if(best[j]<z[j^t])continue;
                for(;j<(1<<n);j++)best[j]=z[j^t];
                stab=1;
            }
            return;
        }
        for(int j=k;j<n&&label[idx[k]]==label[idx[j]];j++){
            swap(idx[k],idx[j]);self(self,k+1);swap(idx[k],idx[j]);
        }
    };
    visit(visit,0);
    return {best,stab};
}
map<G<6>,int> six;
long long tried,passed,leaves,raw;
U bitlow[5]={0x55555555,0x33333333,0x0f0f0f0f,0x00ff00ff,0x0000ffff};
U moveby(U m,int i){return ((m&bitlow[i])<<(1<<i))|((m&~bitlow[i])>>(1<<i));}
struct Bridge{
    U adj[32]{};
    G<5> a,b;
    void emit(U t){
        G<6> h;
        for(int x=0;x<32;x++){
            h[x]=a[x]|((t>>x&1)<<5);
            h[32+x]=b[x]|((t>>x&1)<<5);
        }
        auto [g,s]=canon<6>(h);assert(s&&46080%s==0);
        six[g]=s;raw++;
    }
    void cover(U undecided,U kept,int need){
        if(pc(undecided)<need)return;
        if(!need){emit(kept);return;}
        int best=0,x=-1;
        for(U r=undecided;r;r&=r-1){
            int d=pc(adj[lo(r)]&undecided);
            if(d>best){x=lo(r);best=d;if(best>=4)break;}
        }
        if(!best){
            if(!need){emit(kept);return;}
            if(pc(undecided)==need){emit(undecided|kept);return;}
            x=lo(undecided);
        }
        U u=1u<<x;
        if(best>pc(undecided)-need){cover(undecided^u,kept,need);return;}
        cover((undecided^u)&~adj[x],kept|u,need-1);
        cover(undecided^u,kept,need);
    }
    void solve(const Layer& h,const Layer& g,int t,int r){
        U freebits=~0u;U common[5];
        for(int i=0;i<5;i++){
            U z=common[i]=h.dirs[i]&g.dirs[i];
            U e=z&freebits&(freebits>>(1<<i))&bitlow[i];
            freebits^=e|(e<<(1<<i));
        }
        if(pc(freebits)<2*t-32)return;
        passed++;
        for(int x=0;x<32;x++){
            U z=0;
            for(int i=0;i<5;i++)if(common[i]>>x&1)z|=1u<<(x^(1<<i));
            adj[x]=z;
        }
        // A greedy matching followed by augmenting paths on the two parities.
        U seen;int partner[32];fill_n(partner,32,-1);
        auto path=[&](auto&self,int x)->bool{
            for(U s=adj[x]&~seen;s;s&=s-1){
                int y=lo(s);if(seen>>y&1)continue;seen|=1u<<y;
                if(partner[y]<0||self(self,partner[y])){partner[y]=x;return true;}
            }
            return false;
        };
        int size=0;
        for(int x=0;x<32;x++)if(!(pc(x)&1)){
            seen=0;if(path(path,x)&&++size>32-t)return;
        }
        leaves++;
        for(int x=0;x<32;x++){a[x]=h.g[x];b[x]=g.g[x^r];}
        cover(~0u,0,t);
    }
} bridge;
void run6(int target){
    tried=passed=leaves=raw=0;six.clear();
    for(int u=56;u>=55;u--)for(int v=u;v>=target-target/6-u;v--){
        int t=target-u-v;
        for(const auto& b:all5[v]){
            for(int j=0;j<(int)Q5.p.size();j++){
                auto& p=Q5.p[j];auto& inv=Q5.inv[j];G<5> bp;
                vector<const Layer*> fit;
                for(const auto& a:all5[u]){
                    if(u==v&& &a>&b)break;
                    bool good=true;
                    for(int i=0;i<5;i++)if(a.count[i]+b.count[lo(p[1<<i])]<t){good=false;break;}
                    if(good)fit.push_back(&a);
                }
                if(fit.empty())continue;
                for(int x=0;x<32;x++)bp[x]=inv[b.g[p[x]]];
                Layer h(bp);tried+=32*fit.size();
                for(int z=0;z<32;z++){
                    if(z){int i=lo(z);for(auto& m:h.dirs)m=moveby(m,i);}
                    for(auto a:fit)bridge.solve(*a,h,t,z^(z>>1));
                }
            }
        }
        cerr<<target<<" "<<u<<" + "<<v<<" orbits "<<six.size()<<" tried "<<tried<<" passed "<<passed<<" feasible "<<leaves<<" total "<<raw<<endl;
    }
    ofstream output("private/q6-"+to_string(target)+".bin",ios::binary);
    map<int,int> empties,minimum;long long lab=0;
    for(auto&[a,s]:six){
        output.write((const char*)a.data(),64);int e=0;
        lab+=46080/s;int m=6;
        for(int x=0;x<64;x++){
            m=min(m,pc(a[x]));
            for(int i=1;i<64;i*=2)for(int j=1;j<i;j*=2)if(!(x&(i|j))&&!((a[x]|a[x^i^j])&(i|j)))e++;
        }
        empties[e]++;minimum[m]++;
    }
    cout<<target<<" Q6 "<<six.size()<<" orbits "<<lab<<" labelled.\n";
    for(auto [z,k]:empties)cout<<"empty "<<z<<" count "<<k<<endl;
    for(auto [z,k]:minimum)cout<<"min degree "<<z<<" count "<<k<<endl;
}
#ifndef SIX_HELPERS
int main(int argc,char**argv){
    for(int i=56;i>=53;i--){
        ifstream f("private/q5-"+to_string(i)+".bin",ios::binary);G<5> g;assert(f.good());
        while(f.read((char*)g.data(),32))all5[i].emplace_back(g);
    }
    assert(argc==2 && stoi(argv[1])==130);run6(130);
}
#endif
