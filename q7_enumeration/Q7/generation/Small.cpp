#include <array>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <map>
#include <set>
#include <cstdint>
#include <type_traits>
#include <string>
using namespace std;
using U=uint32_t;
int pc(U x){return __builtin_popcount(x);}
int lo(U x){return __builtin_ctz(x);}
template<int n>using G=array<uint8_t,1<<n>;
template<int n>struct Isom{
    vector<G<n>> p,inv;
    Isom(){
        array<int,n>a;for(int i=0;i<n;i++)a[i]=i;
        do{
            G<n> b{},c{};
            for(int i=1;i<(1<<n);i++)b[i]=b[i&(i-1)]|(1<<a[lo(i)]);
            for(int i=0;i<(1<<n);i++)c[b[i]]=i;
            p.push_back(b);inv.push_back(c);
        }while(next_permutation(a.begin(),a.end()));
    }
    G<n> canonical(const G<n>&g){
        G<n> best;best.fill(255);int least=100;
        for(int x:g)least=min(least,pc(x));
        for(int j=0;j<(int)p.size();j++){
            G<n> z;
            for(int i=0;i<1<<n;i++)z[i]=inv[j][g[p[j][i]]];
            for(int t=0;t<1<<n;t++)if(pc(z[t])==least){
                int k=0;while(k<(1<<n)&&best[k]==z[k^t])k++;
                if(k==(1<<n)||best[k]<z[k^t])continue;
                for(;k<(1<<n);k++)best[k]=z[k^t];
            }
        }
        return best;
    }
};
Isom<4> Q4;Isom<5> Q5;
struct Half{
    G<4> h;
    array<int,4> cnt;
    U mask=0;
    Half(G<4> a):h(a){
        int k=0;cnt.fill(0);
        for(int d=0;d<4;d++)for(int x=0;x<16;x++)if(!(x>>d&1)){
            if(h[x]>>d&1){mask|=U(1)<<k;cnt[d]++;} k++;
        }
    }
};
vector<Half> all4[25],reps4[25];
G<4> A{};
array<U,32>E;
int top=19;
void build(int x,int e){
    if(e<top)return;
    if(x==16){
        assert(e<=24);
        all4[e].emplace_back(A);
        if(e>=22&&Q4.canonical(A)==A)reps4[e].emplace_back(A);
        return;
    }
    int maxset=15^x;
    for(int s=maxset;;s=(s-1)&maxset){
        bool ok=true;
        for(int u=x;u&&ok;u&=u-1){
            int i=u&-u;
            for(int v=u^(u&-u);v;v&=v-1){
                int j=v&-v;
                if((A[x^i]&i)&&(A[x^j]&j)&&((A[x^i^j]&(i|j))==(i|j))){ok=false;break;}
            }
        }
        if(!ok)return;
        A[x]=s;
        for(int u=x;u;u&=u-1)A[x]|=A[x^(u&-u)]&(u&-u);
        build(x+1,e-pc(maxset^s));
        if(!s)break;
    }
}
template<int n> pair<G<n>,int> canon(const G<n>&);
map<G<5>,int> orbs;
long long tries=0,ways=0,empty=0;
int target;
void emit(const Half& a,const Half& b,U t){
    G<5> g{};
    for(int i=0;i<16;i++){
        g[i]=a.h[i]|((t>>i&1)<<4);g[i+16]=b.h[i]|((t>>i&1)<<4);
    }
    // Crossings in the chosen direction must be no more numerous than any other.
    ways++;auto h=canon<5>(g).first;orbs[h]++;
}
void visit(const Half& a,const Half& b,int t,U edge,U chosen,U banned){
    if(pc(banned)>16-t)return;
    if(!edge){
        U spare=65535^(chosen|banned);int need=16-t-pc(banned);
        if(!need){emit(a,b,65535^banned);return;}
        if(pc(spare)<need)return;
        U v=spare&-spare;
        visit(a,b,t,0,chosen,banned|v);visit(a,b,t,0,chosen|v,banned);
        return;
    }
    U x=E[lo(edge)],u=x&-x;
    // choose whether the first endpoint is to be covered
    U rm=0;
    for(U r=edge;r;r&=r-1)if(E[lo(r)]&u)rm|=r&-r;
    visit(a,b,t,edge^rm,chosen,banned|u);
    U forbid=0;
    for(U r=rm;r;r&=r-1)forbid|=E[lo(r)];
    forbid^=u;
    if(pc(forbid|banned)>16-t)return;
    U keep=0;
    for(U r=edge;r;r&=r-1)if(!(E[lo(r)]&forbid))keep|=r&-r;
    visit(a,b,t,keep,chosen|u,banned|forbid);
}
void run(int t){
    target=t;ways=tries=0;orbs.clear();
    for(int u=24;u>=22;u--)for(int v=u;v>=top;v--){
        int k=t-u-v;if(k>t/5)continue;
        for(const Half& a:reps4[u])for(const Half& b:all4[v]){
            bool ok=true;
            for(int d=0;d<4;d++)if(a.cnt[d]+b.cnt[d]<k)ok=false;
            if(!ok)continue;
            tries++;visit(a,b,k,a.mask&b.mask,0,0);
        }
    }
    ofstream f("private/q5-"+to_string(t)+".bin",ios::binary);
    map<int,int> empty;
    for(auto&[g,c]:orbs){
        f.write((const char*)g.data(),32);int n=0;
        for(int i=1;i<32;i*=2)for(int j=1;j<i;j*=2)
        for(int x=0;x<32;x++)if(!(x&(i|j))&&!((g[x]|g[x^i^j])&(i|j)))n++;
        empty[n]++;
    }
    cout<<"Q5 "<<t<<" pairs "<<tries<<" ways "<<ways<<" orbits "<<orbs.size()<<endl;
    for(auto [z,k]:empty)cout<<"empty "<<z<<" count "<<k<<endl;
}
#ifndef SMALL_HELPERS
int main(int argc,char**argv){
    int k=0;
    for(int i=1;i<16;i*=2)for(int x=0;x<16;x++)if(!(x&i))E[k++]=(1u<<x)|(1u<<(x|i));
    build(0,32);
    for(int i=24;i>=top;i--)cout<<i<<" "<<all4[i].size()<<" "<<reps4[i].size()<<endl;
    for(int i=56;i>=stoi(argv[1]);i--)run(i);
}
#endif
