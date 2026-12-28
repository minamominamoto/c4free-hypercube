// Independent enumeration of square-free Q6 with 132 edges, from no graph files.
// clang++ -std=c++20 -O3 -Wall -Wextra -pedantic. Assertions are part of the test.
#pragma once
#ifdef NDEBUG
#error Enable assertions
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <unordered_map>
#include <vector>
using std::array;
using std::cout;
using std::set;
using std::vector;
using Byte=std::uint8_t;
using Mask=std::uint64_t;
inline int pop(Mask x){return std::popcount(x);}
inline Mask low(Mask x){return x&-x;}
inline int bit(Mask x){assert(x); return std::countr_zero(x);}
template<int n> using Cube=array<Byte,1<<n>;
template<int n> int validate(const Cube<n>& a){
    int s=0;
    for(int x=0;x<(1<<n);++x){
        assert(a[x]<(1<<n));
        s+=pop(a[x]);
        for(int p=a[x];p;p-=low(p)){
            int d=low(p);
            assert(a[x^d]&d);
            for(int q=p-d;q;q-=low(q)){
                int e=low(q);
                assert(!((a[x^d]&e)&&(a[x^e]&d)));
            }
        }
    }
    return s/2;
}

// Two vertices in the even part can form a square exactly when both select
// both differing directions and their Hamming distance is two.
inline vector<Cube<4>> fours(){
    vector<Cube<4>> out;
    vector<int> even;
    for(int x=0;x<16;x++)if(pop(x)%2==0)even.push_back(x);
    Cube<4> g{};
    auto rec=[&](auto& self,int i,int count)->void{
        if(count+4*(8-i)<20)return;
        if(i==8){
            auto a=g;
            for(int x:even)for(int p=a[x];p;p-=low(p))a[x^low(p)]|=low(p);
            assert(validate<4>(a)==count && count<=24);
            out.push_back(a);
            return;
        }
        int x=even[i];
        for(int mask=0;mask<16;mask++){
            bool ok=true;
            for(int j=0;j<i;j++){
                int y=even[j],d=x^y;
                if(pop(d)==2 && (mask&g[y]&d)==d){ok=false;break;}
            }
            if(ok){g[x]=mask;self(self,i+1,count+pop(mask));}
        }
    };
    rec(rec,0,0);
    return out;
}

// Root at any minimum-degree vertex. Sort axes by direction counts, then
// root incidence and the degree at the neighbour. Try all ties. The returned
// array is an actual copy of the graph, so a collision is an isomorphism.
template<int n> Cube<n> normal(const Cube<n>& a){
    int minimum=n;
    array<int,n> tallies{};
    for(int x:a){
        minimum=std::min(minimum,pop(x));
        for(int p=x;p;p-=low(p))++tallies[bit(p)];
    }
    Cube<n> best;best.fill(255);
    for(int root=0;root<(1<<n);root++)if(pop(a[root])==minimum){
        array<int,n> sig{},ids{};
        for(int i=0;i<n;i++){
            sig[i]=(tallies[i]*2+((a[root]>>i)&1))*8+pop(a[root^(1<<i)]);
            ids[i]=i;
        }
        std::sort(ids.begin(),ids.end(),[&](int u,int v){return sig[u]<sig[v];});
        auto visit=[&](auto& self,int at)->void{
            if(at<n){
                for(int i=at;i<n && sig[ids[i]]==sig[ids[at]];i++){
                    std::swap(ids[i],ids[at]);self(self,at+1);std::swap(ids[i],ids[at]);
                }
                return;
            }
            Cube<n> m{},rev{};
            for(int i=1;i<(1<<n);i++){
                m[i]=m[i-low(i)]|(1<<ids[bit(i)]);
                rev[m[i]]=i;
            }
            for(int x=0;x<(1<<n);x++){
                int v=rev[a[root^m[x]]];
                if(v>best[x])return;
                if(v<best[x]){
                    for(int j=x;j<(1<<n);j++)best[j]=rev[a[root^m[j]]];
                    return;
                }
            }
        };
        visit(visit,0);
    }
    return best;
}

template<int n> struct Piece{
    Cube<n> a;
    array<int,n> size{};
    int count=0;
    explicit Piece(Cube<n> b):a(b){
        for(int x=0;x<(1<<n);x++)
            for(int p=a[x]&~x;p;p-=low(p)){++size[bit(p)];++count;}
    }
};

// Choose a smallest direction. Opposite sides are square-free. The set of
// crossings is independent in the common-edge graph on their shared labels.
template<int n>
void join(const Piece<n>& A,const Cube<n>& B,int need,set<Cube<n+1>>& output){
    constexpr int N=1<<n;
    constexpr Mask full=(Mask(1)<<N)-1;
    array<Mask,N> adj{};
    Mask matched=0;
    for(int x=0;x<N;x++){
        unsigned both=A.a[x]&B[x];
        while(both){
            int y=x^low(both);
            adj[x]|=Mask(1)<<y;
            both-=low(both);
        }
        if(!(matched>>x&1) && (adj[x]&~matched))
            matched|=(Mask(1)<<x)|low(adj[x]&~matched);
    }
    if(N-pop(matched)/2<need)return;
    auto rec=[&](auto& self,Mask cand,Mask fixed,int left)->void{
        if(pop(cand)<left)return;
        if(left==0){
            Cube<n+1> result{};
            for(int x=0;x<N;x++){
                int s=((fixed>>x)&1)<<n;
                result[x]=A.a[x]|s;result[x+N]=B[x]|s;
            }
            output.insert(normal<n+1>(result));return;
        }
        int x=bit(cand),best=-1;
        for(Mask b=cand;b;b-=low(b)){
            int v=bit(b),t=pop(adj[v]&cand);
            if(t>best){best=t;x=v;}
        }
        Mask h=Mask(1)<<x;
        self(self,cand^h,fixed,left);
        self(self,(cand^h)&~adj[x],fixed|h,left-1);
    };
    rec(rec,full,0,need);
}
inline set<Cube<6>> rebuild(){
    array<vector<Piece<4>>,25> labelled;
    array<set<Cube<4>>,25> reps;
    for(auto& a:fours()){
        Piece<4> t(a);
        labelled[t.count].push_back(t);
        if(t.count>=22)reps[t.count].insert(normal<4>(a));
    }
    array<set<Cube<5>>,57> fs;
    for(int l=22;l<=24;l++)for(auto a:reps[l]){
        Piece<4> A(a);
        for(int r=44-l;r<=l;r++)for(auto& B:labelled[r]){
            int maxneed=11;
            for(int i=0;i<4;i++)maxneed=std::min(maxneed,A.size[i]+B.size[i]);
            for(int target=54;target<=56;target++){
                int need=target-l-r;
                if(need<=maxneed && need<=target/5)join<4>(A,B.a,need,fs[target]);
            }
        }
    }
    array<vector<Piece<5>>,57> list;
    for(int k=54;k<=56;k++){
        cout<<"Q5 "<<k<<" classes "<<fs[k].size()<<std::endl;
        for(auto& a:fs[k]){
            assert(validate<5>(a)==k);list[k].emplace_back(a);
        }
    }
    set<Cube<6>> out;
    for(int l=55;l<=56;l++)for(int r=110-l;r<=l;r++){
        int need=132-l-r;
        for(const auto& A:list[l])for(const auto& B:list[r]){
            array<int,5> perm{0,1,2,3,4};
            do{
                bool valid=true;
                for(int i=0;i<5;i++)if(A.size[i]+B.size[perm[i]]<need){valid=false;break;}
                if(!valid)continue;
                Cube<5> fwd{},back{},z{},v{};
                for(int i=1;i<32;i++){
                    fwd[i]=fwd[i-low(i)]^(1<<perm[bit(i)]);
                    back[fwd[i]]=i;
                }
                for(int i=0;i<32;i++)z[i]=back[B.a[fwd[i]]];
                for(int t=0;t<32;t++){
                    for(int i=0;i<32;i++)v[i]=z[i^t];
                    join<5>(A,v,need,out);
                }
            }while(std::next_permutation(perm.begin(),perm.end()));
        }
        cout<<"Q6 split "<<l<<"+"<<r<<"+"<<need<<" cumulative "<<out.size()<<std::endl;
    }
    for(const auto& a:out)assert(validate<6>(a)==132);
    return out;
}
