// Certificate side. Construct no larger cube by gluing faces.
#ifdef NDEBUG
#error Assertions must be enabled
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
using U = uint64_t;
using Byte = unsigned char;
int fact(int n) { return n ? n*fact(n-1):1; }
template<int D> void examine(int e, int upper, string dir){
    constexpr int V=1<<D;
    using Graph=array<Byte,V>;
    using Axes=array<int,D>;
    ifstream file(dir+"/q"+to_string(D)+"-"+to_string(e)+".bin",ios::binary);
    assert(file);
    Graph g;
    // Images of masks indexed by a tuple of distinct old axes in new order.
    map<Axes,Graph> perm;
    Axes a; iota(a.begin(),a.end(),0);
    do {
        Graph &p=perm[a];
        for(int x=0;x<V;x++){
            p[x]=0;
            for(int j=0;j<D;j++)p[x]|=(x>>a[j]&1)<<j;
        }
    }while(next_permutation(a.begin(),a.end()));
    vector<Graph> keys;
    U labelled=0, saturated=0, marked=0;
    map<array<int,3>,U> marks;
    ofstream weights("weights-"+to_string(D)+"-"+to_string(e)+".txt");
    assert(weights);
    while(file.read((char*)g.data(),V)){
        Axes edges{},degKey{};
        Graph deg{};
        int minimum=D, total=0;
        bool sat=true;
        for(int x=0;x<V;x++){
            assert(g[x]<V);
            deg[x]=__builtin_popcount(g[x]);
            minimum=min(minimum,int(deg[x]));
            for(int j=0;j<D;j++)if(!(x>>j&1)){
                int bit=1<<j,y=x^bit;
                bool here=(g[x]&bit);
                assert(here==bool(g[y]&bit));
                total+=here;
                edges[j]+=here;
                bool path=false;
                for(int m=g[x]&g[y]&~bit;m;m&=m-1)if(g[x^(m&-m)]&bit)path=true;
                assert(!(here&&path));
                if(!here&&!path)sat=false;
            }
        }
        assert(total==e);
        if(e==upper)assert(sat);
        Graph best;best.fill(255);
        int stab=0;
        for(int x=0;x<V;x++)if(deg[x]==minimum){
            for(int i=0;i<D;i++)
                degKey[i]=(edges[i]*2+(g[x]>>i&1))*(D+1)+deg[x^(1<<i)];
            iota(a.begin(),a.end(),0);
            auto first=[&](int i,int j){ return degKey[i]<degKey[j]; };
            sort(a.begin(),a.end(),[&](int i,int j){
                return first(i,j)||(degKey[i]==degKey[j]&&i<j);
            });
            // Enumerate exactly the permutations within each block of equal keys.
            auto frames=[&](auto &&self,int l)->void{
                if(l<D){
                    int r=l+1;
                    while(r<D&&degKey[a[r]]==degKey[a[l]])++r;
                    do{self(self,r);}while(next_permutation(a.begin()+l,a.begin()+r));
                    return;
                }
                const Graph &p=perm.at(a);
                Graph candidate;
                for(int y=0;y<V;y++)candidate[p[y]]=p[g[x^y]];
                if(candidate<best){ best=candidate; stab=1; }
                else if(candidate==best)stab++;
            };
            frames(frames,0);
        }
        int order=V*fact(D);
        assert(stab>0&&order%stab==0);
        U copies=order/stab;
        keys.push_back(best);
        weights<<copies<<'\n';
        labelled+=copies;
        if(sat)saturated+=copies;
        int t=*min_element(edges.begin(),edges.end());
        for(int i=0;i<D;i++)if(edges[i]==t){
            int twice=0;
            for(int x=0;x<V;x++)if(!(x>>i&1))twice+=deg[x]-(g[x]>>i&1);
            assert(twice%2==0);
            int lo=twice/2,hi=e-t-lo;
            if(lo>hi)swap(lo,hi);
            U delta=copies*(hi==lo?2:1);
            marks[{t,hi,lo}]+=delta;
            marked+=delta;
        }
    }
    assert(file.eof()&&file.gcount()==0&&!keys.empty());
    weights.close();assert(weights);
    sort(keys.begin(),keys.end());
    assert(adjacent_find(keys.begin(),keys.end())==keys.end());
    cerr<<"Q"<<D<<" e="<<e<<" orbits="<<keys.size()<<" labelled="<<labelled
        <<" saturated="<<saturated<<" marks="<<marked<<endl;
    for(auto &[k,s]:marks)cout<<D<<" "<<e<<" "<<k[0]<<" "<<k[1]<<" "<<k[2]<<" "<<s<<endl;
}
int main(int argc,char**argv){
    assert(argc==2);
    for(int e=56;e>=53;--e)examine<5>(e,56,argv[1]);
    for(int e=132;e>=130;--e)examine<6>(e,132,argv[1]);
}
