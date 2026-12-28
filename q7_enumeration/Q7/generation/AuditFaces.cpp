#include <array>
#include <numeric>
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <map>
#include <set>
#include <iostream>
#include <fstream>
using namespace std;
// Deliberately do not share the search's matching, canonicalization or validation.
template<int d> void check(int edges){
    constexpr int n=1<<d;using Graph=array<unsigned char,n>;
    array<int,d> pi{};iota(pi.begin(),pi.end(),0);int order=1;
    for(int i=1;i<=d;i++)order*=i;
    ifstream file("private/q"+to_string(d)+"-"+to_string(edges)+".bin",ios::binary);
    assert(file.good());set<Graph> minima;Graph g;long long labelled=0;
    map<int,int> holes;
    while(file.read((char*)g.data(),n)){
        int count=0,empty=0;
        for(int x=0;x<n;x++){
            assert(g[x]<n);
            for(int i=1;i<n;i*=2){
                if(g[x]&i){count++;assert(g[x^i]&i);}
                for(int j=1;j<i;j*=2)if(!(x&(i|j))){
                    int num=!!(g[x]&i)+!!(g[x]&j)+!!(g[x^i]&j)+!!(g[x^j]&i);
                    assert(num!=4);empty+=(num==0);
                }
            }
        }
        assert(count==2*edges);holes[empty]++;
        Graph best;best.fill(255);int stab=0;
        do{
            Graph p{},a;
            for(int x=1;x<n;x++)p[x]=p[x&(x-1)]|(1<<pi[__builtin_ctz(x)]);
            for(int x=0;x<n;x++)a[p[x]]=p[g[x]];
            for(int t=0;t<n;t++){
                int i=0;while(i<n&&a[i^t]==best[i])i++;
                if(i==n){stab++;continue;}
                if(a[i^t]>best[i])continue;
                for(;i<n;i++)best[i]=a[i^t];
                stab=1;
            }
        }while(next_permutation(pi.begin(),pi.end()));
        assert(stab>0&&n*order%stab==0);labelled+=n*order/stab;
        assert(minima.insert(best).second);
    }
    assert(file.eof()&&file.gcount()==0);
    cout<<"Q"<<d<<" e="<<edges<<" classes "<<minima.size()<<" labelled "<<labelled<<" empty:";
    for(auto [j,num]:holes)cout<<" "<<j<<"="<<num;
    cout<<endl;
}
int main(int argc,char **argv){
    if(argc>1){if(stoi(argv[1])==53)check<5>(53);else {assert(stoi(argv[1])==130);check<6>(130);}return 0;}
    check<5>(56);check<5>(55);check<5>(54);check<6>(132);check<6>(131);
}
