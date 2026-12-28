// Independent classification from incident direction sets. C++17, assertions on.
// For every permutation and every flip, compare the 128 vertex words lexically.
// No restriction on link direction, adjacency structure, or degree profile.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
using Graph=array<uint8_t,128>;
vector<Graph> perms;
vector<string> fields(const string& line){
    istringstream s(line); vector<string> f; string x;
    while(getline(s,x,',')) f.push_back(x);
    return f;
}
void advance(Graph& g,int x,int d){
    int y=x^(1<<d);
    assert(!(g[x]&(1<<d)) && !(g[y]&(1<<d)));
    g[x]|=(1<<d); g[y]|=(1<<d);
}
void decode(Graph& g,string code,int n,int offset,bool msb){
    assert((int)code.size()*4==(n<<(n-1)));
    if(!msb) reverse(code.begin(),code.end());
    int q=0;
    for(int d=0;d<n;d++) for(int u=0;u<(1<<n);u++) if(!(u&(1<<d))){
        int nibble=stoi(code.substr(q/4,1),nullptr,16);
        if(nibble&(1<<(msb?3-q%4:q%4))) advance(g,u+offset,d);
        q++;
    }
}
void validate(const Graph& g){
    int edges=0; // every two vertices have at most one common neighbor
    array<array<uint8_t,128>,128> hits{};
    for(int u=0;u<128;u++){
        for(int i=0;i<7;i++) if(g[u]&(1<<i)){
            edges++;
            int v=u^(1<<i);
            assert(g[v]&(1<<i));
            for(int j=0;j<7;j++) if(j!=i && g[u]&(1<<j)){
                int w=u^(1<<j);
                assert(!hits[v][w]); hits[v][w]=1;
            }
        }
    }
    assert(edges==608);
}
pair<Graph,int> canonical(const Graph& g){
    Graph best,z; best.fill(255); int stab=0;
    for(auto& p:perms){
        for(int x=0;x<128;x++) z[p[x]]=p[g[x]];
        for(int t=0;t<128;t++){
            int k=0;
            while(k<128 && best[k]==z[k^t]) k++;
            if(k==128) {stab++; continue;}
            if(best[k]<z[k^t]) continue;
            for(;k<128;k++) best[k]=z[k^t];
            stab=1;
        }
    }
    assert(stab>0 && 645120%stab==0);
    return {best,stab};
}
struct Entry {int pub=-1, count=0, stab=0; string word;};
int main(){
    array<int,7> pi={0,1,2,3,4,5,6};
    do{
        Graph p{};
        for(int j=0;j<128;j++) for(int d=0;d<7;d++) p[j]|=((j>>d)&1)<<pi[d];
        perms.push_back(p);
    }while(next_permutation(pi.begin(),pi.end()));
    assert(perms.size()==5040);
    map<Graph,Entry> D; set<Graph> seen;
    ifstream pub("reference/reps.csv"),fam("graphs.csv");
    string line;
    getline(pub,line);
    int population=0;
    while(getline(pub,line)){
        auto f=fields(line); assert(f.size()==3); Graph g{};
        decode(g,f[1],7,0,true); validate(g);
        auto [b,s]=canonical(g);
        assert(!D.count(b) && 645120/s==stoi(f[2]));
        D[b].pub=stoi(f[0]); D[b].stab=s;
        population+=645120/s;
    }
    assert(population==34227200 && D.size()==180);
    cerr<<"Confirmed all 180 distinct public classes and their individual orbit sizes."<<endl;
    getline(fam,line);
    while(getline(fam,line)){
        auto f=fields(line); assert(f.size()==5); Graph g{};
        decode(g,f[3],6,0,false); decode(g,f[4],6,64,false);
        for(int u=0;u<64;u++) if(0xe7e718e7e718e7e7ull>>u&1) advance(g,u,6);
        validate(g);
        assert(seen.insert(g).second);
        auto [b,s]=canonical(g);
        auto& a=D[b];
        if(a.stab) assert(a.stab==s);
        a.stab=s; if(!a.count) a.word=f[0]+","+f[1]+","+f[2]; a.count++;
    }
    assert(seen.size()==3072);
    ostringstream out;
    out<<"matches,first_poles,last_poles,public_row,representatives_in_family,stabilizer,orbit_size\n";
    int overlap=0,N=0,newsize=0,oldhit=0,allsize=0;
    for(auto& [b,e]:D) if(e.count){
        N++;
        if(e.pub>=0){overlap+=e.count; oldhit++;}
        else newsize+=645120/e.stab;
        allsize+=645120/e.stab;
        out<<e.word<<","<<e.pub<<","<<e.count<<","<<e.stab<<","<<645120/e.stab<<"\n";
    }
    cout<<"Family classes "<<N<<", with "<<overlap<<" labelled matches in "<<oldhit<<" public classes.\n";
    cout<<"Family union "<<allsize<<", added classes "<<N-oldhit<<", added labelled graphs "<<newsize<<".\n";
    cout<<"Combined classes "<<D.size()<<", combined labelled graphs "<<population+newsize<<".\n";
    ifstream prev("orbits.csv");
    if(prev){ostringstream old;old<<prev.rdbuf(); assert(old.str()==out.str());}
    else ofstream("orbits.csv")<<out.str();
    return 0;
}
