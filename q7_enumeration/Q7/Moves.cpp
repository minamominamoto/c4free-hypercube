// Exhaust all changes of at most three retained edges. The labels are fixed.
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
#include <set>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
using U=uint64_t;
using Four=array<int,4>;
using Triple=array<int,3>;
constexpr int E=448;
vector<Four> squares;
vector<int> touches[E];
int edge(int x,int j){
    assert(!(x>>j&1));
    return j*64+((x>>(j+1))<<j)+(x&((1<<j)-1));
}
void geometry(){
    for(int i=0;i<7;i++)for(int j=0;j<i;j++)for(int x=0;x<128;x++)if(!(x&((1<<i)|(1<<j)))){
        Four q={edge(x,i),edge(x^(1<<j),i),edge(x,j),edge(x^(1<<i),j)};
        for(int e:q)touches[e].push_back(squares.size());
        squares.push_back(q);
    }
    assert(squares.size()==672);
    for(auto &v:touches)assert(v.size()==6);
}
map<int,U> per[4],labelled[4];
map<array<int,3>,U> shape;
bool first[4]{};
U directed[4]{};
void count(const string& h,U lab,int line){
    assert(h.size()==112);
    bool on[E]{};
    vector<int> present;
    for(int i=0;i<E;i++)if((stoi(h.substr(i/4,1),nullptr,16)>>(3-i%4))&1){
        on[i]=true;present.push_back(i);
    }
    assert(present.size()==304);
    vector<Triple> paths[E];
    vector<int> affected[E];
    for(auto q:squares){
        vector<int> yes,no;
        for(int e:q)(on[e]?yes:no).push_back(e);
        assert(!no.empty());
        if(no.size()==1){
            int f=no[0];
            paths[f].push_back({yes[0],yes[1],yes[2]});
            for(int y:yes)affected[y].push_back(f);
        }
    }
    // If f is introduced, the removed edges must hit every three-edge path
    // belonging to f. For a fixed f those paths share no edges.
    set<Triple> drops[4];
    for(int f=0;f<E;f++)if(!on[f]){
        const auto &p=paths[f];
        assert(p.size()>=2);
        if(p.size()>3)continue;
        for(int x:p[0])for(int y:p[1]){
            assert(x!=y);
            auto insert3=[&](int z){
                if(x==z||y==z)return;
                Triple d{x,y,z};sort(d.begin(),d.end());drops[3].insert(d);
            };
            if(p.size()==2){
                drops[2].insert({min(x,y),max(x,y),-1});
                for(int z:present)insert3(z);
            }else for(int z:p[2])insert3(z);
        }
    }
    for(int k:{2,3}){
        int neighbours=0;
        for(Triple d:drops[k]){
            int can[18],n=0;
            for(int j=0;j<k;j++){assert(on[d[j]]);on[d[j]]=false;}
            for(int j=0;j<k;j++)for(int f:affected[d[j]]){
                if(find(can,can+n,f)!=can+n)continue;
                bool ok=true;
                for(Triple p:paths[f])if(on[p[0]]&&on[p[1]]&&on[p[2]])ok=false;
                if(ok){assert(n<18);can[n++]=f;}
            }
            if(n>=k){
                Triple a{};
                auto choose=[&](auto &&self,int start,int depth)->void{
                    if(depth==k){
                        ++neighbours;
                        if(!first[k]){
                            cerr<<"Witness k="<<k<<" representative "<<line<<" remove";
                            for(int j=0;j<k;j++)cerr<<" "<<d[j];
                            cerr<<" add";
                            for(int j=0;j<k;j++)cerr<<" "<<a[j];
                            cerr<<endl;first[k]=true;
                        }
                        int u=0,v=0;
                        for(int j=0;j<k;j++){u|=1<<(d[j]/64);v|=1<<(a[j]/64);}
                        shape[{k,__builtin_popcount(u),__builtin_popcount(v)}]+=lab;
                        return;
                    }
                    for(int i=start;i<=n-k+depth;i++){
                        int f=a[depth]=can[i];assert(!on[f]);
                        on[f]=true;bool ok=true;
                        for(int s:touches[f]){
                            auto q=squares[s];
                            if(on[q[0]]&&on[q[1]]&&on[q[2]]&&on[q[3]]){ok=false;break;}
                        }
                        if(ok)self(self,i+1,depth+1);
                        on[f]=false;
                    }
                };
                choose(choose,0,0);
            }
            for(int j=0;j<k;j++)on[d[j]]=true;
        }
        per[k][neighbours]++;
        labelled[k][neighbours]+=lab;
        directed[k]+=lab*neighbours;
        cout<<line<<" "<<k<<" "<<neighbours<<endl;
    }
}
int main(int argc,char**argv){
    assert(argc==2);
    geometry();
    ifstream input(argv[1]);
    string line;getline(input,line);
    assert(line.find("canonical,stabilizer")!=string::npos);
    int num=0;
    while(getline(input,line)){
        stringstream row(line);
        string x,h,s;getline(row,x,',');getline(row,x,',');getline(row,h,',');getline(row,s,',');
        int stab=stoi(s);assert(stab>0&&645120%stab==0);
        count(h,645120/stab,++num);
    }
    assert(input.eof()&&num==1422);
    for(int k:{2,3}){
        assert(directed[k]%2==0);
        cerr<<"k="<<k<<" unordered labelled pairs "<<directed[k]/2<<endl;
        for(auto [n,c]:per[k])cerr<<"  "<<n<<" neighbours: "<<c<<" representatives, "<<labelled[k][n]<<" labelled"<<endl;
    }
    for(auto [k,c]:shape){
        auto r=k;swap(r[1],r[2]);assert(shape.at(r)==c);
        cerr<<"k="<<k[0]<<" deletion dirs "<<k[1]<<" insertion dirs "<<k[2]<<" ordered "<<c<<endl;
    }
}
