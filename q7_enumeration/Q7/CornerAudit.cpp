// A second test for all four-high-side corners, without the interior/spoke tables.
// Shares the Q6 -> Q5 index with Seams.cpp. Counts and branches on physical edges.
#define LIB_SEAMS
#include "Seams.cpp"
using Graph7=array<unsigned char,128>;
int pc(L x){return __builtin_popcountll(x);}
struct Check{
    L group[7]{},universe=0;
    int fixed[7]{},target[7]{},n=0;
    vector<L> nogood;
    bool dfs(L yes,L no){
        for(;;){
            L before=yes|no;
            for(int i=0;i<7;i++){
                L free=group[i]&~(yes|no);
                int left=target[i]-fixed[i]-pc(group[i]&yes);
                if(left<0||left>pc(free))return false;
                if(!left)no|=free;
                else if(left==pc(free))yes|=free;
            }
            for(L m:nogood)if(!(m&no)){
                L z=m&~yes;
                if(!z)return false;
                if((z&(z-1))==0)no|=z;
            }
            if((yes|no)==before)break;
        }
        L free=universe&~(yes|no);
        if(!free)return true;
        L z=free&-free;
        return dfs(yes|z,no)||dfs(yes,no|z);
    }
    bool check(const Graph7& g,int normals,int opposite){
        // Unknown iff at least one endpoint lies in the opposite three-cube.
        assert(wt(normals)==4&&!(opposite&~normals));
        L var[128][7]{};
        for(int x=0;x<128;x++)for(int j=0;j<7;j++)if(!(x>>j&1)){
            int y=x^(1<<j);
            if((x&normals)==opposite||(y&normals)==opposite){
                L bit=L(1)<<n++;
                var[x][j]=var[y][j]=bit;group[j]|=bit;universe|=bit;
            }else{
                assert(((g[x]^g[y])&(1<<j))==0);
                fixed[j]+=g[x]>>j&1;
            }
        }
        assert(n==44);
        for(int x=0;x<128;x++)for(int i=0;i<7;i++)for(int j=0;j<i;j++)if(!(x&((1<<i)|(1<<j)))){
            L m=0;bool absent=false;
            auto addSide=[&](int v,int d){
                if(var[v][d])m|=var[v][d];
                else if(!(g[v]>>d&1))absent=true;
            };
            addSide(x,i);addSide(x,j);addSide(x^(1<<i),j);addSide(x^(1<<j),i);
            if(!absent){assert(m);nogood.push_back(m);}
        }
        vector<int> other;
        for(int j=0;j<7;j++){target[j]=43;if(!(normals>>j&1))other.push_back(j);}
        for(int a=0;a<=3;a++)for(int b=0;b<=3-a;b++){
            target[other[0]]=43+a;target[other[1]]=43+b;target[other[2]]=46-a-b;
            if(dfs(0,0))return true;
        }
        return false;
    }
};
struct Patch{
    int k,side;
    Graph7 g{};
    bool fits(const Patch& b)const{
        int both=127^(1<<k)^(1<<b.k);
        for(int x=64;x<128;x++)if((x>>k&1)==side&&(x>>b.k&1)==b.side)
            if((g[x]^b.g[x])&both)return false;
        return true;
    }
};
int direct(){
    int count=0,wins=0;
    for(auto& h:cores)if(h.size==132){
        vector<Patch> faces[6];
        for(int k=0;k<6;k++)for(int side=0;side<2;side++){
            auto o=h.port[2*k+side];
            for(const auto& e:o.stock->ext[2]){
                Patch p{k,side};auto& perm=perm5[o.u.k];
                for(int x=0;x<64;x++)if((x>>k&1)==side){
                    int v=perm.from[del(x,k)^o.u.v];
                    int bits=e[v];
                    if(bits&32){p.g[x]|=64;p.g[x+64]|=64;}
                    for(int d=0;d<5;d++)if(bits>>d&1){
                        int axis=__builtin_ctz(perm.to[1<<d]);
                        p.g[x+64]|=1<<(axis+(axis>=k));
                    }
                }
                faces[k].push_back(p);
            }
        }
        for(int i=0;i<6;i++)for(int j=0;j<i;j++)for(int k=0;k<j;k++)
          for(const Patch& x:faces[i])for(const Patch& y:faces[j])if(x.fits(y))
            for(const Patch& z:faces[k])if(z.fits(x)&&z.fits(y)){
                Graph7 full{};
                for(int v=0;v<128;v++)
                    full[v]=(v<64?h.h[v]:0)|x.g[v]|y.g[v]|z.g[v];
                int norms=64|(1<<i)|(1<<j)|(1<<k);
                int opposite=norms^((x.side<<i)|(y.side<<j)|(z.side<<k));
                for(int axis:{6,i,j,k}){
                    int total=0;
                    for(int v=0;v<128;v++)if((v^opposite)>>axis&1)total+=wt(full[v]&~(1<<axis));
                    assert(total==264);
                }
                ++count;
                if(Check{}.check(full,norms,opposite))++wins;
            }
    }
    cout<<"Direct edge test: "<<count<<" partial graphs, "<<wins<<" feasible."<<endl;
    assert(count==5886&&wins==0);
    return count;
}
void controls(const string& path){
    ifstream in(path);assert(in);string row;getline(in,row);int count=0;
    while(getline(in,row)){
        auto p=row.find(',',row.find(',')+1)+1;
        string v=row.substr(p,112);Graph7 g{};int m=0;
        for(int d=0;d<7;d++){
            int num=0;
            for(int j=0;j<64;j++){
                unsigned a=stoi(v.substr(16*d+j/4,1),nullptr,16);
                if(a>>(3-j%4)&1){int x=add(j,d,0);g[x]|=1<<d;g[x^(1<<d)]|=1<<d;++num;}
            }
            if(num<43){m=0;break;}
            if(num==43&&wt(m)<4)m|=1<<d;
        }
        if(!m)continue;
        assert(wt(m)==4);
        for(int q=0;q<128;q++)if(!(q&~m)){
            // The routine deliberately ignores all 44 bits incident to this corner.
            assert(Check{}.check(g,m,q));++count;
        }
    }
    cout<<"Known completions recovered: "<<count<<" of 304."<<endl;
    assert(count==304);
}
int main(int argc,char** argv){
    assert(argc==2);init();indexHigh();direct();controls(argv[1]);
}
