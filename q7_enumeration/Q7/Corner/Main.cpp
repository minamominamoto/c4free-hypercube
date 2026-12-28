// Reconstruct four-face frames and optimise completions in the opposite 3-cube.
#include "Rebuild.hpp"
#include <map>
#include <iomanip>
using Three=array<int,3>;
using Four=array<int,4>;
int put(int x,int a,int s){return (x&((1<<a)-1))|(s<<a)|((x>>a)<<(a+1));}
int drop(int x,int a){return (x&((1<<a)-1))|((x>>(a+1))<<a);}
Cube<5> near(const Cube<6>& g,int a,int s){
    Cube<5> v{};
    for(int j=0;j<32;j++)v[j]=drop(g[put(j,a,s)],a);
    return v;
}
struct Ext{
    Cube<6> data{},known{};
    Ext(const Cube<5>& far,int a,int s){
        for(int j=0;j<32;j++){
            int x=put(j,a,s);
            data[x]=put(far[j],a,0);  // bit 5 moves to 6
            known[x]=127^(1<<a);
        }
    }
    bool agrees(const Ext& b)const{
        for(int x=0;x<64;x++)if((data[x]^b.data[x])&known[x]&b.known[x])return false;
        return true;
    }
};
using Index=std::map<Cube<5>,set<Cube<5>>>;
Index build(const set<Cube<6>>& reps){
    Index f;
    for(const auto& g:reps)for(int i=0;i<12;i++)f[near(g,i/2,i%2)];
    for(const auto& g:reps){
        array<int,6> p{0,1,2,3,4,5};
        do{
            Cube<6> to{},back{},z{};
            for(int i=1;i<64;i++){
                to[i]=to[i-low(i)]|(1<<p[bit(i)]);
                back[to[i]]=i;
            }
            for(int x=0;x<64;x++)z[x]=back[g[to[x]]];
            for(int t=0;t<64;t++){
                Cube<5> key{},top{};
                for(int j=0;j<32;j++)key[j]=z[t^j]&31;
                auto it=f.find(key);
                if(it!=f.end()){
                    for(int j=0;j<32;j++)top[j]=z[t^32^j];
                    it->second.insert(top);
                }
            }
        }while(std::next_permutation(p.begin(),p.end()));
    }
    return f;
}
// Precompute a largest eligible subgraph for each allowed inner edge set.
// The code of a triple of lower bounds in 0..4 is in base five.
struct Inner{
    int slot[8][3]{};
    int winner[125][4096];
    int count[4096]{};
    vector<int> masks[9];
    Inner(){
        int e=0;
        for(int i=0;i<3;i++)for(int q=0;q<8;q++)if(!(q>>i&1))
            slot[q][i]=slot[q^(1<<i)][i]=1<<e++;
        assert(e==12);
        vector<int> squares;
        for(int i=0;i<3;i++)for(int j=0;j<i;j++)for(int q=0;q<8;q++)
            if(!((q>>i&1)||(q>>j&1)))squares.push_back(slot[q][i]|slot[q][j]|slot[q^(1<<j)][i]|slot[q^(1<<i)][j]);
        assert(squares.size()==6);
        for(int m=0;m<256;m++)masks[pop(m)].push_back(m);
        for(int m=0;m<4096;m++){
            count[m]=pop(m);
            bool valid=true;
            for(int sq:squares)if((m&sq)==sq)valid=false;
            for(int u=0;u<125;u++){
                int best=-1;
                if(valid && pop(m&15)>=u%5 && pop((m>>4)&15)>=u/5%5 && pop(m>>8)>=u/25)best=m;
                else for(int t=m;t;t-=low(t)){
                    int x=winner[u][m^low(t)];
                    if(x>=0 && (best<0 || count[x]>count[best]))best=x;
                }
                winner[u][m]=best;
            }
        }
        assert(count[winner[0][4095]]==9);
    }
} inner;
struct Record{
    int size=-1;
    Four ax{},side{};
    Cube<7> G{};
    void print(const char* name)const{
        cout<<name<<" maximum "<<size<<'\n';
        if(size<0)return;
        for(int i=0;i<4;i++)cout<<ax[i]<<'='<<side[i]<<' ';
        cout<<"directions";
        for(int n:Piece<7>(G).size)cout<<' '<<n;
        cout<<"\n";
        for(int v:G)cout<<std::hex<<std::setw(2)<<std::setfill('0')<<v;
        cout<<std::dec<<"\n";
    }
} record[2];
int frames=0, feasibleSizes=0, feasiblePairs=0;
void solve(const Cube<7>& g,Four ax,Four side){
    ++frames;
    Piece<7> base(g);
    assert(validate<7>(g)==base.count);
    int fixed=0,opposite=0;
    Four r{};
    for(int i=0;i<4;i++){
        fixed|=1<<ax[i];opposite|=(1-side[i])<<ax[i];
        r[i]=43-base.size[ax[i]];
        if(r[i]<0 || r[i]>8)return;
    }
    ++feasibleSizes;
    Three rem{};
    int k=0,other=0,req=0,place=1;
    bool possible=true;
    for(int a=0;a<7;a++)if(!(fixed>>a&1)){
        rem[k++]=a;
        other+=base.size[a];
        int n=std::max(0,43-base.size[a]);
        if(n>4)possible=false;
        req+=place*n;place*=5;
    }
    assert(k==3);
    int z[8]{},conflict[4][4]{};
    for(int q=0;q<8;q++){
        z[q]=opposite;
        for(int i=0;i<3;i++)z[q]|=((q>>i)&1)<<rem[i];
        assert(!g[z[q]]);
        for(int i=0;i<4;i++)for(int j=0;j<i;j++)
            if((g[z[q]^(1<<ax[i])]>>ax[j]&1) && (g[z[q]^(1<<ax[j])]>>ax[i]&1))
                conflict[i][j]=conflict[j][i]|=1<<q;
    }
    for(int i=0;i<4;i++)for(int j=0;j<i;j++)
        if(r[i]+r[j]>16-pop(conflict[i][j]))return;
    ++feasiblePairs;
    int permit[4][256]{};
    Four order{0,1,2,3},chosen{};
    std::sort(order.begin(),order.end(),[&](int i,int j){return inner.masks[r[i]].size()<inner.masks[r[j]].size();});
    for(int i=0;i<4;i++)for(int m:inner.masks[r[i]]){
        int ok=4095;
        for(int q=0;q<8;q++)if(m>>q&1)for(int j=0;j<3;j++)
            if(!(q>>j&1) && (m>>(q^(1<<j))&1) && (g[z[q]^(1<<ax[i])]>>rem[j]&1))
                ok&=~inner.slot[q][j];
        permit[i][m]=ok;
    }
    for(int mode=0;mode<2;mode++){
        if(mode && !possible)continue;
        auto& ans=record[mode];
        const auto& best=inner.winner[mode?req:0];
        auto go=[&](auto& self,int a,int allowed)->void{
            int h=best[allowed];
            if(h<0 || 172+other+inner.count[h]<=ans.size)return;
            if(a==4){
                Cube<7> v=g;
                for(int q=0;q<8;q++){
                    for(int i=0;i<4;i++)if(chosen[i]>>q&1){
                        int b=1<<ax[i];v[z[q]]|=b;v[z[q]^b]|=b;
                    }
                    for(int j=0;j<3;j++)if(h&inner.slot[q][j])v[z[q]]|=1<<rem[j];
                }
                int total=validate<7>(v);
                assert(total==172+other+inner.count[h]);
                Piece<7> p(v);
                for(int i:ax)assert(p.size[i]==43);
                if(mode)for(int i:rem)assert(p.size[i]>=43);
                ans={total,ax,side,v};return;
            }
            int i=order[a];
            for(int m:inner.masks[r[i]]){
                bool legal=true;
                for(int b=0;b<a;b++){
                    int j=order[b];
                    if(m&chosen[j]&conflict[i][j]){legal=false;break;}
                }
                if(legal){chosen[i]=m;self(self,a+1,allowed&permit[i][m]);}
            }
        };
        go(go,0,4095);
    }
}
int main(){
    auto reps=rebuild();
    assert(reps.size()==122);
    auto index=build(reps);
    cout<<"Q6 representatives "<<reps.size()<<" near sides "<<index.size()<<std::endl;
    for(const auto& g:reps){
        array<vector<Ext>,12> list;
        for(int a=0;a<12;a++)for(const auto& v:index.at(near(g,a/2,a%2)))list[a].emplace_back(v,a/2,a%2);
        for(int a=0;a<8;a++)for(int b=(a/2+1)*2;b<10;b++)for(int c=(b/2+1)*2;c<12;c++)
            for(const auto& A:list[a])for(const auto& B:list[b])if(A.agrees(B))
                for(const auto& C:list[c])if(A.agrees(C) && B.agrees(C)){
                    Cube<7> h{};
                    for(int x=0;x<64;x++){
                        h[x+64]=A.data[x]|B.data[x]|C.data[x];
                        h[x]=g[x]|(h[x+64]&64);
                    }
                    solve(h,{a/2,b/2,c/2,6},{a%2,b%2,c%2,0});
                }
    }
    cout<<"frames "<<frames<<" spoke sizes "<<feasibleSizes<<" pair filter "<<feasiblePairs<<'\n';
    record[0].print("unrestricted-rest");
    record[1].print("minimum-43");
}
