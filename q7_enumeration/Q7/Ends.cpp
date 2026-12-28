// The smallest-direction 40 exception and the all-132 high-side exception at 43.
#define LIB_SEAMS
#include "Seams.cpp"
using Slice=array<L,7>;
int pop64(L m){return __builtin_popcountll(m);}
L side[12];  // vertices in one of the twelve faces of the far 6-cube
struct Part{Slice b{};};
struct Score{L triples=0,shapes=0,relaxed=0,tests=0,full=0,possible=0;};
// Indexed by a 12-bit edge mask of Q3. Spokes independent on these
// edges may be present together. The entries record their eight endpoints.
vector<unsigned> spokes[4096][9],insides[10];
void cornerTables(){
    int pairs[256]{};
    auto id=[](int v,int j){return 1<<(4*j+del(v,j));};
    for(int m=0;m<256;m++)
        for(int v=0;v<8;v++)for(int j=0;j<3;j++)
            if((m>>v&1)&&(m>>(v^(1<<j))&1))pairs[m]|=id(v,j);
    int count=0;
    for(int E=0;E<4096;E++){
        for(unsigned m=0;m<256;m++)if(!(pairs[m]&E))spokes[E][wt(m)].push_back(m);
        bool ok=true;
        for(int j=0;j<3;j++)for(int k=0;k<j;k++)for(int v=0;v<8;v++)
           if((E&id(v,j))&&(E&id(v,k))&&(E&id(v^(1<<k),j))&&(E&id(v^(1<<j),k)))ok=false;
        if(ok){++count;assert(wt(E)<=9);insides[wt(E)].push_back(E);}
    }
    assert(count==2902);
}
bool cornerPossible(const U ban[4][4],const int r[4],const U blocked[4],const int minFree[3],int qleft,Score& sc){
    for(U Y:insides[qleft]){
        if(wt(Y&15)<minFree[0]||wt(Y&240)<minFree[1]||wt(Y&3840)<minFree[2])continue;
        ++sc.tests;
        const vector<unsigned>* opts[4]{};
        array<int,4> order{0,1,2,3};bool empty=false;
        for(int i:order){
            opts[i]=&spokes[Y&blocked[i]][r[i]];
            if(opts[i]->empty()){empty=true;break;}
        }
        if(empty)continue;
        ++sc.full;
        sort(order.begin(),order.end(),[&](int a,int b){return opts[a]->size()<opts[b]->size();});
        U chosen[4]{};
        auto dfs=[&](auto& self,int k)->bool{
            if(k==4)return true;
            int i=order[k];U forbidden=0;
            for(int l=0;l<k;l++)forbidden|=ban[i][order[l]]&chosen[order[l]];
            for(U m:*opts[i])if(!(m&forbidden)){
                chosen[i]=m;
                if(self(self,k+1))return true;
            }
            return false;
        };
        if(dfs(dfs,0))return true;
    }
    return false;
}

bool equalOn(const Part& x,const Part& y,int a,int b){
    L v=side[a]&side[b];
    for(int j=0;j<7;j++)if(j!=a/2&&j!=b/2&&((x.b[j]^y.b[j])&v))return false;
    return true;
}
struct Room{
   int F[3],N[4],X[8];Slice d;const Six* h;
   bool edge(int x,int i)const{
       if(i==6)return d[6]>>(x&63)&1;
       if(x&64)return d[i]>>(x-64)&1;
       return ((*h)[x]>>i)&1;
   }
   void compute(const Core& H,int a,int b,int c,const Part& p,const Part& q,const Part& w,Score& sc);
};
void examine(const Core& h,Score& score){
    vector<Part> patch[12];
    for(int a=0;a<12;a++){
        auto op=h.port[a];
        for(auto& r:op.stock->ext[2]){
            Part p;auto& perm=perm5[op.u.k];
            for(int t=0;t<32;t++){
                int y=add(op.u.v^perm.to[t],a/2,a&1);
                int value=add(perm.to[r[t]&31],a/2,0)|((r[t]&32)<<1);
                for(int k=0;k<7;k++)if(value>>k&1)p.b[k]|=1ULL<<y;
            }
            patch[a].push_back(p);
        }
    }
    Room room;
    for(int a=0;a<8;a++)for(int b=a/2*2+2;b<10;b++)for(int c=b/2*2+2;c<12;c++)
        for(const auto& p:patch[a])for(const auto& q:patch[b])if(equalOn(p,q,a,b))
           for(const auto& w:patch[c])if(equalOn(w,p,c,a)&&equalOn(w,q,c,b)){
               ++score.triples;room.compute(h,a,b,c,p,q,w,score);
           }
}
void Room::compute(const Core& H,int a,int b,int c,const Part& p,const Part& q,const Part& w,Score& sc){
    h=&H.h; N[0]=6;N[1]=a/2;N[2]=b/2;N[3]=c/2;
    int need[7]{},qleft=132,nf=0,minI=0;
    for(int j=0;j<7;j++){
        d[j]=p.b[j]|q.b[j]|w.b[j];
        int e=pop64(d[j]);
        if(j!=6){for(int g:H.h)e+=(g>>j)&1;assert(e%2==0);e/=2;}
        need[j]=43-e;
        if(j==6||j==N[1]||j==N[2]||j==N[3]){if(need[j]<0||need[j]>8)return;}
        else{if(need[j]>4)return;F[nf++]=j;minI+=max(0,need[j]);qleft-=e;}
    }
    if(qleft>9||qleft<minI)return;
    ++sc.shapes;
    int base=64;for(int sideID:{a,b,c})if(!(sideID&1))base|=1<<(sideID/2);
    U ban[4][4]{};int r[4];
    for(int v=0;v<8;v++){
        X[v]=base;for(int j=0;j<3;j++)if(v>>j&1)X[v]|=1<<F[j];
        for(int i=0;i<4;i++)for(int j=i+1;j<4;j++)
            if(edge(X[v]^(1<<N[i]),N[j])&&edge(X[v]^(1<<N[j]),N[i]))
                ban[i][j]|=1<<v;
    }
    for(int i=0;i<4;i++){
        r[i]=need[N[i]];
        for(int j=0;j<i;j++){
            ban[i][j]=ban[j][i];if(r[i]+r[j]>16-wt(ban[i][j]))return;
        }
    }
    ++sc.relaxed;
    U blocked[4]{};int minFree[3]{};
    for(int j=0;j<3;j++){
        minFree[j]=need[F[j]];
        for(int v=0;v<8;v++)if(!(v>>j&1))
          for(int i=0;i<4;i++)if(edge(X[v]^(1<<N[i]),F[j]))
              blocked[i]|=1u<<(4*j+del(v,j));
    }
    if(cornerPossible(ban,r,blocked,minFree,qleft,sc))++sc.possible;
}
void tight(){
    cornerTables();
    for(int x=0;x<64;x++)for(int i=0;i<6;i++)side[2*i+(x>>i&1)]|=1ULL<<x;
    Score score;
    for(auto& h:cores)if(h.size==132)examine(h,score);
    cout<<"triples "<<score.triples<<" shape "<<score.shapes<<" pair "<<score.relaxed<<" interiors "<<score.tests<<" four_lists "<<score.full<<" possible "<<score.possible<<endl;
    assert(score.triples==5886&&score.shapes==4416&&score.relaxed==1176&&score.tests>0&&score.possible==0);
}
// When t=40 and the other six directions are all 44, the two j-facets
// may both have 130 edges. Stream these anchors from the low catalogue.
void forty(){
    Report out;materialize();
    for(auto& h:cores)for(int i=0;i<6;i++)for(int s=40;s<=44;s++)run(h,i,132,132,s,out);
    vector<View> views; ifstream in("private/q6-130.bin",ios::binary);assert(in);
    Six g;int n=0;
    while(in.read((char*)g.data(),64)){
        ++n;Core H{g,130};pair<Five,Five> best;bool first=true;
        for(int a=0;a<12;a++){
            auto f=split(g,a/2,a%2);auto k=standard(f.near,views);auto it=dict.find(k);
            H.port[a]={it==dict.end()?nullptr:&it->second,views[0]};
            for(auto v:views){
                auto l=make_pair(k,normFar(f.far,v));
                if(first||l<best){best=l;first=false;H.aut=0;}
                H.aut+=(l==best);
            }
        }
        assert(H.aut&&46080%H.aut==0);
        for(int i=0;i<6;i++)if(H.port[2*i].stock&&H.port[2*i+1].stock)run(H,i,132,132,44,out);
    }
    assert(n==1311829&&in.eof()&&in.gcount()==0);
    out.show();
}
int main(int argc,char**argv){
    assert(argc==2);init();tables();binom();indexHigh();
    if(string(argv[1])=="43")tight();else{assert(string(argv[1])=="40");forty();}
    cerr<<"seconds "<<sec()<<endl;
}
