// Independent local truth tables for the completion step.
#define LIB_SEAMS
#include "Seams.cpp"
#include <random>
int main(){
    init();tables();binom();
    // Every edge subset of a three-cube. Use coordinates (base, i, j).
    // Direct test uses the six square faces, without a matching algorithm.
    L n=0,t=0;
    for(unsigned S=0;S<4096;S++){
        auto get=[&](int v,int d){return (S>>(d*4+del(v,d)))&1;};
        bool ok=true,part=true;
        for(int i=0;i<3;i++)for(int j=i+1;j<3;j++)for(int v=0;v<8;v++)if(!((v>>i|v>>j)&1)){
            if(get(v,i)&&get(v,j)&&get(v^(1<<i),j)&&get(v^(1<<j),i)){
                ok=false;if((i!=1&&j!=1)||(!(v&4)&&i==0&&j==1))part=false;
            }
        }
        U P=0,Q=0,M=0,C=0;
        for(int x=0;x<2;x++){
            if(get(x,2))P|=1<<x;
            if(get(x+2,2))Q|=1<<x;
            if(get(x,1))M|=1<<x;
            if(get(x+4,1))C|=1<<x;
        }
        bool agree=part&&!(P&Q&M&C)&&!(get(4,0)&&get(6,0)&&C==3);
        assert(ok==agree);n+=ok;
        if(ok&&C==3)++t;
    }
    cout<<"Q3 masks 4096 legal "<<n<<" legal with both parallel final edges "<<t<<endl;
    // Every graph contained in the coordinate three-cube, every vertex mask
    // and every requested cardinality. Reference directly enumerates subsets.
    L count=0;
    for(U graph=0;graph<4096;graph++){
        Dir e{};for(int i=0;i<3;i++)for(int k=0;k<4;k++)if(graph>>(4*i+k)&1)e[i]|=1u<<add(k,i,0);
        int good[256];
        for(U mask=0;mask<256;mask++){
            good[mask]=1;
            for(int k=0;k<12;k++)if(graph>>k&1){
                int i=k/4,v=add(k%4,i,0);
                if((mask>>v&1)&&(mask>>(v+(1<<i))&1))good[mask]=0;
            }
        }
        for(U a=0;a<256;a++){
            L c[9]{};
            for(U b=a;;b=(b-1)&a){c[wt(b)]+=good[b];if(!b)break;}
            for(int r=0;r<=8;r++){assert(countIS(e,a,r)==c[r]);count++;}
        }
    }
    cout<<"exact independent-set comparisons "<<count<<endl;
    // Check the packed coordinate maps against explicit endpoints.
    mt19937 rng(4096);
    for(int k=0;k<120;k++)for(int v=0;v<32;v++){
        View y{v,k},x{int(rng()%32),int(rng()%120)};
        Five g{};for(int s=0;s<32;s++){
            if(rng()&1)g[s]|=32;
            for(int d=1;d<32;d*=2)if(!(s&d)&&(rng()&1)){g[s]|=d;g[s^d]|=d;}
        }
        Plane a(g,{0,0}),b(g,y),c=orient(a,y);
        assert(b.e==c.e&&b.m==c.m&&c.profile()==profileMap(a.profile(),y));
        auto w=relative(x,y);
        for(int t=0;t<32;t++)assert((x.v^perm5[x.k].to[w.v^perm5[w.k].to[t]])==(y.v^perm5[y.k].to[t]));
        vector<View> fr,fs;Five h=normFar(g,y);
        for(int i=0;i<32;i++)g[i]&=31,h[i]&=31;
        assert(standard(g,fr)==standard(h,fs)&&fr.size()==fs.size());
    }
    cout<<"coordinate-frame comparisons 3840"<<endl;
}
