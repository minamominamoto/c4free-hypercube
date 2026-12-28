// Half-walk method. Columns index sources of one parity, so x/2 is unique.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef NDEBUG
#error Enable assertions
#endif
using namespace std;
using U=uint64_t;
using Matrix=array<array<U,64>,128>;
int main(int argc,char** argv){
    assert(argc==2);
    ifstream f(argv[1]);
    string s;
    getline(f,s);
    assert(s=="parent,type,canonical,stabilizer" || s=="parent,type,canonical,stabilizer\r");
    int rows=0;
    while(getline(f,s)){
        for(int j=0;j<2;j++){auto pos=s.find(',');assert(pos!=string::npos);s.erase(0,pos+1);}
        assert(s.find(',')==112);s.resize(112);
        assert(s.find_first_not_of("0123456789abcdef")==string::npos);
        array<vector<int>,128> edges;
        int q=0,links=0;
        for(int d=1;d<128;d*=2)for(int x=0;x<128;x++)if(!(x&d)){
            char c=s[q/4];int a=(c<='9'?c-'0':10+c-'a');
            if((a>>(3-q%4))&1){edges[x].push_back(x+d);edges[x+d].push_back(x);links++;}
            q++;
        }
        assert(links==304 && q==448);
        for(const auto &e:edges)assert(e.size()==4 || e.size()==5);
        U vals[10][128]={};
        for(int a=0;a<2;a++){
            Matrix m{};
            for(int x=0;x<128;x++)if(__builtin_parity(x)==a)m[x][x/2]=1;
            for(int k=1;k<=10;k++)for(int x=0;x<128;x++)if(__builtin_parity(x)==((k+a)&1)){
                auto &row=m[x];row.fill(0);
                for(int y:edges[x])for(int j=0;j<64;j++)row[j]+=m[y][j];
                // (A^(2k))[x,x] = sum_j (A^k)[x,j]^2 <= 5^20 < 2^47.
                for(U b:row) vals[k-1][x]+=b*b;
            }
        }
        for(auto &v:vals){for(U a:v) cout<<a<<" ";cout<<"\n";}
        ++rows;
    }
    assert(f.eof() && rows==1422 && cout.good());
}
