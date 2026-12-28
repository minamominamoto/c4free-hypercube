// Compute each theta count by meeting the walks in the middle.
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef NDEBUG
#error Assertions required
#endif
using namespace std;
using Row=array<uint32_t,128>;
using Mat=array<Row,128>;
using U=uint64_t;
int main(){
    for(int n:{5,6,7}){
        int N=1<<n;
        ifstream f(n==7?"../census.csv":("q"+to_string(n)+".txt"));
        string s; if(n==7)getline(f,s);
        int id=0;
        while(getline(f,s)){
            if(n==7){
                for(int j=0;j<2;j++){assert(s.find(',')!=string::npos);s.erase(0,s.find(',')+1);}
                s=s.substr(0,s.find(','));
            }
            assert(int(s.size())==n*N/8 && s.find_first_not_of("0123456789abcdef")==string::npos);
            int q=0,m=0;
            array<vector<int>,128> adj;
            for(int d=1;d<N;d*=2)for(int x=0;x<N;x++)if(!(x&d)){
                char c=s[q/4];int a=(c<='9'?c-'0':10+c-'a');
                if((a>>(3-q%4))&1){adj[x].push_back(x+d);adj[x+d].push_back(x);++m;}
                ++q;
            }
            assert(m==(n==5?56:n==6?132:304));
            Mat a{},b{},prev{};
            for(int x=0;x<N;x++){assert(adj[x].size()<=5);a[x][x]=1;}
            for(int k=1;k<=(n+1)/2;k++){
                b={};
                for(int x=0;x<N;x++)for(int y:adj[x])for(int j=0;j<N;j++)b[x][j]+=a[y][j];
                prev=a;a=b;
            }
            const Mat& second=(n&1)?prev:a;
            U total=0;
            for(int x=0;x<N;x++)for(int y=0;y<N;y++){
                if(__builtin_parity(x^y)!=(n&1))continue;
                U z=0;
                for(int j=0;j<N;j++)z+=U(a[x][j])*second[y][j];
                // At most 2^14 terms, each <= (5^7)^3, hence total < 2^63.
                assert(z<=78125);
                total+=z*z*z;
            }
            cout<<n<<" "<<++id<<" "<<total<<"\n";
        }
        assert(f.eof() && id==(n==5?11:n==6?122:1422));
    }
}
