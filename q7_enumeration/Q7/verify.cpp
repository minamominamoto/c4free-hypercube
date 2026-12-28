// Independent lower-bound verifier. No search routines needed.
// Compile with assertions enabled. Use ./verify [one-or-more-csv-files].
// canonical uses all 5040 times 128 relabelings, without classification filters.
#define main unused_driver
#include "orbits.cpp"
#undef main
int main(int argc,char**argv){
    assert(argc>=2);
    array<int,7> pi={0,1,2,3,4,5,6};
    do{
        Graph p{};
        for(int j=0;j<128;j++)for(int d=0;d<7;d++)p[j]|=((j>>d)&1)<<pi[d];
        perms.push_back(p);
    }while(next_permutation(pi.begin(),pi.end()));
    map<Graph,int> known;long long labelled=0;
    map<int,int> counts;
    for(int z=1;z<argc;z++){
        ifstream f(argv[z]);string line;assert(f.good());
        getline(f,line);int checked=0;
        while(getline(f,line)){
            auto r=fields(line);assert(r.size()==4&&r[2].size()==112);
            Graph g{};decode(g,r[2],7,0,true);validate(g);
            int matches=0;for(int x=0;x<64;x++)matches+=(g[x]==g[127-x]);
            counts[matches]++;
            auto [a,s]=canonical(g);
            assert(!known.count(a)&&s==stoi(r[3]));
            known[a]=s;labelled+=645120/s;checked++;
        }
        cout<<argv[z]<<" verified "<<checked<<" distinct classes."<<endl;
    }
    cout<<"No collisions. Total "<<known.size()<<" orbits, "<<labelled<<" labelled solutions.\n";
    cout<<"Orbits by matching pairs";for(auto [a,b]:counts)cout<<" "<<a<<"="<<b;
    cout<<endl;
}
