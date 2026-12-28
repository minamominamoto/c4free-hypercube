#define SIX_HELPERS
#include "Six.cpp"
int main(){
    int k=0;
    for(int i=1;i<16;i*=2)for(int x=0;x<16;x++)if(!(x&i))E[k++]=(1u<<x)|(1u<<(x|i));
    build(0,32);
    for(int i=24;i>=top;i--)cout<<i<<" "<<all4[i].size()<<" "<<reps4[i].size()<<endl;
    run(53);
}
