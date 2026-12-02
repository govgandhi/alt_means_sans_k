// Mirror Gensim 4.4.0's retained-token stream. No native RNG state is mutated.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int retain_tokens(int tokens,const int32_t* words,const uint32_t* cutoffs,
                              uint64_t state,uint8_t* kept) {
    int count=0;
    for(int i=0;i<tokens;++i) {
        const uint32_t draw=static_cast<uint32_t>(state>>16);
        state=(state*25214903917ULL+11)&281474976710655ULL;
        kept[i]=draw<=cutoffs[words[i]];
        count+=kept[i];
    }
    return count;
}

extern "C" int trace_pairs(int n,int rows,int width,const int32_t* words,const uint8_t* kept,
                            const int32_t* radii,double* counts) {
    int emitted=0,offset=0;
    std::vector<int> ids(width);
    for(int row=0;row<rows;++row) {
        int length=0;
        for(int j=0;j<width;++j)
            if(kept[row*width+j]) ids[length++]=words[row*width+j];
        for(int i=0;i<length;++i) {
            const int radius=radii[offset+i];
            for(int j=std::max(0,i-radius);j<std::min(length,i+radius+1);++j) {
                if(i==j) continue;
                ++counts[ids[j]*n+ids[i]];
                ++emitted;
            }
        }
        offset+=length;
    }
    return emitted;
}
