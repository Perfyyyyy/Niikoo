#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace nnue {

constexpr int NUM_FEATURES   = 768;      
constexpr int KING_BUCKETS   = 16;
constexpr int OUTPUT_BUCKETS = 8;
constexpr int MAX_HIDDEN     = 1024;     
constexpr int L2             = 16;
constexpr int L3             = 32;

struct alignas(64) Accumulator {
    int16_t v[2][MAX_HIDDEN];
};

bool load(const std::string& path, std::string* err = nullptr);
bool loadMemory(const unsigned char* data, size_t size, std::string* err = nullptr);
bool loaded();
int  hiddenSize();


constexpr int KING_BUCKET[32] = {0, 1, 2, 3,     4, 5, 6, 7,     8, 8, 9, 9,     8, 8, 9, 9,
                                 10, 10, 11, 11, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15};

inline int kingKey(int perspective, int ksq) {
    int s = perspective == 0 ? ksq : (ksq ^ 56);
    const int mirror = (s & 7) >= 4 ? 1 : 0;
    if (mirror) s ^= 7;
    return (KING_BUCKET[(s >> 3) * 4 + (s & 7)] << 1) | mirror;
}

inline int featureIndex(int perspective, int key, int colour, int pieceType, int sq) {
    int s = perspective == 0 ? sq : (sq ^ 56);
    if (key & 1) s ^= 7;
    const int rel = colour != perspective ? 1 : 0;
    return (key >> 1) * NUM_FEATURES + (rel * 6 + pieceType) * 64 + s;
}


inline int outputBucket(int n) {
    const int b = (n - 2) / 4;                       
    return b < 0 ? 0 : (b > OUTPUT_BUCKETS - 1 ? OUTPUT_BUCKETS - 1 : b);
}

void reset(Accumulator& acc);                                   
void resetPerspective(Accumulator& acc, int perspective);       
void copy(Accumulator& dst, const Accumulator& src);            
void copyPerspective(Accumulator& dst, const Accumulator& src, int perspective);
void addFeature(Accumulator& acc, int perspective, int feature);
void subFeature(Accumulator& acc, int perspective, int feature);
uint32_t netId();                                  
void loadBias(int16_t* dst);                       
void addFeatureRaw(int16_t* a, int feature);
void subFeatureRaw(int16_t* a, int feature);
void updatePerspective(int16_t* dst, const int16_t* src, const int* subs, int ns, const int* adds, int na);
void prefetchFeature(int feature);
void setSimd(bool on);
bool simdActive();
void setVnni(bool on);
const char* simdName();
int evaluate(const Accumulator& acc, int stm, int bucket);

}