#include "nnue.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <cpuid.h>
#define NNUE_X86 1
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 12)
#define NNUE_AVXVNNI 1
#endif
#endif

namespace nnue {

namespace {
struct Net {
    int hidden = 0, qa = 255, qw = 512, scale = 400;
    std::vector<int16_t> ftW, ftB;
    std::vector<int8_t>  l2W8;                      
    std::vector<float>   s2;                        
    std::vector<float>   l2B, l3WT, l3B, outW, outB;   
};
Net g_net;
bool g_loaded = false;
uint32_t g_netId = 0;        
bool g_avx2 = false;         
bool g_simdAllowed = true;
int  g_vnni = 0;             
bool g_vnniAllowed = true;   
bool fail(std::string* err, const char* msg) { if (err) *err = msg; return false; }

struct Reader {
    const unsigned char* p;
    size_t left;
    bool get(void* dst, size_t n) {
        if (n > left) return false;
        std::memcpy(dst, p, n); p += n; left -= n;
        return true;
    }
};

template <class T>
bool readVec(Reader& r, std::vector<T>& v, size_t n) {
    v.resize(n);
    return r.get(v.data(), n * sizeof(T));
}
}

bool loadMemory(const unsigned char* data, size_t size, std::string* err) {
    Reader r{data, size};
    char magic[8];
    if (!r.get(magic, 8)) return fail(err, "bad net header");
    if (std::memcmp(magic, "CHSNNUE1", 8) == 0 || std::memcmp(magic, "CHSNNUE2", 8) == 0) {
        return fail(err, "this is an old (v1/v2) net; the engine needs a v3 net, retrain with the new train.py");
    }
    uint32_t hidden = 0, kb = 0, ob = 0, l2 = 0, l3 = 0; int32_t qa = 0, qw = 0, scale = 0;
    if (std::memcmp(magic, "CHSNNUE3", 8) != 0 || !r.get(&hidden, 4) || !r.get(&qa, 4) ||
        !r.get(&qw, 4) || !r.get(&scale, 4) || !r.get(&kb, 4) ||
        !r.get(&ob, 4) || !r.get(&l2, 4) || !r.get(&l3, 4)) {
        return fail(err, "bad net header");
    }
    if (hidden == 0 || hidden > (uint32_t)MAX_HIDDEN || (hidden % 64) || qa <= 0 || qa > 255 || qw <= 0 || scale <= 0 ||
        kb != (uint32_t)KING_BUCKETS || ob != (uint32_t)OUTPUT_BUCKETS || l2 != (uint32_t)L2 || l3 != (uint32_t)L3) {
        return fail(err, "unsupported net parameters");
    }
    Net n;                                          
    n.hidden = (int)hidden; n.qa = qa; n.qw = qw; n.scale = scale;
    const size_t H = hidden;
    std::vector<int16_t> l2W16;
    std::vector<float> l3W;
    bool ok = readVec(r, n.ftW, (size_t)KING_BUCKETS * NUM_FEATURES * H) && readVec(r, n.ftB, H) &&
              readVec(r, l2W16, (size_t)OUTPUT_BUCKETS * L2 * H) && readVec(r, n.l2B, (size_t)OUTPUT_BUCKETS * L2) &&
              readVec(r, l3W, (size_t)OUTPUT_BUCKETS * L3 * L2) && readVec(r, n.l3B, (size_t)OUTPUT_BUCKETS * L3) &&
              readVec(r, n.outW, (size_t)OUTPUT_BUCKETS * L3) && readVec(r, n.outB, (size_t)OUTPUT_BUCKETS);
    const bool extra = ok && r.left != 0;      
    if (!ok || extra) return fail(err, "net file has the wrong size");

    n.l2W8.resize(l2W16.size());
    n.s2.resize((size_t)OUTPUT_BUCKETS * L2);
    for (size_t row = 0; row < (size_t)OUTPUT_BUCKETS * L2; ++row) {
        int rowMax = 0;
        for (size_t i = 0; i < H; ++i) rowMax = std::max(rowMax, std::abs((int)l2W16[row * H + i]));
        const double s = rowMax <= 64 ? 1.0 : 64.0 / rowMax;
        for (size_t i = 0; i < H; ++i) {
            long v = std::lround((double)l2W16[row * H + i] * s);
            n.l2W8[row * H + i] = (int8_t)std::max(-64L, std::min(64L, v));
        }
        n.s2[row] = (float)(1.0 / ((double)qa * qa / 256.0 * qw * s));
    }
    n.l3WT.resize(l3W.size());
    for (size_t b = 0; b < (size_t)OUTPUT_BUCKETS; ++b)
        for (size_t k = 0; k < (size_t)L3; ++k)
            for (size_t j = 0; j < (size_t)L2; ++j) n.l3WT[(b * L2 + j) * L3 + k] = l3W[(b * L3 + k) * L2 + j];

    g_net = std::move(n);
    ++g_netId;
#ifdef NNUE_X86
    __builtin_cpu_init();
    g_avx2 = __builtin_cpu_supports("avx2");
    g_vnni = 0;
    if (g_avx2) {
#ifdef NNUE_AVXVNNI
        unsigned a = 0, b = 0, c = 0, d = 0;            
        if (__get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 4))) g_vnni = 1;
#endif
        if (g_vnni == 0 && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl")) g_vnni = 2;
    }
#endif
    g_loaded = true;
    return true;
}

bool load(const std::string& path, std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail(err, "cannot open net file");
    std::vector<unsigned char> buf;
    unsigned char chunk[1 << 16];
    size_t got;
    while ((got = std::fread(chunk, 1, sizeof(chunk), f)) > 0) buf.insert(buf.end(), chunk, chunk + got);
    std::fclose(f);
    return loadMemory(buf.data(), buf.size(), err);
}


bool loaded()        { return g_loaded; }
int  hiddenSize()    { return g_net.hidden; }

void resetPerspective(Accumulator& acc, int perspective) {
    std::memcpy(acc.v[perspective], g_net.ftB.data(), (size_t)g_net.hidden * sizeof(int16_t));
}

void reset(Accumulator& acc) {
    resetPerspective(acc, 0);
    resetPerspective(acc, 1);
}

void copy(Accumulator& dst, const Accumulator& src) {
    for (int p = 0; p < 2; ++p)
        std::memcpy(dst.v[p], src.v[p], (size_t)g_net.hidden * sizeof(int16_t));
}

void copyPerspective(Accumulator& dst, const Accumulator& src, int perspective) {
    std::memcpy(dst.v[perspective], src.v[perspective], (size_t)g_net.hidden * sizeof(int16_t));
}

#ifdef NNUE_X86
__attribute__((target("avx2"))) static void addAVX2(int16_t* a, const int16_t* w, int n) {
    for (int i = 0; i < n; i += 16)
        _mm256_storeu_si256((__m256i*)(a + i), _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(a + i)),
                                                                _mm256_loadu_si256((const __m256i*)(w + i))));
}
__attribute__((target("avx2"))) static void subAVX2(int16_t* a, const int16_t* w, int n) {
    for (int i = 0; i < n; i += 16)
        _mm256_storeu_si256((__m256i*)(a + i), _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(a + i)),
                                                                _mm256_loadu_si256((const __m256i*)(w + i))));
}
#endif

static inline const int16_t* featureRow(int feature) { return g_net.ftW.data() + (size_t)feature * g_net.hidden; }

void addFeatureRaw(int16_t* a, int feature) {
    const int H = g_net.hidden;
    const int16_t* w = featureRow(feature);
#ifdef NNUE_X86
    if (g_avx2 && g_simdAllowed) { addAVX2(a, w, H); return; }       
#endif
    for (int i = 0; i < H; ++i) a[i] = (int16_t)(a[i] + w[i]);
}

void subFeatureRaw(int16_t* a, int feature) {
    const int H = g_net.hidden;
    const int16_t* w = featureRow(feature);
#ifdef NNUE_X86
    if (g_avx2 && g_simdAllowed) { subAVX2(a, w, H); return; }
#endif
    for (int i = 0; i < H; ++i) a[i] = (int16_t)(a[i] - w[i]);
}

void addFeature(Accumulator& acc, int perspective, int feature) { addFeatureRaw(acc.v[perspective], feature); }
void subFeature(Accumulator& acc, int perspective, int feature) { subFeatureRaw(acc.v[perspective], feature); }

uint32_t netId() { return g_netId; }
void loadBias(int16_t* dst) { std::memcpy(dst, g_net.ftB.data(), (size_t)g_net.hidden * sizeof(int16_t)); }

#ifdef NNUE_X86

template <int NS, int NA>
__attribute__((target("avx2"))) static void updateAVX2(int16_t* dst, const int16_t* src, const int16_t* const* sw,
                                                       const int16_t* const* aw, int n) {
    for (int i = 0; i < n; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
        for (int s = 0; s < NS; ++s) v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(sw[s] + i)));
        for (int a = 0; a < NA; ++a) v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(aw[a] + i)));
        _mm256_storeu_si256((__m256i*)(dst + i), v);
    }
}
#endif

void updatePerspective(int16_t* dst, const int16_t* src, const int* subs, int ns, const int* adds, int na) {
    const int H = g_net.hidden;
    const int16_t* sw[4];
    const int16_t* aw[4];
    for (int i = 0; i < ns; ++i) sw[i] = featureRow(subs[i]);
    for (int i = 0; i < na; ++i) aw[i] = featureRow(adds[i]);
#ifdef NNUE_X86
    if (g_avx2 && g_simdAllowed) {
        switch (ns * 5 + na) {                                      
            case 0:        if (dst != src) std::memcpy(dst, src, (size_t)H * sizeof(int16_t)); return;   
            case 1 * 5 + 1: updateAVX2<1, 1>(dst, src, sw, aw, H); return;                               
            case 2 * 5 + 1: updateAVX2<2, 1>(dst, src, sw, aw, H); return;                               
            case 2 * 5 + 2: updateAVX2<2, 2>(dst, src, sw, aw, H); return;                               
            default: break;
        }
    }
#endif
    for (int i = 0; i < H; ++i) {
        int v = src[i];
        for (int s = 0; s < ns; ++s) v -= sw[s][i];
        for (int a = 0; a < na; ++a) v += aw[a][i];
        dst[i] = (int16_t)v;
    }
}

void setSimd(bool on) { g_simdAllowed = on; }
bool simdActive()     { return g_avx2 && g_simdAllowed; }

void prefetchFeature(int feature) {
    if (!g_loaded) return;
    const char* p = (const char*)featureRow(feature);
    const char* end = p + (size_t)g_net.hidden * sizeof(int16_t);
    for (; p < end; p += 64) __builtin_prefetch(p, 0, 3);   
    __builtin_prefetch(end - 1, 0, 3);                      
}

void setVnni(bool on) { g_vnniAllowed = on; }
const char* simdName() {
    if (!(g_avx2 && g_simdAllowed)) return "plain";
    if (g_vnniAllowed && g_vnni == 1) return "avx-vnni";
    if (g_vnniAllowed && g_vnni == 2) return "avx512-vnni";
    return "avx2";
}

static_assert(L2 % 4 == 0 && L3 % 8 == 0, "AVX2 tail assumes L2 % 4 == 0 and L3 % 8 == 0");

static void denseIntPlain(const Accumulator& acc, int stm, int bucket, int32_t z[L2]) {
    const Net& n = g_net;
    const int H = n.hidden, half = H / 2, qa = n.qa;
    uint8_t x[MAX_HIDDEN];
    for (int side = 0; side < 2; ++side) {
        const int16_t* a = acc.v[side == 0 ? stm : (stm ^ 1)];
        uint8_t* dst = x + side * half;
        for (int i = 0; i < half; ++i) {
            const int c0 = std::max(0, std::min((int)a[i], qa));
            const int c1 = std::max(0, std::min((int)a[i + half], qa));
            dst[i] = (uint8_t)((c0 * c1 + 128) >> 8);
        }
    }
    const int8_t* w2 = n.l2W8.data() + (size_t)bucket * L2 * H;
    for (int j = 0; j < L2; ++j) {
        const int8_t* wj = w2 + (size_t)j * H;
        int32_t sum = 0;
        for (int i = 0; i < H; ++i) sum += (int32_t)x[i] * (int32_t)wj[i];
        z[j] = sum;
    }
}

static float tailPlain(const int32_t z[L2], int bucket) {
    const Net& n = g_net;
    float h2[L2];
    for (int j = 0; j < L2; ++j) {
        const float v = (float)z[j] * n.s2[(size_t)bucket * L2 + j] + n.l2B[(size_t)bucket * L2 + j];
        h2[j] = std::max(0.f, std::min(1.f, v));
    }
    float h3[L3];
    for (int k = 0; k < L3; ++k) h3[k] = n.l3B[(size_t)bucket * L3 + k];
    const float* w3 = n.l3WT.data() + (size_t)bucket * L2 * L3;
    for (int j = 0; j < L2; ++j)
        for (int k = 0; k < L3; ++k) h3[k] = h3[k] + w3[j * L3 + k] * h2[j];
    for (int k = 0; k < L3; ++k) h3[k] = std::max(0.f, std::min(1.f, h3[k]));
    const float* wo = n.outW.data() + (size_t)bucket * L3;
    float t[8];
    for (int l = 0; l < 8; ++l) {
        t[l] = wo[l] * h3[l];
        for (int c = 1; c < L3 / 8; ++c) t[l] = t[l] + wo[c * 8 + l] * h3[c * 8 + l];
    }
    const float u0 = t[0] + t[4], u1 = t[1] + t[5], u2 = t[2] + t[6], u3 = t[3] + t[7];
    const float total = (u0 + u2) + (u1 + u3);
    return n.outB[bucket] + total;
}

#ifdef NNUE_X86
__attribute__((always_inline, target("avx2"))) static inline void packPairwiseAVX2(const Accumulator& acc, int stm, uint8_t* x) {
    const Net& n = g_net;
    const int H = n.hidden, half = H / 2;
    const __m256i zero = _mm256_setzero_si256(), qmax = _mm256_set1_epi16((short)n.qa), rnd = _mm256_set1_epi16(128);
    for (int side = 0; side < 2; ++side) {
        const int16_t* a = acc.v[side == 0 ? stm : (stm ^ 1)];
        uint8_t* dst = x + side * half;
        for (int i = 0; i < half; i += 32) {
            __m256i p[2];
            for (int h = 0; h < 2; ++h) {
                const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(a + i + 16 * h)), zero), qmax);
                const __m256i c1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(a + i + 16 * h + half)), zero), qmax);
                p[h] = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(c0, c1), rnd), 8);
            }
            _mm256_store_si256((__m256i*)(dst + i), _mm256_permute4x64_epi64(_mm256_packus_epi16(p[0], p[1]), 0xD8));
        }
    }
}

__attribute__((target("avx2"))) static void denseIntAVX2(const Accumulator& acc, int stm, int bucket, int32_t z[L2]) {
    const Net& n = g_net;
    const int H = n.hidden;
    alignas(32) uint8_t x[MAX_HIDDEN];
    packPairwiseAVX2(acc, stm, x);
    const __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1);
    const int8_t* w2 = n.l2W8.data() + (size_t)bucket * L2 * H;
    for (int j = 0; j < L2; j += 4) {
        const int8_t* w0 = w2 + (size_t)j * H;
        __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        for (int i = 0; i < H; i += 32) {
            const __m256i xv = _mm256_load_si256((const __m256i*)(x + i));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w0 + i))), ones));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w0 + H + i))), ones));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w0 + 2 * H + i))), ones));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256((const __m256i*)(w0 + 3 * H + i))), ones));
        }
        const __m256i h01 = _mm256_hadd_epi32(s0, s1), h23 = _mm256_hadd_epi32(s2, s3);
        const __m256i h   = _mm256_hadd_epi32(h01, h23);
        _mm_storeu_si128((__m128i*)(z + j), _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
    }
}

#define NNUE_DENSE_VNNI_BODY(DPBUSD)                                                                                    \
    const Net& n = g_net;                                                                                               \
    const int H = n.hidden;                                                                                             \
    alignas(32) uint8_t x[MAX_HIDDEN];                                                                                  \
    packPairwiseAVX2(acc, stm, x);                                                                                      \
    const __m256i zero = _mm256_setzero_si256();                                                                        \
    const int8_t* w2 = n.l2W8.data() + (size_t)bucket * L2 * H;                                                         \
    for (int j = 0; j < L2; j += 4) {                                                                                   \
        const int8_t* w0 = w2 + (size_t)j * H;                                                                          \
        __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;                                                             \
        for (int i = 0; i < H; i += 32) {                                                                               \
            const __m256i xv = _mm256_load_si256((const __m256i*)(x + i));                                              \
            s0 = DPBUSD(s0, xv, _mm256_loadu_si256((const __m256i*)(w0 + i)));                                          \
            s1 = DPBUSD(s1, xv, _mm256_loadu_si256((const __m256i*)(w0 + H + i)));                                      \
            s2 = DPBUSD(s2, xv, _mm256_loadu_si256((const __m256i*)(w0 + 2 * H + i)));                                  \
            s3 = DPBUSD(s3, xv, _mm256_loadu_si256((const __m256i*)(w0 + 3 * H + i)));                                  \
        }                                                                                                               \
        const __m256i h01 = _mm256_hadd_epi32(s0, s1), h23 = _mm256_hadd_epi32(s2, s3);                                 \
        const __m256i h   = _mm256_hadd_epi32(h01, h23);                                                                \
        _mm_storeu_si128((__m128i*)(z + j), _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));  \
    }

#ifdef NNUE_AVXVNNI
__attribute__((target("avx2,avxvnni"))) static void denseIntAVXVNNI(const Accumulator& acc, int stm, int bucket, int32_t z[L2]) {
    NNUE_DENSE_VNNI_BODY(_mm256_dpbusd_avx_epi32)
}
#endif
__attribute__((target("avx2,avx512f,avx512vl,avx512vnni"))) static void denseIntAVX512VNNI(const Accumulator& acc, int stm, int bucket, int32_t z[L2]) {
    NNUE_DENSE_VNNI_BODY(_mm256_dpbusd_epi32)
}
#undef NNUE_DENSE_VNNI_BODY

__attribute__((target("avx2"))) static float tailAVX2(const int32_t z[L2], int bucket) {
    const Net& n = g_net;
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.f);
    alignas(32) float h2[L2];
    for (int j = 0; j < L2; j += 8) {
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(z + j))),
                                               _mm256_loadu_ps(n.s2.data() + (size_t)bucket * L2 + j)),
                                 _mm256_loadu_ps(n.l2B.data() + (size_t)bucket * L2 + j));
        _mm256_store_ps(h2 + j, _mm256_min_ps(_mm256_max_ps(v, zero), one));
    }
    __m256 h3[L3 / 8];
    for (int c = 0; c < L3 / 8; ++c) h3[c] = _mm256_loadu_ps(n.l3B.data() + (size_t)bucket * L3 + c * 8);
    const float* w3 = n.l3WT.data() + (size_t)bucket * L2 * L3;
    for (int j = 0; j < L2; ++j) {
        const __m256 hj = _mm256_broadcast_ss(h2 + j);
        for (int c = 0; c < L3 / 8; ++c)
            h3[c] = _mm256_add_ps(h3[c], _mm256_mul_ps(hj, _mm256_loadu_ps(w3 + j * L3 + c * 8)));
    }
    const float* wo = n.outW.data() + (size_t)bucket * L3;
    __m256 t = zero;
    for (int c = 0; c < L3 / 8; ++c) {
        const __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(wo + c * 8), _mm256_min_ps(_mm256_max_ps(h3[c], zero), one));
        t = c == 0 ? prod : _mm256_add_ps(t, prod);
    }
    __m128 u = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));   
    u = _mm_add_ps(u, _mm_movehl_ps(u, u));                                          
    u = _mm_add_ss(u, _mm_shuffle_ps(u, u, 1));                                      
    return n.outB[bucket] + _mm_cvtss_f32(u);
}
#endif

int evaluate(const Accumulator& acc, int stm, int bucket) {
    bucket = std::max(0, std::min(bucket, OUTPUT_BUCKETS - 1));
    alignas(32) int32_t z[L2];
    float o;
#ifdef NNUE_X86
    if (g_avx2 && g_simdAllowed) {
#ifdef NNUE_AVXVNNI
        if (g_vnniAllowed && g_vnni == 1) denseIntAVXVNNI(acc, stm, bucket, z); else
#endif
        if (g_vnniAllowed && g_vnni == 2) denseIntAVX512VNNI(acc, stm, bucket, z);
        else denseIntAVX2(acc, stm, bucket, z);
        o = tailAVX2(z, bucket);
    } else
#endif
    {
        denseIntPlain(acc, stm, bucket, z);
        o = tailPlain(z, bucket);
    }
    return (int)(o * (float)g_net.scale);              
}

} 