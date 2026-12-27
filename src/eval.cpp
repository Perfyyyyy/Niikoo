#include "eval.hpp"
#include "nnue.hpp"
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstdlib>

using namespace chess;
extern "C" const unsigned char g_netData[], g_netEnd[]; 
namespace {

typedef uint64_t U64;
inline int popcnt(U64 b) { return __builtin_popcountll(b); }
inline int popLsb(U64& b) { int s = __builtin_ctzll(b); b &= b - 1; return s; }
const int MG_VAL[5] = {100, 336, 338, 500, 966};     
const int PHASE_W[5] = {0, 1, 1, 2, 4};              
const U64 LIGHT_SQ = 0x55AA55AA55AA55AAULL;
const PieceType PT[6] = {PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP, PieceType::ROOK, PieceType::QUEEN, PieceType::KING};

} 

static int g_nnEgMask = 3;
static const int NN_EG_MOPUP = 1, NN_EG_DRAWISH = 2, NN_EG_OCB = 4;
int nnueAdjust(const Board& b, int stmScore) {
    const int mask = g_nnEgMask;
    if (!mask) return stmScore;

    int cnt[2][5];                                          
    U64 bishops[2];
    int phase = 0;
    for (int c = 0; c < 2; ++c) {
        const Color col = c == 0 ? Color::WHITE : Color::BLACK;
        for (int pt = 0; pt < 5; ++pt) {
            const U64 bb = b.pieces(PT[pt], col).getBits();
            cnt[c][pt] = popcnt(bb);
            if (pt == 2) bishops[c] = bb;
            if (pt > 0) phase += cnt[c][pt] * PHASE_W[pt];
        }
    }
    if (phase > 10) return stmScore;                       

    const int stm = b.sideToMove() == Color::WHITE ? 0 : 1;
    int white = stm == 0 ? stmScore : -stmScore;           
    int mat[2], np[2];                                      
    for (int c = 0; c < 2; ++c) {
        np[c] = 0;
        for (int pt = 1; pt < 5; ++pt) np[c] += cnt[c][pt] * MG_VAL[pt];
        mat[c] = np[c] + cnt[c][0] * MG_VAL[0];
    }

    if (mask & NN_EG_MOPUP) {
        const U64 wk = b.pieces(PieceType::KING, Color::WHITE).getBits();
        const U64 bk = b.pieces(PieceType::KING, Color::BLACK).getBits();
        const int diff = mat[0] - mat[1];
        if (std::abs(diff) >= 300 && wk && bk) {
            const int kingSq[2] = {__builtin_ctzll(wk), __builtin_ctzll(bk)};
            const int w = diff > 0 ? 0 : 1, l = w ^ 1;
            const int lf = kingSq[l] & 7, lr = kingSq[l] >> 3, wf = kingSq[w] & 7, wr = kingSq[w] >> 3;
            const int cornerDist = std::max(3 - lf, lf - 4) + std::max(3 - lr, lr - 4);  
            const int kingDist = std::abs(lf - wf) + std::abs(lr - wr);
            const int bonus = (6 * cornerDist + 3 * (14 - kingDist)) * (24 - phase) / 24;   
            white += w == 0 ? bonus : -bonus;
        }
    }

    if (mask & (NN_EG_DRAWISH | NN_EG_OCB)) {
        const int strong = white > 0 ? 0 : 1, weak = strong ^ 1;
        const int pawnsStrong = cnt[strong][0], pawnsWeak = cnt[weak][0];
        const bool noNRQ = !(cnt[0][1] | cnt[1][1] | cnt[0][3] | cnt[1][3] | cnt[0][4] | cnt[1][4]);
        const bool noNQ  = !(cnt[0][1] | cnt[1][1] | cnt[0][4] | cnt[1][4]);
        const bool ocb = cnt[0][2] == 1 && cnt[1][2] == 1 &&
                         ((bishops[0] & LIGHT_SQ) != 0) != ((bishops[1] & LIGHT_SQ) != 0);
        int sf = 64;
        if ((mask & NN_EG_OCB) && ocb && noNRQ)
            sf = std::min(64, 22 + 3 * pawnsStrong);                         
        else if ((mask & NN_EG_OCB) && ocb && noNQ && cnt[0][3] == 1 && cnt[1][3] == 1)
            sf = 48;                                                         
        else if ((mask & NN_EG_DRAWISH) && pawnsStrong == 0 && pawnsWeak == 0 && np[strong] - np[weak] <= 340)
            sf = 6;                                                          
        else if ((mask & NN_EG_DRAWISH) && pawnsStrong == 0 && pawnsWeak == 0 && np[weak] == 0 &&
                 np[strong] == 2 * MG_VAL[1] && cnt[strong][1] == 2)
            sf = 6;                                                          
        if (sf != 64) white = white * (phase * 64 + (24 - phase) * sf) / (24 * 64);
    }
    return stm == 0 ? white : -white;
}

namespace {
static int nnueSide(const Board& b) {
    nnue::Accumulator acc;
    nnueRefresh(b, acc);
    const int bucket = nnue::outputBucket(popcnt(b.occ().getBits()));
    int s = nnue::evaluate(acc, b.sideToMove() == Color::WHITE ? 0 : 1, bucket);
    s = nnueAdjust(b, s);
    return std::max(-20000, std::min(20000, s));        
}

constexpr size_t EVAL_CACHE_SIZE = 1 << 20;                      
std::vector<uint64_t> evalCache(EVAL_CACHE_SIZE, 0);
}

void nnueRefresh(const Board& b, nnue::Accumulator& acc) {
    int key[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        const U64 k = b.pieces(PieceType::KING, p == 0 ? Color::WHITE : Color::BLACK).getBits();
        if (k) key[p] = nnue::kingKey(p, __builtin_ctzll(k));
    }
    nnue::reset(acc);
    for (int c = 0; c < 2; ++c) {
        const Color col = c == 0 ? Color::WHITE : Color::BLACK;
        for (int pt = 0; pt < 6; ++pt) {
            U64 bb = b.pieces(PT[pt], col).getBits();
            while (bb) {
                const int sq = popLsb(bb);
                nnue::addFeature(acc, 0, nnue::featureIndex(0, key[0], c, pt, sq));
                nnue::addFeature(acc, 1, nnue::featureIndex(1, key[1], c, pt, sq));
            }
        }
    }
}

int evaluate(const Board& b) {
    const int s = nnueSide(b);
    return b.sideToMove() == Color::WHITE ? s : -s;
}

int evalSide(const Board& b) {
    const uint64_t key = b.hash();
    uint64_t& slot = evalCache[key & (EVAL_CACHE_SIZE - 1)];
    const uint32_t check = (uint32_t)(key >> 32) | 1u;
    const uint64_t v = __atomic_load_n(&slot, __ATOMIC_RELAXED);
    if ((uint32_t)(v >> 32) == check) return (int)(int32_t)(uint32_t)v;
    int s = evaluate(b);
    s = (b.sideToMove() == Color::WHITE ? s : -s);
    __atomic_store_n(&slot, ((uint64_t)check << 32) | (uint32_t)s, __ATOMIC_RELAXED);
    return s;
}

bool loadNNUE(const std::string& path, std::string* err) {
    const bool ok = nnue::load(path, err);
    std::fill(evalCache.begin(), evalCache.end(), 0);
    return ok;
}
bool loadEmbeddedNNUE(std::string* err) {
    const bool ok = nnue::loadMemory(g_netData, static_cast<size_t>(g_netEnd - g_netData), err);
    std::fill(evalCache.begin(), evalCache.end(), 0);
    return ok;
}
bool nnueLoaded() { return nnue::loaded(); }

void setNNUEEndgame(int mask) {
    g_nnEgMask = std::max(0, std::min(mask, 7));
    std::fill(evalCache.begin(), evalCache.end(), 0);
}
int nnueEndgame() { return g_nnEgMask; }