#include "search.hpp"
#include "eval.hpp"
#include "tables.hpp"
#include "tb.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

using namespace chess;
using Clock = std::chrono::steady_clock;

static const int MATE = 100000, MATE_BOUND = MATE - 512, INF = 1000000;
static const int MAX_PLY = 128;
static const int TB_WIN  = 30000;   
static const int MAX_THREADS = 256;
static const int ASP_MIN_DEPTH = 5;
static const int ASP_DELTA     = 25;
static const int ASP_MAX_DELTA = 800;
static const int DELTA_MARGIN = 200;
static const int BIG_DELTA    = 900 + DELTA_MARGIN;
static const int S_TT      = 32000;
static const int S_CAPTURE = 20000;   
static const int S_KILLER1 = 15000;
static const int S_KILLER2 = 14000;
static const int S_COUNTER = 13000;   
static const int S_BAD     = -28000;  
static const int S_BAD_THRESH = -26000;   
static const int QUIET_MAX = 12000, QUIET_MIN = -24000;   
static const int MAX_HIST  = 8192;
static const int NMP_MIN_DEPTH = 3;
static const int LMR_MIN_DEPTH = 3;
static const int LMR_MIN_MOVES = 3;
static const int RFP_MAX_DEPTH = 6, RFP_MARGIN = 80;
static const int FP_MAX_DEPTH  = 4, FP_BASE = 120, FP_MARGIN = 100;
static const int LMP_MAX_DEPTH = 4;
static const int IIR_MIN_DEPTH = 4;
static const int SE_MIN_DEPTH = 7, SE_MARGIN = 2;
static const int RAZOR_MAX_DEPTH = 3, RAZOR_BASE = 200, RAZOR_MARGIN = 150;   
static const int PROBCUT_MIN_DEPTH = 5, PROBCUT_MARGIN = 160, PROBCUT_REDUCTION = 4;
static const int SEE_PRUNE_MAX_DEPTH = 6, SEE_PRUNE_MARGIN = 90;    
static const int CORR_SIZE = 16384, CORR_GRAIN = 256, CORR_MAX = 32 * CORR_GRAIN;
static const int CORR_MAX_ERROR = 192;

enum Flag : uint8_t { EXACT, LOWER, UPPER };

struct TTEntry {                     
    uint64_t key     = 0;
    int32_t  score   = 0;
    uint16_t move    = 0;            
    int8_t   depth   = 0;
    uint8_t  ageFlag = 0;            
    int flag() const { return ageFlag & 3; }
    int age()  const { return ageFlag >> 2; }
};
struct Slot { uint64_t keyx = 0, data = 0; };
static const int BUCKET_SIZE = 4;
struct alignas(64) Bucket { Slot e[BUCKET_SIZE]; };
static_assert(sizeof(Slot) == 16 && sizeof(Bucket) == 64, "TT layout");

static inline uint64_t packData(int32_t score, uint16_t move, int8_t depth, uint8_t ageFlag) {
    return (uint64_t)(uint32_t)score | ((uint64_t)move << 32) | ((uint64_t)(uint8_t)depth << 48) |
           ((uint64_t)ageFlag << 56);
}
static inline TTEntry loadSlot(const Slot& s) {
    const uint64_t d = __atomic_load_n(&s.data, __ATOMIC_RELAXED);
    const uint64_t k = __atomic_load_n(&s.keyx, __ATOMIC_RELAXED);
    TTEntry t;
    t.key     = k ^ d;
    t.score   = (int32_t)(uint32_t)d;
    t.move    = (uint16_t)(d >> 32);
    t.depth   = (int8_t)(uint8_t)(d >> 48);
    t.ageFlag = (uint8_t)(d >> 56);
    return t;
}
static inline void storeSlot(Slot& s, uint64_t key, uint64_t data) {
    __atomic_store_n(&s.data, data, __ATOMIC_RELAXED);
    __atomic_store_n(&s.keyx, key ^ data, __ATOMIC_RELAXED);
}

static std::atomic<bool> stopFlag{false};      
static std::atomic<bool> abortFlag{false};     
static std::atomic<bool> g_pondering{false};   
static std::atomic<int64_t> g_deadlineNs{INT64_MAX};   
static int64_t   g_hardNs = 0, g_softNs = 0, g_searchStartNs = 0;   
static std::mutex g_timeMx;                    
static uint64_t  g_totalNodes = 0;
static std::vector<Move> g_lastPv;            
static uint64_t  g_lastPvKey = 0;              

static inline int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

void requestStop() { stopFlag = true; }
void resetStop() { stopFlag = false; }
bool stopRequested() { return stopFlag.load(); }

void setPondering(bool on) { g_pondering = on; }
bool isPondering() { return g_pondering.load(); }
void ponderHit() {
    std::lock_guard<std::mutex> lk(g_timeMx);
    if (!g_pondering.load()) return;
    const int64_t n = nowNs();
    int64_t limit = g_hardNs;
    if (n - g_searchStartNs >= g_softNs)
        limit = std::min(limit, std::max<int64_t>(g_softNs / 4, 20000000LL));
    g_deadlineNs = n + limit;
    g_pondering = false;
}

static const size_t DEFAULT_HASH_MB = 64, MAX_HASH_MB = 65536;
static std::vector<Bucket> TT(DEFAULT_HASH_MB * 1024 * 1024 / sizeof(Bucket));
static uint64_t ttBuckets = TT.size();
static size_t   ttSizeMB  = DEFAULT_HASH_MB;
static int      ttAge     = 0;      

static inline Bucket& bucketFor(uint64_t key) {
    return TT[(uint64_t)(((unsigned __int128)key * ttBuckets) >> 64)];
}

static inline void ttPrefetch(uint64_t key) { __builtin_prefetch(&bucketFor(key)); }

static inline bool ttProbe(uint64_t key, TTEntry& out) {
    Bucket& bk = bucketFor(key);
    for (int i = 0; i < BUCKET_SIZE; ++i) {
        TTEntry c = loadSlot(bk.e[i]);
        if (c.key == key) {
            if (c.age() != ttAge) {
                c.ageFlag = (uint8_t)((ttAge << 2) | c.flag());
                storeSlot(bk.e[i], key, packData(c.score, c.move, c.depth, c.ageFlag));
            }
            out = c;
            return true;
        }
    }
    return false;
}

static void ttStore(uint64_t key, uint16_t mv, int score, int depth, int flag) {
    Bucket& bk = bucketFor(key);
    Slot* victim = nullptr;
    TTEntry vc;
    int victimValue = 1 << 30;
    for (int i = 0; i < BUCKET_SIZE; ++i) {
        Slot& s = bk.e[i];
        const TTEntry c = loadSlot(s);
        if (c.key == key) {
            const bool sameAge = c.age() == ttAge;
            if (sameAge && ((depth <= 0 && c.depth > 0) || (flag != EXACT && depth + 3 <= c.depth)))
                return;                                   
            if (mv == 0) mv = c.move;                     
            victim = &s; vc = c;
            break;
        }
        const int value = c.key == 0 ? -100000 : c.depth - 4 * ((ttAge - c.age() + 64) & 63);
        if (value < victimValue) { victimValue = value; victim = &s; vc = c; }
    }

    if (depth <= 0 && vc.key != key && victimValue > 0) return;

    const int8_t d8 = (int8_t)std::max(-127, std::min(depth, 127));
    storeSlot(*victim, key, packData((int32_t)score, mv, d8, (uint8_t)((ttAge << 2) | flag)));
}

void setHashSize(size_t mb) {
    mb = std::max<size_t>(1, std::min(mb, MAX_HASH_MB));
    std::vector<Bucket>().swap(TT);                       
    try {
        TT.resize(mb * 1024 * 1024 / sizeof(Bucket));
        ttSizeMB = mb;
    } catch (const std::bad_alloc&) {
        std::cerr << "Warning: could not allocate " << mb << " MB hash, using 1 MB" << std::endl;
        TT.resize(1024 * 1024 / sizeof(Bucket));
        ttSizeMB = 1;
    }
    ttBuckets = TT.size();
    ttAge = 0;
}
size_t hashSizeMB() { return ttSizeMB; }

static int hashfull() {
    const uint64_t n = std::min<uint64_t>(ttBuckets, 250);
    int used = 0;
    for (uint64_t i = 0; i < n; ++i)
        for (int j = 0; j < BUCKET_SIZE; ++j) {
            const TTEntry c = loadSlot(TT[i].e[j]);
            if (c.key != 0 && c.age() == ttAge) ++used;
        }
    return (int)(used * 1000 / (n * BUCKET_SIZE));
}

struct FinnyEntry {
    alignas(64) int16_t v[nnue::MAX_HIDDEN];
    uint64_t pcs[2][6];                           
    bool     valid = false;
};

struct ThreadData {
    int      id = 0;                              
    uint64_t nodes = 0;
    uint64_t rootBestNodes = 0;                   
    Move     killers[MAX_PLY + 1][2];
    int      history[2][64][64];                  
    int      contHist[2][6 * 64][2 * 6 * 64];
    int      capHist[2][6][64][6];
    int      pawnCorr[2][CORR_SIZE];
    Move     counterMove[6][64];                  
    int      stkPt[MAX_PLY + 2], stkTo[MAX_PLY + 2];
    int      evalStack[MAX_PLY + 2];              
    struct FeatureRef { int8_t colour, pt, sq; };
    struct AccDelta { int nsub = 0, nadd = 0; FeatureRef sub[2], add[2]; };
    nnue::Accumulator acc[MAX_PLY + 2];
    AccDelta delta[MAX_PLY + 2];
    bool     accValid[MAX_PLY + 2];
    uint8_t  accKey[MAX_PLY + 2][2];              
    FinnyEntry finny[2][32];                      
    uint32_t finnyNetId = 0;                      
    Move     pv[MAX_PLY + 2][MAX_PLY + 2];
    int      pvLen[MAX_PLY + 2];
    int      doneDepth = 0, doneScore = 0;
    Move     doneBest;
    Move     donePv[MAX_PLY + 2];
    int      donePvLen = 0;

    void clear() {
        std::memset(pvLen, 0, sizeof(pvLen));
        doneDepth = doneScore = donePvLen = 0;
        doneBest = Move();
        std::memset(history, 0, sizeof(history));
        std::memset(contHist, 0, sizeof(contHist));
        std::memset(capHist, 0, sizeof(capHist));
        std::memset(pawnCorr, 0, sizeof(pawnCorr));
        for (auto& row : counterMove) for (Move& m : row) m = Move();
        for (auto& k : killers) k[0] = k[1] = Move();
        std::memset(stkPt, 0, sizeof(stkPt));
        for (int& t : stkTo) t = -1;
        std::memset(evalStack, 0, sizeof(evalStack));
        nodes = 0;
        rootBestNodes = 0;
    }
};

static std::vector<std::unique_ptr<ThreadData>> g_threads;
static inline void accSetMove(ThreadData& td, const Board& b, const Move m, int ply) {
    ThreadData::AccDelta& d = td.delta[ply];
    td.accValid[ply] = false;
    const int us = b.sideToMove() == Color::WHITE ? 0 : 1;
    const int from = m.from().index(), to = m.to().index();
    const int pt = (int)b.at(m.from()).type();
    const int type = m.typeOf();
    d.nsub = d.nadd = 0;
    auto sub = [&](int c, int p, int sq) { d.sub[d.nsub++] = {(int8_t)c, (int8_t)p, (int8_t)sq}; };
    auto add = [&](int c, int p, int sq) { d.add[d.nadd++] = {(int8_t)c, (int8_t)p, (int8_t)sq}; };
    if (type == Move::CASTLING) {                      
        const bool kingSide = to > from;
        const int rank = from & ~7;
        sub(us, 5, from); sub(us, 3, to);
        add(us, 5, rank + (kingSide ? 6 : 2)); add(us, 3, rank + (kingSide ? 5 : 3));
    } else if (type == Move::ENPASSANT) {
        sub(us, 0, from); sub(us ^ 1, 0, us == 0 ? to - 8 : to + 8); add(us, 0, to);
    } else {
        const int victim = (int)b.at(m.to()).type();   
        sub(us, pt, from);
        if (victim <= 5) sub(us ^ 1, victim, to);
        add(us, type == Move::PROMOTION ? (int)m.promotionType() : pt, to);
    }
}

static inline void accSetNull(ThreadData& td, int ply) {   
    td.accValid[ply] = false;
    td.delta[ply].nsub = td.delta[ply].nadd = 0;
}

#ifdef NNUE_VERIFY
static std::atomic<uint64_t> g_dbgRefreshNow{0}, g_dbgRefreshBack{0}, g_dbgEvals{0};
uint64_t nnueVerifyStat(int which) { return which == 0 ? g_dbgRefreshNow.load() : which == 1 ? g_dbgRefreshBack.load() : g_dbgEvals.load(); }
#endif

static void accRefreshPerspective(ThreadData& td, const Board& b, int ply, int j, int p) {
    static const PieceType ACC_PT[6] = {PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
                                        PieceType::ROOK, PieceType::QUEEN, PieceType::KING};
    uint64_t pcs[2][6];
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 6; ++pt)
            pcs[c][pt] = b.pieces(ACC_PT[pt], c == 0 ? Color::WHITE : Color::BLACK).getBits();
    for (int i = ply; i > j; --i) {                    
        const ThreadData::AccDelta& d = td.delta[i];
        for (int a = 0; a < d.nadd; ++a) pcs[d.add[a].colour][d.add[a].pt] &= ~(1ULL << d.add[a].sq);
        for (int s = 0; s < d.nsub; ++s) pcs[d.sub[s].colour][d.sub[s].pt] |= 1ULL << d.sub[s].sq;
    }
#ifdef NNUE_VERIFY
    (j == ply ? g_dbgRefreshNow : g_dbgRefreshBack)++;
#endif
    const int key = pcs[p][5] ? nnue::kingKey(p, __builtin_ctzll(pcs[p][5])) : 0;
    td.accKey[j][p] = (uint8_t)key;

    FinnyEntry& fe = td.finny[p][key];
    if (!fe.valid) {                                   
        nnue::loadBias(fe.v);
        std::memset(fe.pcs, 0, sizeof(fe.pcs));
        fe.valid = true;
    }
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 6; ++pt) {
            const uint64_t cur = pcs[c][pt], old = fe.pcs[c][pt];
            uint64_t rem = old & ~cur, add = cur & ~old;
            while (rem) {
                const int sq = __builtin_ctzll(rem);
                rem &= rem - 1;
                nnue::subFeatureRaw(fe.v, nnue::featureIndex(p, key, c, pt, sq));
            }
            while (add) {
                const int sq = __builtin_ctzll(add);
                add &= add - 1;
                nnue::addFeatureRaw(fe.v, nnue::featureIndex(p, key, c, pt, sq));
            }
            fe.pcs[c][pt] = cur;
        }
    std::memcpy(td.acc[j].v[p], fe.v, (size_t)nnue::hiddenSize() * sizeof(int16_t));
}

static void accUpdateTo(ThreadData& td, const Board& b, int ply) {
    int k = ply;
    while (k > 0 && !td.accValid[k]) --k;
    for (int j = k + 1; j <= ply; ++j) {
        const ThreadData::AccDelta& d = td.delta[j];
        for (int p = 0; p < 2; ++p) {
            int key = td.accKey[j - 1][p];
            for (int i = 0; i < d.nadd; ++i)           
                if (d.add[i].pt == 5 && d.add[i].colour == p) key = nnue::kingKey(p, d.add[i].sq);
            if (key != td.accKey[j - 1][p]) {
                accRefreshPerspective(td, b, ply, j, p);
                continue;
            }
            td.accKey[j][p] = (uint8_t)key;
            int subs[2], adds[2];
            for (int i = 0; i < d.nsub; ++i) subs[i] = nnue::featureIndex(p, key, d.sub[i].colour, d.sub[i].pt, d.sub[i].sq);
            for (int i = 0; i < d.nadd; ++i) adds[i] = nnue::featureIndex(p, key, d.add[i].colour, d.add[i].pt, d.add[i].sq);
            nnue::updatePerspective(td.acc[j].v[p], td.acc[j - 1].v[p], subs, d.nsub, adds, d.nadd);
        }
        td.accValid[j] = true;
    }
}

static inline int evalAt(ThreadData& td, const Board& b, int ply) {
    accUpdateTo(td, b, ply);
#ifdef NNUE_VERIFY
    {
        ++g_dbgEvals;
        nnue::Accumulator ref;
        nnueRefresh(b, ref);
        for (int p = 0; p < 2; ++p)
            if (std::memcmp(ref.v[p], td.acc[ply].v[p], (size_t)nnue::hiddenSize() * sizeof(int16_t)) != 0) {
                std::cerr << "NNUE accumulator mismatch at ply " << ply << " perspective " << p << " fen " << b.getFen() << std::endl;
                std::abort();
            }
    }
#endif
    const int bucket = nnue::outputBucket(__builtin_popcountll(b.occ().getBits()));
    int s = nnue::evaluate(td.acc[ply], b.sideToMove() == Color::WHITE ? 0 : 1, bucket);
    s = nnueAdjust(b, s);                             
    return std::max(-20000, std::min(20000, s));
}

static int rootEval(ThreadData& td, const Board& b) {
    if (td.finnyNetId != nnue::netId()) {          
        for (auto& perPersp : td.finny) for (FinnyEntry& fe : perPersp) fe.valid = false;
        td.finnyNetId = nnue::netId();
    }
    nnueRefresh(b, td.acc[0]);
    for (int p = 0; p < 2; ++p) {
        const uint64_t k = b.pieces(PieceType::KING, p == 0 ? Color::WHITE : Color::BLACK).getBits();
        td.accKey[0][p] = (uint8_t)(k ? nnue::kingKey(p, __builtin_ctzll(k)) : 0);
    }
    td.accValid[0] = true;
    return b.inCheck() ? -INF : evalAt(td, b, 0);
}
void setThreads(int n) {                             
    n = std::max(1, std::min(n, MAX_THREADS));
    while ((int)g_threads.size() > n) g_threads.pop_back();
    while ((int)g_threads.size() < n) {
        auto t = std::make_unique<ThreadData>();
        t->id = (int)g_threads.size();
        t->clear();
        g_threads.push_back(std::move(t));
    }
}
int threadCount() { return std::max<int>(1, (int)g_threads.size()); }
static void ensureThreads() { if (g_threads.empty()) setThreads(1); }

static uint64_t totalNodes() {
    uint64_t n = 0;
    for (auto& t : g_threads) n += __atomic_load_n(&t->nodes, __ATOMIC_RELAXED);
    return n;
}

static int  LMR[64][64];                 
static const int NO_EVAL = -INF;         
static bool lmrReady = false;
static bool printInfo = true;

static void initLMR() {
    if (lmrReady) return;
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m)
            LMR[d][m] = (int)(0.75 + std::log((double)d) * std::log((double)m) / 2.25);
    lmrReady = true;
}


static void clearTable() {
    const size_t n = TT.size();
    const int nt = (n * sizeof(Bucket) >= (64u << 20)) ? std::max(1, (int)g_threads.size()) : 1;
    if (nt <= 1) {
        std::fill(TT.begin(), TT.end(), Bucket());
        return;
    }
    std::vector<std::thread> workers;
    const size_t chunk = (n + nt - 1) / nt;
    for (int i = 0; i < nt; ++i) {
        const size_t lo = (size_t)i * chunk, hi = std::min(n, lo + chunk);
        if (lo >= hi) break;
        workers.emplace_back([lo, hi] { std::fill(TT.begin() + lo, TT.begin() + hi, Bucket()); });
    }
    for (auto& w : workers) w.join();
}

void clearTT() {
    ensureThreads();
    clearTable();
    ttAge = 0;
    for (auto& t : g_threads) t->clear();
}

void setSearchInfo(bool on) { printInfo = on; }


static int toTT(int s, int ply)   { return s >= MATE_BOUND ? s + ply : (s <= -MATE_BOUND ? s - ply : s); }
static int fromTT(int s, int ply) { return s >= MATE_BOUND ? s - ply : (s <= -MATE_BOUND ? s + ply : s); }

struct Timeout {};

static inline void checkTime(ThreadData& td) {
    const uint64_t n = td.nodes + 1;
    __atomic_store_n(&td.nodes, n, __ATOMIC_RELAXED);
    if ((n & 2047) == 0) {
        if (stopFlag.load(std::memory_order_relaxed) || abortFlag.load(std::memory_order_relaxed)) throw Timeout();
        if (td.id == 0 && nowNs() > g_deadlineNs.load(std::memory_order_relaxed)) {
            abortFlag = true;
            throw Timeout();
        }
    }
}

uint64_t searchNodes() { return g_totalNodes; }

static inline int sideIdx(const Board& b) { return b.sideToMove() == Color::WHITE ? 0 : 1; }

static inline int pawnKey(const Board& b) {
    const uint64_t w  = b.pieces(PieceType::PAWN, Color::WHITE).getBits();
    const uint64_t bl = b.pieces(PieceType::PAWN, Color::BLACK).getBits();
    return (int)(((w * 0x9E3779B97F4A7C15ULL) ^ (bl * 0xC2B2AE3D27D4EB4FULL)) >> 50);
}
static inline int pawnCorrection(const ThreadData& td, const Board& b) {
    return td.pawnCorr[sideIdx(b)][pawnKey(b)] / CORR_GRAIN;
}
static inline void updatePawnCorr(ThreadData& td, const Board& b, int depth, int error) {
    int& e = td.pawnCorr[sideIdx(b)][pawnKey(b)];
    error = std::clamp(error, -CORR_MAX_ERROR, CORR_MAX_ERROR);
    const int w = std::min(depth + 1, 16);
    e = (e * (256 - w) + error * CORR_GRAIN * w) / 256;
    e = std::max(-CORR_MAX, std::min(e, CORR_MAX));
}

static inline void gravity(int& h, int bonus) {
    h += bonus - h * std::abs(bonus) / MAX_HIST;     
}

static inline int curIdx(int side, int pt, int to) { return (side * 6 + pt) * 64 + to; }

static inline int histScore(ThreadData& td, int side, int ply, int pt, const Move& m) {
    const int to = m.to().index(), cur = curIdx(side, pt, to);
    int s = td.history[side][m.from().index()][to];
    if (td.stkTo[ply] >= 0)                  s += td.contHist[0][td.stkPt[ply] * 64 + td.stkTo[ply]][cur];
    if (ply >= 1 && td.stkTo[ply - 1] >= 0)  s += td.contHist[1][td.stkPt[ply - 1] * 64 + td.stkTo[ply - 1]][cur];
    return s;
}

static void updateQuiet(ThreadData& td, const Board& b, int side, int ply, const Move& m, int bonus) {
    const int pt = (int)b.at(m.from()).type(), to = m.to().index(), cur = curIdx(side, pt, to);
    gravity(td.history[side][m.from().index()][to], bonus);
    if (td.stkTo[ply] >= 0)                  gravity(td.contHist[0][td.stkPt[ply] * 64 + td.stkTo[ply]][cur], bonus);
    if (ply >= 1 && td.stkTo[ply - 1] >= 0)  gravity(td.contHist[1][td.stkPt[ply - 1] * 64 + td.stkTo[ply - 1]][cur], bonus);
}


static inline int capVictim(const Board& b, const Move& m) {
    int v = (int)b.at(m.to()).type();
    return v > 5 ? 0 : v;
}
static inline int capHistScore(const ThreadData& td, const Board& b, int side, const Move& m) {
    return td.capHist[side][(int)b.at(m.from()).type()][m.to().index()][capVictim(b, m)];
}
static inline void updateCapture(ThreadData& td, const Board& b, int side, const Move& m, int bonus) {
    gravity(td.capHist[side][(int)b.at(m.from()).type()][m.to().index()][capVictim(b, m)], bonus);
}

static int see(const Board& b, const Move& m);       

static void orderMoves(ThreadData& td, const Board& b, Movelist& moves, Move ttMove, int ply, bool useCont = true) {
    const int side = sideIdx(b);
    const Move counter = (useCont && td.stkTo[ply] >= 0) ? td.counterMove[td.stkPt[ply]][td.stkTo[ply]] : Move();
    for (Move& m : moves) {
        int s;
        if (m == ttMove) {
            s = S_TT;
        } else if (b.isCapture(m)) {
            int v = (int)b.at(m.to()).type();
            if (v > 5) v = 0;                           
            int a = (int)b.at(m.from()).type();
            const int mvvLva = 100 + 10 * ORDER_VALUE[v] - ORDER_VALUE[a]
                             + td.capHist[side][a][m.to().index()][v] / 16;   
            const bool promo = m.typeOf() == Move::PROMOTION;
            if (!promo && ORDER_VALUE[v] < ORDER_VALUE[a] && see(b, m) < 0) {
                s = S_BAD + mvvLva;
            } else {
                s = S_CAPTURE + mvvLva;
                if (promo) s += 80;
            }
        } else if (m.typeOf() == Move::PROMOTION) {
            s = S_CAPTURE + 80;
        } else if (m == td.killers[ply][0]) {
            s = S_KILLER1;
        } else if (m == td.killers[ply][1]) {
            s = S_KILLER2;
        } else if (counter != Move() && m == counter) {
            s = S_COUNTER;
        } else {
            if (useCont) s = histScore(td, side, ply, (int)b.at(m.from()).type(), m);
            else         s = td.history[side][m.from().index()][m.to().index()];
            s = std::max(QUIET_MIN, std::min(s, QUIET_MAX));
        }
        m.setScore((int16_t)s);
    }
}

static inline void pickMove(Movelist& moves, int i) {
    int bi = i;
    for (int j = i + 1; j < moves.size(); ++j)
        if (moves[j].score() > moves[bi].score()) bi = j;
    if (bi != i) std::swap(moves[i], moves[bi]);
}

static const int SEE_VAL[6] = {100, 320, 330, 500, 900, 20000};
static const PieceType PT_LIST[6] = {PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
                                     PieceType::ROOK, PieceType::QUEEN, PieceType::KING};

static int see(const Board& b, const Move& m) {
    const Square toSq = m.to();
    const int to = toSq.index();
    const bool ep = m.typeOf() == Move::ENPASSANT;
    const bool whiteMoves = b.sideToMove() == Color::WHITE;

    uint64_t pc[2][6];
    for (int pt = 0; pt < 6; ++pt) {
        pc[0][pt] = b.pieces(PT_LIST[pt], Color::WHITE).getBits();
        pc[1][pt] = b.pieces(PT_LIST[pt], Color::BLACK).getBits();
    }

    auto attackersTo = [&](uint64_t occ) -> uint64_t {
        Bitboard o(occ);
        uint64_t r = 0;
        r |= attacks::pawn(Color::BLACK, toSq).getBits() & pc[0][0];
        r |= attacks::pawn(Color::WHITE, toSq).getBits() & pc[1][0];
        r |= attacks::knight(toSq).getBits() & (pc[0][1] | pc[1][1]);
        r |= attacks::bishop(toSq, o).getBits() & (pc[0][2] | pc[1][2] | pc[0][4] | pc[1][4]);
        r |= attacks::rook(toSq, o).getBits()   & (pc[0][3] | pc[1][3] | pc[0][4] | pc[1][4]);
        r |= attacks::king(toSq).getBits() & (pc[0][5] | pc[1][5]);
        return r & occ;
    };

    int victim = ep ? 0 : (int)b.at(toSq).type();
    if (victim > 5) victim = 0;
    int aType = (int)b.at(m.from()).type();

    uint64_t occ = b.occ().getBits();
    if (ep) occ &= ~(1ULL << (whiteMoves ? to - 8 : to + 8));

    int gain[40];
    int d = 0;
    gain[0] = SEE_VAL[victim];
    uint64_t fromSet = 1ULL << m.from().index();
    int side = whiteMoves ? 0 : 1;

    do {
        ++d;
        gain[d] = SEE_VAL[aType] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;
        occ &= ~fromSet;
        uint64_t att = attackersTo(occ);
        side ^= 1;
        fromSet = 0;
        for (int pt = 0; pt < 6; ++pt) {
            uint64_t x = att & pc[side][pt];
            if (x) { fromSet = x & (~x + 1); aType = pt; break; }
        }
    } while (fromSet);

    while (--d) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    return gain[0];
}

static bool hasNonPawnMaterial(const Board& b) {
    const Color c = b.sideToMove();
    return (b.pieces(PieceType::KNIGHT, c).getBits() | b.pieces(PieceType::BISHOP, c).getBits() |
            b.pieces(PieceType::ROOK, c).getBits()   | b.pieces(PieceType::QUEEN, c).getBits()) != 0;
}

static int quiesce(ThreadData& td, Board& b, int alpha, int beta, int ply) {
    checkTime(td);

    if (b.isInsufficientMaterial() || b.isRepetition(1)) return 0;
    if (b.isHalfMoveDraw())
        return b.getHalfMoveDrawType().first == GameResultReason::CHECKMATE ? -(MATE - ply) : 0;
    if (ply >= MAX_PLY) return evalAt(td, b, ply);

    const bool inCheck = b.inCheck();
    const int alphaOrig = alpha;

    uint64_t key = b.hash();
    Move ttMove{};
    TTEntry e;
    if (ttProbe(key, e)) {
        ttMove = Move(e.move);
        int s = fromTT(e.score, ply);
        if (e.flag() == EXACT) return s;
        if (e.flag() == LOWER && s >= beta) return s;
        if (e.flag() == UPPER && s <= alpha) return s;
    }

    Movelist moves;
    int stand = -INF, best;
    if (inCheck) {
        movegen::legalmoves(moves, b);
        if (moves.empty()) return -(MATE - ply);
        best = -INF;
    } else {
        if (!hasNonPawnMaterial(b)) {
            Movelist all;
            movegen::legalmoves(all, b);
            if (all.empty()) return 0;
        }
        stand = evalAt(td, b, ply);
        if (stand >= beta) return stand;
        if (stand + BIG_DELTA < alpha) return stand + BIG_DELTA;
        if (stand > alpha) alpha = stand;
        best = stand;
        movegen::legalmoves<movegen::MoveGenType::CAPTURE>(moves, b);
        const uint64_t seventh = b.sideToMove() == Color::WHITE ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
        if (b.pieces(PieceType::PAWN, b.sideToMove()).getBits() & seventh) {
            Movelist pushes;
            movegen::legalmoves<movegen::MoveGenType::QUIET>(pushes, b, PieceGenType::PAWN);
            for (const Move& m : pushes)
                if (m.typeOf() == Move::PROMOTION && m.promotionType() == PieceType::QUEEN) moves.add(m);
        }
    }
    orderMoves(td, b, moves, ttMove, ply, false);

    Move bestMove{};
    for (int i = 0; i < moves.size(); ++i) {
        pickMove(moves, i);
        const Move m = moves[i];
        if (!inCheck) {
            const bool promo = m.typeOf() == Move::PROMOTION;
            int victim = (m.typeOf() == Move::ENPASSANT) ? 0 : (int)b.at(m.to()).type();
            if (victim > 5) victim = 0;
            int attacker = (int)b.at(m.from()).type();

            int gain = b.isCapture(m) ? PIECE_VALUE[victim] : 0;
            if (promo) gain += PIECE_VALUE[(int)m.promotionType()] - PIECE_VALUE[0];
            if (stand + gain + DELTA_MARGIN < alpha) continue;

            if (!promo && ORDER_VALUE[victim] < ORDER_VALUE[attacker] &&
                (m == ttMove ? see(b, m) < 0 : m.score() < 0)) continue;
        }

        accSetMove(td, b, m, ply + 1);
        b.makeMove(m);
        ttPrefetch(b.hash());
        int s = -quiesce(td, b, -beta, -alpha, ply + 1);
        b.unmakeMove(m);

        if (s > best) { best = s; bestMove = m; }
        if (s > alpha) alpha = s;
        if (alpha >= beta) break;
    }

    {
        const int flag = best <= alphaOrig ? UPPER : (best >= beta ? LOWER : EXACT);
        ttStore(key, flag == UPPER ? 0 : bestMove.move(), toTT(best, ply), 0, flag);
    }
    return best;
}

static int negamax(ThreadData& td, Board& b, int depth, int alpha, int beta, int ply, bool canNull, Move excluded = Move()) {
    checkTime(td);
    td.pvLen[ply] = ply;                              
    if (b.isInsufficientMaterial() || b.isRepetition(1)) return 0;
    if (b.isHalfMoveDraw())
        return b.getHalfMoveDrawType().first == GameResultReason::CHECKMATE ? -(MATE - ply) : 0;
    if (ply >= MAX_PLY) return evalAt(td, b, ply);


    if (ply > 0) {
        alpha = std::max(alpha, -MATE + ply);
        beta  = std::min(beta,   MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    const bool inCheck = b.inCheck();
    if (inCheck) ++depth;
    if (depth <= 0) return quiesce(td, b, alpha, beta, ply);

    const bool pvNode = beta - alpha > 1;
    const bool singular = !(excluded == Move());

    uint64_t key = b.hash();
    const int alphaOrig = alpha;
    Move ttMove{};
    int ttScore = 0, ttDepth = -1, ttFlag = 0;
    TTEntry e;
    if (!singular && ttProbe(key, e)) {
        ttMove = Move(e.move);
        ttScore = fromTT(e.score, ply); ttDepth = e.depth; ttFlag = e.flag();
        if (!pvNode && e.depth >= depth) {
            int s = fromTT(e.score, ply);
            if (e.flag() == EXACT) return s;
            if (e.flag() == LOWER && s >= beta) return s;
            if (e.flag() == UPPER && s <= alpha) return s;
        }
    }

    int tbFloor = -INF, tbCeil = INF;
    if (!singular && ply > 0 && depth >= tbProbeDepth() && b.halfMoveClock() == 0 && tbCanProbe(b)) {
        int wdl;
        if (tbProbeWDL(b, wdl)) {
            int score, flag;
            if (wdl >= 2)       { score =  TB_WIN - ply; flag = LOWER; }
            else if (wdl <= -2) { score = -TB_WIN + ply; flag = UPPER; }
            else                { score = 0;             flag = EXACT; }   
            if (flag == EXACT || (flag == LOWER && score >= beta) || (flag == UPPER && score <= alpha)) {
                ttStore(key, 0, flag == LOWER ? TB_WIN : (flag == UPPER ? -TB_WIN : 0), std::min(depth + 6, 100), flag);
                return score;
            }
            if (pvNode) {
                if (flag == LOWER) { tbFloor = score; alpha = std::max(alpha, score); }
                else               tbCeil = score;
            }
        }
    }

    if (!singular && depth >= IIR_MIN_DEPTH && ttMove == Move()) --depth;

    const bool prunable = !pvNode && !inCheck && std::abs(beta) < MATE_BOUND;
    int rawEval = NO_EVAL, staticEval = NO_EVAL;
    if (!inCheck) {
        rawEval = evalAt(td, b, ply);
        staticEval = rawEval + pawnCorrection(td, b);
    }
    td.evalStack[ply] = staticEval;

    bool improving = false;
    if (!inCheck) {
        int prev = ply >= 2 ? td.evalStack[ply - 2] : NO_EVAL;
        if (prev == NO_EVAL && ply >= 4) prev = td.evalStack[ply - 4];
        improving = prev != NO_EVAL && staticEval > prev;
    }

    if (prunable && !singular && depth <= RAZOR_MAX_DEPTH && staticEval + RAZOR_BASE + RAZOR_MARGIN * depth <= alpha) {
        const int v = quiesce(td, b, alpha - 1, alpha, ply);
        if (v < alpha) return v;
    }

    if (prunable && !singular && depth <= RFP_MAX_DEPTH && staticEval - RFP_MARGIN * (depth - improving) >= beta && hasNonPawnMaterial(b))
        return staticEval - RFP_MARGIN * (depth - improving);

    if (!pvNode && canNull && !inCheck && depth >= NMP_MIN_DEPTH &&
        std::abs(beta) < MATE_BOUND && hasNonPawnMaterial(b) && staticEval >= beta) {
        int R = 2 + depth / 4;
        td.stkTo[ply + 1] = -1; td.stkPt[ply + 1] = 0;
        accSetNull(td, ply + 1);
        b.makeNullMove();
        int s = -negamax(td, b, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
        b.unmakeNullMove();
        if (s >= beta) return s >= MATE_BOUND ? beta : s;     
    }

    if (prunable && !singular && depth >= PROBCUT_MIN_DEPTH) {
        const int probBeta = beta + PROBCUT_MARGIN;
        if (!(ttDepth >= depth - 3 && ttFlag != LOWER && ttScore < probBeta)) {
            Movelist caps;
            movegen::legalmoves<movegen::MoveGenType::CAPTURE>(caps, b);
            orderMoves(td, b, caps, ttMove, ply);
            for (int i = 0; i < caps.size(); ++i) {
                pickMove(caps, i);
                const Move m = caps[i];
                if (!b.isCapture(m) && m.typeOf() != Move::PROMOTION) continue;
                if (see(b,m) < probBeta - staticEval) continue;
                const int movedPt = (int)b.at(m.from()).type();
                accSetMove(td, b, m, ply + 1);
                b.makeMove(m);
                td.stkPt[ply + 1] = movedPt; td.stkTo[ply + 1] = m.to().index();
                int s = -quiesce(td, b, -probBeta, -probBeta + 1, ply + 1);
                if (s >= probBeta) {
                    s = -negamax(td, b, depth - PROBCUT_REDUCTION, -probBeta, -probBeta + 1, ply + 1, true);
                }
                b.unmakeMove(m);
                if (s >= probBeta) {
                    ttStore(key, m.move(), toTT(s, ply), depth - PROBCUT_REDUCTION + 1, LOWER);
                    return s - (probBeta - beta);
                }
            }
        }
    }

    Movelist moves;
    movegen::legalmoves(moves, b);
    if (moves.empty()) return inCheck ? -(MATE - ply) : 0;
    orderMoves(td, b, moves, ttMove, ply);

    const int side = sideIdx(b);
    int best = tbFloor;
    Move bestMove{};
    Move quiets[64];
    int nq = 0;
    Move captures[32];                                 
    int ncap = 0;
    const bool ttNoisy = !(ttMove == Move()) && (b.isCapture(ttMove) || ttMove.typeOf() == Move::PROMOTION);
    const Move counter = td.stkTo[ply] >= 0 ? td.counterMove[td.stkPt[ply]][td.stkTo[ply]] : Move();

    for (int i = 0; i < moves.size(); ++i) {
        pickMove(moves, i);
        const Move m = moves[i];
        if (singular && m == excluded) continue;
        const bool quiet = !b.isCapture(m) && m.typeOf() != Move::PROMOTION;
        const bool isKiller = m == td.killers[ply][0] || m == td.killers[ply][1];
        const int movedPt = (int)b.at(m.from()).type();
        const int h = quiet ? histScore(td, side, ply, movedPt, m)
                            : (b.isCapture(m) ? capHistScore(td, b, side, m) : 0);

        int ext = 0;
        if (i == 0 && !singular && ply > 0 && depth >= SE_MIN_DEPTH && m == ttMove && ttFlag != UPPER && ttDepth >= depth - 3 && std::abs(ttScore) < MATE_BOUND) {
            const int sBeta = ttScore - SE_MARGIN * depth;
            const int sv = negamax(td, b, (depth - 1 ) / 2, sBeta - 1, sBeta, ply, false, m);
            if (sv < sBeta) ext = 1;
            else if (sBeta >= beta) return sBeta;
            else if (ttScore >= beta) ext = -1;
        }

        const bool seeBad = prunable && i > 0 && depth <= SEE_PRUNE_MAX_DEPTH && best > -MATE_BOUND &&
                            !quiet && m.score() < 0 && see(b, m) < -SEE_PRUNE_MARGIN * depth;

        accSetMove(td, b, m, ply + 1);
        b.makeMove(m);
        td.stkPt[ply + 1] = movedPt; td.stkTo[ply + 1] = m.to().index();
        if (seeBad && !b.inCheck()) {
            b.unmakeMove(m);
            continue;
        }

        if (prunable && i > 0 && quiet && !isKiller && best > -MATE_BOUND) {
            const bool lmp = depth <= LMP_MAX_DEPTH && i >= (3 + depth * depth) / (improving ? 1 : 2);
            const bool fut = depth <= FP_MAX_DEPTH && staticEval + FP_BASE + FP_MARGIN * depth <= alpha;
            if ((lmp || fut) && !b.inCheck()) {
                b.unmakeMove(m);
                continue;
            }
        }

        ttPrefetch(b.hash());                              
        int s;
        if (i == 0) {
            s = -negamax(td, b, depth - 1 + ext, -beta, -alpha, ply + 1, true);
        } else {
            int r = 0;
            const bool badCapture = !quiet && m.score() < S_BAD_THRESH;
            if (depth >= LMR_MIN_DEPTH && i >= LMR_MIN_MOVES && (quiet || badCapture) && !inCheck && !b.inCheck()) {
                r = LMR[std::min(depth, 63)][std::min(i, 63)];
                if (pvNode) --r;                            
                if (isKiller) --r;
                if (m == counter) --r;                      
                if (!improving) ++r;                        
                if (ttNoisy && quiet) ++r;                  
                if (badCapture) --r;                        
                r -= quiet ? h / 12288 : h / 4096;          
                r = std::max(0, std::min(r, depth - 2));
            }
            s = -negamax(td, b, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
            if (s > alpha && r > 0)                        
                s = -negamax(td, b, depth - 1, -alpha - 1, -alpha, ply + 1, true);
            if (s > alpha && s < beta)                     
                s = -negamax(td, b, depth - 1, -beta, -alpha, ply + 1, true);
        }
        b.unmakeMove(m);

        if (s > best) { best = s; bestMove = m; }
        if (s > alpha) {
            alpha = s;
            if (pvNode) {                                 
                td.pv[ply][ply] = m;
                const int cl = td.pvLen[ply + 1];
                for (int k = ply + 1; k < cl; ++k) td.pv[ply][k] = td.pv[ply + 1][k];
                td.pvLen[ply] = cl;
            }
        }
        if (alpha >= beta) {
            const int bonus = std::min(depth * depth, 1200);
            if (quiet) {
                if (!(m == td.killers[ply][0])) { td.killers[ply][1] = td.killers[ply][0]; td.killers[ply][0] = m; }
                const int quietBonus = std::min(150 * depth, 1500);
                updateQuiet(td, b, side, ply, m, quietBonus);
                for (int q = 0; q < nq; ++q) updateQuiet(td, b, side, ply, quiets[q], -quietBonus);  
                if (td.stkTo[ply] >= 0) td.counterMove[td.stkPt[ply]][td.stkTo[ply]] = m;
            } else if (b.isCapture(m)) {
                updateCapture(td, b, side, m, bonus);
            }

            for (int c = 0; c < ncap; ++c) updateCapture(td, b, side, captures[c], -bonus);
            break;
        }
        if (quiet && nq < 64) quiets[nq++] = m;
        else if (!quiet && ncap < 32 && b.isCapture(m)) captures[ncap++] = m;
    }

    if (pvNode && best > tbCeil) best = tbCeil;      


    if (!singular) {
        const int flag = best <= alphaOrig ? UPPER : (best >= beta ? LOWER : EXACT);
        ttStore(key, flag == UPPER ? 0 : bestMove.move(), toTT(best, ply), depth, flag);
        const bool noisy = flag != UPPER && !(bestMove == Move()) && (b.isCapture(bestMove) || bestMove.typeOf() == Move::PROMOTION);
        if (!inCheck && !noisy && std::abs(best) < 20000 && !(flag == LOWER && best <= staticEval) && !(flag == UPPER && best >= staticEval))
            updatePawnCorr(td, b, depth, best - rawEval);
        }
    return best;
}

static std::string scoreStr(int s) {
    if (s >= MATE_BOUND)  return "mate " + std::to_string((MATE - s + 1) / 2);
    if (s <= -MATE_BOUND) return "mate -" + std::to_string((MATE + s) / 2);
    return "cp " + std::to_string(s);
}

static std::string pvString(const Move* pv, int len, const Move& best) {
    std::string s;
    if (len > 0 && pv[0] == best) {
        for (int i = 0; i < len; ++i) s += (i ? " " : "") + uci::moveToUci(pv[i]);
    } else {
        s = uci::moveToUci(best);
    }
    return s;
}

static void recordDone(ThreadData& td, int depth, int score, const Move& best) {
    td.doneDepth = depth;
    td.doneScore = score;
    td.doneBest  = best;
    int n = 0;
    if (td.pvLen[0] > 0 && td.pv[0][0] == best) {
        n = td.pvLen[0];
        for (int i = 0; i < n; ++i) td.donePv[i] = td.pv[0][i];
    }
    td.donePvLen = n;
}

static int rootSearch(ThreadData& td, Board& b, Movelist& moves, int depth, int alpha, int beta, Move& best) {
    orderMoves(td, b, moves, best, 0);
    std::stable_sort(moves.begin(), moves.end(),
                     [](const Move& x, const Move& y) { return x.score() > y.score(); });
    int bestScore = -INF;
    bool first = true;
    for (const Move& m : moves) {
        const uint64_t n0 = td.nodes;
        td.stkPt[1] = (int)b.at(m.from()).type(); td.stkTo[1] = m.to().index();
        accSetMove(td, b, m, 1);
        b.makeMove(m);
        int s;
        if (first) {
            s = -negamax(td, b, depth - 1, -beta, -alpha, 1, true);
        } else {
            s = -negamax(td, b, depth - 1, -alpha - 1, -alpha, 1, true);
            if (s > alpha && s < beta)
                s = -negamax(td, b, depth - 1, -beta, -alpha, 1, true);
        }
        b.unmakeMove(m);
        first = false;

        if (s > bestScore) bestScore = s;
        if (s > alpha) {
            alpha = s;
            best = m;
            td.rootBestNodes = td.nodes - n0;
            td.pv[0][0] = m;
            const int cl = td.pvLen[1];
            for (int k = 1; k < cl; ++k) td.pv[0][k] = td.pv[1][k];
            td.pvLen[0] = std::max(cl, 1);
            if (alpha >= beta) break;
        }
    }
    return bestScore;
}

static int aspirationSearch(ThreadData& td, Board& b, Movelist& moves, int d, int lastScore,
                            Move& best, uint64_t& iterNodes) {
    int alpha = -INF, beta = INF, delta = ASP_DELTA;
    if (d >= ASP_MIN_DEPTH && std::abs(lastScore) < MATE_BOUND) {
        alpha = std::max(lastScore - delta, -INF);
        beta  = std::min(lastScore + delta,  INF);
    }
    int score;
    while (true) {
        const uint64_t n0 = td.nodes;
        score = rootSearch(td, b, moves, d, alpha, beta, best);
        iterNodes = td.nodes - n0;
        if (score <= alpha) {
            beta  = (alpha + beta) / 2;
            alpha = std::max(score - delta, -INF);
        } else if (score >= beta) {
            beta = std::min(score + delta, INF);
        } else {
            break;
        }
        delta += delta / 2;
        if (delta > ASP_MAX_DELTA) { alpha = -INF; beta = INF; }
    }
    return score;
}

static const int SKIP_SIZE[20]  = {1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4};
static const int SKIP_PHASE[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

static void helperMain(ThreadData& td, Board b, Movelist moves, int maxDepth) {
    try {
        Move best = moves[0];
        td.stkTo[0] = -1; td.stkPt[0] = 0;
        td.pvLen[0] = 0;
        td.evalStack[0] = rootEval(td, b);
        const int idx = (td.id - 1) % 20;
        int prevScore = 0;
        for (int d = 1; d <= maxDepth; ++d) {
            if (abortFlag.load(std::memory_order_relaxed) || stopFlag.load(std::memory_order_relaxed)) break;
            if (((d + SKIP_PHASE[idx]) / SKIP_SIZE[idx]) & 1) continue;
            uint64_t iterNodes = 0;
            prevScore = aspirationSearch(td, b, moves, d, prevScore, best, iterNodes);
            recordDone(td, d, prevScore, best);
            if (std::abs(prevScore) >= MATE_BOUND) break;
        }
    } catch (const Timeout&) {
        
    }
}

static int pickBestThread(int maxDepth) {
    const int n = (int)g_threads.size();
    int first = -1;
    for (int i = 0; i < n; ++i)
        if (g_threads[i]->doneDepth > 0) { first = i; break; }
    if (first < 0) return 0;
    const ThreadData& mainTd = *g_threads[0];
    if (mainTd.doneDepth >= maxDepth) return 0;

    bool mate = mainTd.doneDepth > 0 && mainTd.doneScore <= -MATE_BOUND;
    for (int i = 0; i < n; ++i)
        if (g_threads[i]->doneDepth > 0 && g_threads[i]->doneScore >= MATE_BOUND) mate = true;
    int best = first;
    if (mate) {
        for (int i = 0; i < n; ++i)
            if (g_threads[i]->doneDepth > 0 && g_threads[i]->doneScore > g_threads[best]->doneScore) best = i;
        return best;
    }

    int minScore = INF;
    for (int i = 0; i < n; ++i)
        if (g_threads[i]->doneDepth > 0) minScore = std::min(minScore, g_threads[i]->doneScore);

    struct Vote { uint16_t mv; int64_t v; };
    std::vector<Vote> votes;
    for (int i = 0; i < n; ++i) {
        const ThreadData& t = *g_threads[i];
        if (t.doneDepth <= 0) continue;
        const int64_t w = (int64_t)(t.doneScore - minScore + 14) * t.doneDepth;
        const uint16_t mv = t.doneBest.move();
        bool found = false;
        for (Vote& x : votes) if (x.mv == mv) { x.v += w; found = true; break; }
        if (!found) votes.push_back({mv, w});
    }
    auto votesFor = [&](const Move& m) -> int64_t {
        for (const Vote& x : votes) if (x.mv == m.move()) return x.v;
        return 0;
    };
    for (int i = 0; i < n; ++i) {
        const ThreadData& t = *g_threads[i];
        if (t.doneDepth <= 0) continue;
        if (votesFor(t.doneBest) > votesFor(g_threads[best]->doneBest)) best = i;  
    }
    return best;
}

static const double STAB_SCALE[9] = {1.40, 1.20, 1.05, 0.95, 0.88, 0.82, 0.78, 0.75, 0.72};


Move search(Board& b, const SearchLimits& lim) {
    initLMR();
    ensureThreads();
    const int64_t startNs = nowNs();
    {
        std::lock_guard<std::mutex> lk(g_timeMx);
        g_hardNs = lim.hardMs * 1000000LL;
        g_softNs = lim.softMs * 1000000LL;
        g_searchStartNs = startNs;
        g_deadlineNs = g_pondering.load() ? INT64_MAX : startNs + g_hardNs;
    }
    abortFlag = false;
    g_totalNodes = 0;
    g_lastPv.clear();                               
    const uint64_t rootKey = b.hash();              
    ttAge = (ttAge + 1) & 63;                       
    for (auto& up : g_threads) {
        ThreadData& t = *up;
        t.nodes = 0;
        t.rootBestNodes = 0;
        t.pvLen[0] = 0;
        t.doneDepth = t.doneScore = t.donePvLen = 0;
        t.doneBest = Move();
        for (auto& k : t.killers) k[0] = k[1] = Move();
        for (auto& s : t.history) for (auto& f : s) for (int& h : f) h /= 2;   
        for (auto& a : t.capHist) for (auto& b2 : a) for (auto& c : b2) for (int& h : c) h /= 2;
    }

    Movelist moves;
    movegen::legalmoves(moves, b);
    if (moves.empty()) return Move();
    if (moves.size() == 1 && !lim.infinite) return moves[0];   

    if (!lim.infinite && tbCanProbe(b)) {
        TBRoot r;
        if (tbProbeRoot(b, r)) {
            if (r.wdl >= 2 || r.wdl <= -2) {
                if (printInfo)
                    std::cout << "info depth 1 score cp " << (r.wdl > 0 ? TB_WIN : -TB_WIN) << " nodes 0 tbhits 1 pv " << uci::moveToUci(r.best) << std::endl;
                return r.best;
            }
            moves = r.keep;
            if (moves.size() == 1) return moves[0];
        }
    }

    ThreadData& td = *g_threads[0];
    Move best = moves[0], prevBest = best;
    int prevScore = 0, stability = 0;
    td.stkTo[0] = -1; td.stkPt[0] = 0;                            
    td.evalStack[0] = rootEval(td, b);       

    std::vector<std::thread> helpers;
    for (int i = 1; i < (int)g_threads.size(); ++i)
        helpers.emplace_back(helperMain, std::ref(*g_threads[i]), b, moves, lim.maxDepth);

    for (int d = 1; d <= lim.maxDepth; ++d) {
        try {
            const int lastScore = prevScore;
            uint64_t iterNodes = 0;
            const int score = aspirationSearch(td, b, moves, d, lastScore, best, iterNodes);
            recordDone(td, d, score, best);

            prevScore = score;
            const int64_t now = nowNs();
            const long long t = (now - startNs) / 1000000;
            if (printInfo) {
                const uint64_t total = totalNodes();
                std::cout << "info depth " << d << " score " << scoreStr(score)
                          << " nodes " << total << " nps " << (t > 0 ? total * 1000 / t : total)
                          << " hashfull " << hashfull() << " time " << t
                          << " pv " << pvString(td.pv[0], td.pvLen[0], best) << std::endl;
            }
            if (score >= MATE_BOUND) break;

            stability = (d >= 2 && best == prevBest) ? std::min(stability + 1, 8) : 0;
            prevBest = best;
            if (!lim.infinite && !g_pondering.load()) {
                double target = (double)lim.softMs;
                if (lim.dynamic && d >= 6) {
                    double scale = STAB_SCALE[stability];                       
                    const int drop = lastScore - score;
                    if (drop > 0)        scale *= 1.0 + std::min(drop, 80) * 0.006;   
                    else if (drop < -20) scale *= 0.95;                         
                    if (d >= 8 && iterNodes > 0) {                              
                        double frac = (double)td.rootBestNodes / (double)iterNodes;
                        scale *= std::max(0.7, std::min(1.5, 1.7 - frac));
                    }
                    scale = std::max(0.4, std::min(scale, 2.5));
                    target = std::min(target * scale, (double)lim.hardMs);
                }
                if ((double)t >= target) break;
            }
        } catch (const Timeout&) {
            break;
        }
    }

    abortFlag = true;                                 
    for (auto& h : helpers) h.join();
    g_totalNodes = totalNodes();

    const int pick = pickBestThread(lim.maxDepth);
    Move result = best;
    g_lastPvKey = rootKey;
    if (pick == 0) {
        if (td.pvLen[0] > 0 && td.pv[0][0] == best) g_lastPv.assign(td.pv[0], td.pv[0] + td.pvLen[0]);
    } else {
        const ThreadData& t = *g_threads[pick];
        result = t.doneBest;
        g_lastPv.assign(t.donePv, t.donePv + t.donePvLen);
        if (printInfo)
            std::cout << "info depth " << t.doneDepth << " score " << scoreStr(t.doneScore)
                      << " nodes " << g_totalNodes << " pv " << pvString(t.donePv, t.donePvLen, t.doneBest) << std::endl;
    }
    return result;
}

Move search(Board& b, int maxDepth, int ms) {
    setPondering(false);
    SearchLimits lim;
    lim.maxDepth = maxDepth;
    lim.hardMs = ms;
    lim.softMs = (int64_t)(ms * 0.6);
    lim.dynamic = true;
    return search(b, lim);
}

static Move quickReply(const Board& after) {
    Movelist moves;
    movegen::legalmoves(moves, after);
    if (moves.empty()) return Move();
    if (moves.size() == 1) return moves[0];
    ensureThreads();
    ThreadData& td = *g_threads[0];
    Board b = after;
    td.stkTo[0] = -1; td.stkPt[0] = 0;
    td.evalStack[0] = rootEval(td, b);
    abortFlag = false;                                
    g_deadlineNs = nowNs() + 30000000LL;
    Move best = moves[0];
    int score = 0;
    try {
        for (int d = 1; d <= 8; ++d) {
            uint64_t iterNodes = 0;
            score = aspirationSearch(td, b, moves, d, score, best, iterNodes);
            if (std::abs(score) >= MATE_BOUND) break;
        }
    } catch (const Timeout&) {
    }
    return best;
}

Move ponderMoveFor(const Board& root, Move best) {
    if (best == Move()) return Move();
    Board b = root;
    b.makeMove(best);
    Movelist legal;
    movegen::legalmoves(legal, b);
    if (legal.empty()) return Move();
    auto legalMatch = [&](const Move& c) -> Move {
        for (const Move& m : legal)
            if (m == c) return m;
        return Move();
    };

    if (g_lastPvKey == root.hash() && g_lastPv.size() >= 2 && g_lastPv[0] == best) {
        const Move m = legalMatch(g_lastPv[1]);
        if (!(m == Move())) return m;
    }
    TTEntry e;
    if (ttProbe(b.hash(), e) && e.move != 0) {
        const Move m = legalMatch(Move(e.move));
        if (!(m == Move())) return m;
    }
    if (stopRequested()) return Move();
    return quickReply(b);
}