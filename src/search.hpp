#pragma once
#include <cstddef>
#include <cstdint>
#include "chess.hpp"

struct SearchLimits {
    int      maxDepth = 64;
    int64_t  softMs   = 1000000000;   
    int64_t  hardMs   = 1000000000;   
    bool     dynamic  = false;        
    bool     infinite = false;        
};

chess::Move search(chess::Board& b, const SearchLimits& lim);
chess::Move search(chess::Board& b, int maxDepth, int ms);
void clearTT();
void setHashSize(size_t mb);
size_t hashSizeMB();
void setSearchInfo(bool on);
void requestStop();
void resetStop();
uint64_t searchNodes();
void setThreads(int n);
int  threadCount();
void setPondering(bool on);
bool isPondering();
void ponderHit();
bool stopRequested();
chess::Move ponderMoveFor(const chess::Board& root, chess::Move best);