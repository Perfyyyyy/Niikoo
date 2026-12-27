#pragma once
#include <string>
#include "chess.hpp"
#include "nnue.hpp"

int evaluate(const chess::Board& b);   
int evalSide(const chess::Board& b);   
bool loadNNUE(const std::string& path, std::string* err = nullptr);
bool loadEmbeddedNNUE(std::string* err = nullptr);
bool nnueLoaded();
void nnueRefresh(const chess::Board& b, nnue::Accumulator& acc);
int  nnueAdjust(const chess::Board& b, int stmScore);
void setNNUEEndgame(int mask);
int  nnueEndgame();