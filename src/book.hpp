#pragma once
#include <string>
#include "chess.hpp"

bool loadBook(const std::string& path);              
std::string bookMove(const chess::Board& board);     