#include "uci.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "search.hpp"
#include "tb.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <atomic>
#include <climits>

using namespace chess;

static const char* BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2r3k1/pp3ppp/8/3P4/8/P4P2/1P4PP/2R3K1 b - - 0 1",
    "8/5pk1/6p1/8/3P4/6P1/5PK1/8 w - - 0 1",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN2N1P/PPB2PP1/R1BQR1K1 w - - 0 1",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
    "3r2k1/p4ppp/1p6/8/2P5/1P3P2/P5PP/3R2K1 w - - 0 1"};

void runBench(int depth) {
    tbSetEnabled(false);                             
    const size_t oldHash = hashSizeMB();             
    const int oldThreads = threadCount();
    setHashSize(16);                                 
    setThreads(1);                                   
    setSearchInfo(false);
    uint64_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        clearTT();                                   
        Board b(fen);
        search(b, depth, 1000000000);
        total += searchNodes();
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Nodes searched: " << total << "\nTime: " << (long long)ms << " ms\nNPS: "
              << (long long)(total / (ms / 1000.0)) << std::endl;
    setSearchInfo(true);
    setHashSize(oldHash);                            
    setThreads(oldThreads);
    tbSetEnabled(true);
}

static void allocateTime(int64_t clock, int64_t inc, int movestogo, int overhead, SearchLimits& lim) {
    const double avail = (double)std::max<int64_t>(1, clock - overhead);
    const int mtg = movestogo > 0 ? std::min(movestogo, 50) : 30;
    double soft = avail / mtg + inc * 0.75;
    if (mtg == 1) soft = avail * 0.7;                    
    const double hardFrac = mtg == 1 ? 0.90 : (mtg <= 3 ? 0.60 : 0.40);
    double hard = std::min(soft * 5.0, avail * hardFrac);
    hard = std::max(hard, 1.0);
    soft = std::max(1.0, std::min(soft, hard));
    lim.softMs = (int64_t)soft;
    lim.hardMs = (int64_t)hard;
    lim.dynamic = true;
}

static std::atomic<bool> g_ponderOption{false};    

static void waitForRelease(bool infinite) {
    while ((infinite || isPondering() && !stopRequested()))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

static void thinkAndReply(Board work, SearchLimits lim) {
    const Board root = work;             
    Move m;
    const std::string bm = lim.infinite ? std::string() : bookMove(work);
    if (!bm.empty()) m = uci::uciToMove(root, bm);     
    else             m = search(work, lim);
    waitForRelease(lim.infinite);                
    if (m == Move()) {
        std::cout << "bestmove 0000" << std::endl;
        return;
    }
    std::cout << "bestmove " << uci::moveToUci(m);
    if (g_ponderOption) {
        const Move p = ponderMoveFor(root, m);
        if (!(p == Move())) std::cout << " ponder " << uci::moveToUci(p);
    }
    std::cout << std::endl;
}

void uciLoop() {
    Board board(constants::STARTPOS);
    std::string line;
    std::thread worker;
    int moveOverhead = 50;                 

    auto finishSearch = [&]() {
        requestStop();
        if (worker.joinable()) worker.join();
    };

    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name Niikoo\nid author Perfyyyyy\n"
                      << "option name BookFile type string default Perfect2023.bin\n"
                      << "option name MoveOverhead type spin default 50 min 0 max 5000\n"
                      << "option name Hash type spin default 64 min 1 max 65536\n"
                      << "option name Threads type spin default 1 min 1 max 256\n"
                      << "option name Ponder type check default false\n"
                      << "option name Clear Hash type button\n"
                      << "option name EvalFile type string default <empty>\n"
                      << "option name SyzygyPath type string default syzygy\n"
                      << "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string tok, name, value;
            ss >> tok;                                   
            while (ss >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok;
            while (ss >> tok) value += (value.empty() ? "" : " ") + tok;
            if (name == "BookFile") {
                finishSearch();
                if (!loadBook(value)) std::cerr << "Warning: could not load book " << value << std::endl;
            } else if (name == "MoveOverhead") {
                moveOverhead = std::max(0, std::atoi(value.c_str()));
            } else if (name == "Hash") {
                finishSearch();                          
                setHashSize((size_t)std::max(1, std::atoi(value.c_str())));
            } else if (name == "Threads") {
                finishSearch();                          
                setThreads(std::atoi(value.c_str()));
            } else if (name == "Ponder") {
                g_ponderOption = (value == "true");
            } else if (name == "EvalFile") {
                finishSearch();                          
                if (value.empty() || value == "<empty>") {
                    loadEmbeddedNNUE();
                    clearTT();
                    std::cout << "info string using the embedded net" << std::endl;
                } else {
                    std::string err;
                    if (loadNNUE(value, &err)) {
                        clearTT();                       
                        std::cout << "info string NNUE loaded: " << value << std::endl;
                    } else {
                        std::cout << "info string could not load net '" << value << "': " << err << std::endl;
                    }
                }
            } else if (name == "SyzygyPath") {
                finishSearch();                          
                if (!tbInit(value)) std::cerr << "Warning: no Syzygy tables found in '" << value << "'" << std::endl;
                else std::cout << "info string Syzygy tables loaded, up to " << tbLargest() << " pieces" << std::endl;
            } else if (name == "SyzygyProbeDepth") {
                finishSearch();
                tbSetProbeDepth(std::atoi(value.c_str()));
            } else if (name == "Clear Hash") {
                finishSearch();
                clearTT();
            }
        } else if (cmd == "ucinewgame") {
            finishSearch();
            clearTT();
        } else if (cmd == "position") {
            finishSearch();
            std::string t;
            ss >> t;
            if (t == "startpos") {
                board = Board(constants::STARTPOS);
                ss >> t;
            } else {
                std::string fen;
                while (ss >> t && t != "moves") fen += (fen.empty() ? "" : " ") + t;
                const std::string placement = fen.substr(0, fen.find(' '));
                Board next;
                if (std::count(placement.begin(), placement.end(), 'K') != 1 ||
                    std::count(placement.begin(), placement.end(), 'k') != 1 || !next.setFen(fen)){
                    std::cout << "info string invalid fen" << std::endl;
                    continue;
                }
                board = next;
            }
            if (t == "moves") {
                std::string mv;
                while (ss >> mv) {
                    Movelist legal;
                    movegen::legalmoves(legal, board);
                    auto it = std::find_if(legal.begin(), legal.end(), [&](const Move& m) { return uci::moveToUci(m) == mv; });
                    if (it == legal.end()) {
                        std::cout << "info string illegal move" << mv << std::endl;
                        break;
                    }
                    board.makeMove(*it);
                }
            }
        } else if (cmd == "go") {
            finishSearch();
            int wtime = INT_MIN, btime = INT_MIN, winc = 0, binc = 0, movetime = -1, movestogo = -1, depth = 64;
            bool depthGiven = false, infinite = false, ponder = false;
            std::string tok;
            while (ss >> tok) {
                if (tok == "wtime") ss >> wtime;
                else if (tok == "btime") ss >> btime;
                else if (tok == "winc") ss >> winc;
                else if (tok == "binc") ss >> binc;
                else if (tok == "movestogo") ss >> movestogo;
                else if (tok == "movetime") ss >> movetime;
                else if (tok == "depth") { ss >> depth; depthGiven = true; }
                else if (tok == "infinite") infinite = true;
                else if (tok == "ponder") ponder = true;
            }

            SearchLimits lim;
            lim.maxDepth = depth;
            lim.infinite = infinite;
            if (movetime > 0) {
                lim.softMs = lim.hardMs = std::max(1, movetime - moveOverhead);   
            } else {
                bool white = board.sideToMove() == Color::WHITE;
                int clock = white ? wtime : btime, inc = white ? winc : binc;
                if (clock != INT_MIN) allocateTime(std::max(clock, 0), inc, movestogo, moveOverhead, lim);
                else if (!depthGiven && !infinite) lim.softMs = lim.hardMs = 3000;
            }

            resetStop();
            setPondering(ponder);                
            worker = std::thread(thinkAndReply, board, lim);

        } else if (cmd == "ponderhit") {
            ponderHit();                        

        } else if (cmd == "bench") {
            int d = 0;
            ss >> d;
            if (d <= 0) d = 9;
            finishSearch();
            resetStop();
            setPondering(false);
            runBench(d);
               
        } else if (cmd == "stop") {
            finishSearch();                       
        } else if (cmd == "quit") {
            break;
        }
    }
    finishSearch();
}