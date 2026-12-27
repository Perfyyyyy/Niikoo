#include <cstdlib>
#include <iostream>
#include <string>
#include "book.hpp"
#include "eval.hpp"
#include "play.hpp"
#include "tb.hpp"
#include "uci.hpp"

int main(int argc, char** argv) {
    std::string err;
    if (!loadEmbeddedNNUE(&err)) {                         
        std::cerr << "embedded net is invalid: " << err << std::endl;
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "bench") {      
        runBench(argc > 2 ? std::atoi(argv[2]) : 9);
        return 0;
    }

    if (!loadBook("Perfect2023.bin"))
        std::cerr << "Warning: book not found, playing without a book\n";
    if (tbInit("syzygy"))                                   
        std::cerr << "Syzygy tables loaded, up to " << tbLargest() << " pieces\n";
    else
        std::cerr << "Warning: no Syzygy tables found in ./syzygy, playing without them\n";
    if (argc > 1 && std::string(argv[1]) == "play") play();
    else uciLoop();
    return 0;
}