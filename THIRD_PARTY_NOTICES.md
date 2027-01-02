# Third-party notices

Niikoo is released under the [MIT License](LICENSE). It uses the following third-party material, which remains
under its own terms.

## Code

| Component | Used for | Location | License |
|-----------|----------|----------|---------|
| [chess-library](https://github.com/Disservin/chess-library) 0.9.9 by Disservin | Board, move generation, rules | `src/chess.hpp` | MIT |
| [Fathom](https://github.com/jdart1/Fathom), (c) Ronald de Man, basil00 and Jon Dart | Syzygy tablebase probing | `src/fathom/` | MIT |

The full license texts are kept at the top of the source files.

## Data

| Material | Used for | Source and terms |
|----------|----------|------------------|
| Lichess evaluation database | Training the network | [database.lichess.org](https://database.lichess.org/), CC0 |
| `Perfect2023.bin` by Sedat Canbaz | Opening book | [chessengeria.eu](https://www.chessengeria.eu/post/perfect-2023-books), see the source for terms |

## Techniques

Alpha-beta search, transposition tables, late move reductions, history heuristics and NNUE with king and output
buckets are widely published ideas.