<p align="center"><img src="docs/assets/banner.svg" alt="Niikoo, a UCI chess engine" width="880"></p>

<p align="center">
  <a href="https://github.com/Perfyyyyy/Niikoo/actions/workflows/ci.yml"><img src="https://github.com/Perfyyyyy/Niikoo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Perfyyyyy/Niikoo/releases"><img src="https://img.shields.io/github/v/release/Perfyyyyy/Niikoo" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus" alt="C++17">
  <img src="https://img.shields.io/badge/protocol-UCI-555" alt="UCI">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#-strength">Strength</a> · <a href="#-getting-started">Getting started</a> · <a href="#-building">Building</a> ·
  <a href="#-uci-options">UCI options</a> · <a href="#-how-it-works">How it works</a>
</p>

---

The current network was trained on Stockfish evaluations of positions from the
[Lichess database](https://database.lichess.org/). Training on self-play data is planned.

## <img src="docs/assets/strength.svg" width="22" alt=""> Strength

**3388.4 ± 10.8** over 2,500 games at 20s+0.2s, measured with the v4 network
([full table](docs/gauntlet%20results/2026.11.19.ordo.txt)).

| Opponent      | Rating |
|---------------|-------:|
| Akimbo 1.0.0  |   3474 |
| SmallBrain 7.0 |  3441 |
| Tunguska      |   3362 |
| Laser 1.7     |   3338 |
| Mr Bob 1.3.0  |   3313 |

Ratings are relative to this pool and are not directly comparable with other rating lists.

## <img src="docs/assets/start.svg" width="22" alt=""> Getting started

Windows x64 builds are on the [Releases](https://github.com/Perfyyyyy/Niikoo/releases) page and need a CPU
with AVX2. Add the engine to any UCI interface, such as Cute Chess or Arena.

- **Network:** builds from the current source have it inside the executable. For v1.1 and earlier, take the
  matching file from [`nets/`](nets) and set `EvalFile` to its path.
- **Opening book (optional):** copy [`Perfect2023.bin`](src/book/Perfect2023.bin) into the engine's working folder.
- **Tablebases (optional):** put Syzygy files in a `syzygy` folder there, or set `SyzygyPath`.

To play against it in a terminal:

```sh
niikoo.exe play
```

## <img src="docs/assets/build.svg" width="22" alt=""> Building

The target is Windows. On Windows, use the MSYS2 UCRT64 terminal:

```sh
pacman -S make mingw-w64-ucrt-x86_64-gcc
make -j8
```

On Linux you can cross-compile with MinGW-w64:

```sh
sudo apt install g++-mingw-w64-x86-64-posix gcc-mingw-w64-x86-64-posix
make -j8
```

| Command       | Result                                                             |
|---------------|--------------------------------------------------------------------|
| `make`        | Optimised build with LTO                                           |
| `make pgo`    | Profile-guided build                                               |
| `make avx2`   | Portable AVX2 build, `niikoo-avx2.exe`                             |
| `make verify` | Slow build that checks every incremental accumulator update        |
| `make bench`  | Fixed-depth benchmark (`DEPTH=9` by default)                       |
| `make clean`  | Remove build output                                                |

A native Windows build is tuned for the CPU it is built on (`-march=native`). To share the executable, use
`make avx2`. To choose the embedded network, pass `DEFAULT_NET=path/to/net.bin`.

## <img src="docs/assets/options.svg" width="22" alt=""> UCI options

| Option             | Default         | Description                                       |
|--------------------|-----------------|---------------------------------------------------|
| `Hash`             | 64              | Transposition table size in MB                    |
| `Threads`          | 1               | Search threads                                    |
| `Ponder`           | false           | Think on the opponent's time                      |
| `MoveOverhead`     | 50              | Time in ms held back for interface or network lag |
| `EvalFile`         | `<empty>`       | External network; empty uses the embedded one     |
| `BookFile`         | `Perfect2023.bin` | Polyglot opening book                           |
| `SyzygyPath`       | `syzygy`        | Tablebase folder                                  |
| `SyzygyProbeDepth` | 1               | Minimum depth for tablebase probes                |
| `Clear Hash`       | button          | Clear the transposition table                     |

For engine testing, set `BookFile` to `none` so the built-in book does not affect results.

## <img src="docs/assets/how.svg" width="22" alt=""> How it works

**Search.** Iterative deepening principal variation search with aspiration windows and a quiescence search.

- *Pruning:* razoring, reverse futility, null move, ProbCut, futility, late move and SEE pruning
- *Extensions and reductions:* check and singular extensions, late move reductions, internal iterative reductions
- *Move ordering:* transposition table move, captures, killers, counter moves, and quiet, continuation and capture history
- *Parallelism:* Lazy SMP

**Evaluation.**

```text
768 piece-square inputs x 16 king buckets
  -> 768 accumulator per side (int16, updated incrementally)
  -> clipped pairwise product
  -> 16 -> 32 -> 1      (8 output buckets, chosen by piece count)
```

A few hand-written endgame rules (mop-up and drawish material) adjust the network's output.

Inference uses AVX2, and switches to AVX-VNNI or AVX-512 VNNI at run time when the CPU supports it.
The AVX-VNNI path requires GCC 11+ or Clang 12+ at build time.

## <img src="docs/assets/layout.svg" width="22" alt=""> Repository layout

```text
src/     engine source
nets/    released networks
docs/    notes, test results and README images
```

## <img src="docs/assets/contrib.svg" width="22" alt=""> Contributing

Bug reports and pull requests are welcome. For changes that should not affect the search, `make bench`
must report the same node count before and after. Changes to search or evaluation should be tested with SPRT.

## <img src="docs/assets/credits.svg" width="22" alt=""> Credits

- [chess-library](https://github.com/Disservin/chess-library) by Disservin: board and move generation (MIT)
- [Fathom](https://github.com/jdart1/Fathom): Syzygy probing (MIT)
- [Lichess evaluation database](https://database.lichess.org/): training data (CC0)
- [Perfect 2023](https://www.chessengeria.eu/post/perfect-2023-books) by Sedat Canbaz: opening book

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.

## <img src="docs/assets/license.svg" width="22" alt=""> License

[MIT](LICENSE)
