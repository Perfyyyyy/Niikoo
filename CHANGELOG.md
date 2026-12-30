# Changelog

## [1.2] - 2026-12-30

### Added
- Pawn correction history

### Changed
- The handcrafted evaluation has been removed. Evaluation is now NNUE only.
- The default network is built into the executable; `EvalFile` overrides it.

### Fixed
- Stalemate detection in quiescence search when the side to move has only king and pawns.
- Quiet queen promotions are now searched in quiescence.
- Checkmate on the 100th halfmove is scored as mate, not a draw.
- Invalid FENs and illegal moves are rejected.
- `go infinite` waits for `stop`, and negative clock times are handled.
- Changing `BookFile` or `SyzygyProbeDepth` now stops the running search first.
- The CI benchmark no longer rebuilds the executable for the build machine's CPU.

## [1.1] - 2026-11-19

### Changed
- New v4 network.
- Updated NNUE loader and build system.

## [1.0.0] - 2026-11-16

- First public release: alpha-beta search, NNUE evaluation (king buckets, pairwise activation, two dense layers,
  output buckets), Lazy SMP, Syzygy tablebases, Polyglot books and UCI.