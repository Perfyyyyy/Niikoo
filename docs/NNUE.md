# The Niikoo network

Niikoo evaluates positions with an efficiently updatable neural network (NNUE). This page describes the current
network, **v4** (`nets/netv4.bin`), which is built into the executable by default.

## Architecture

```text
own perspective:       768 inputs x 16 king buckets -> accumulator (768) -> pairwise -> 384 \
                                                                                             768 -> 16 -> 32 -> 1
opponent perspective:  768 inputs x 16 king buckets -> accumulator (768) -> pairwise -> 384 /
```

There are 8 separate sets of dense layers, chosen by the number of pieces on the board.

## Inputs

Each side sees the board from its own point of view. A feature is one combination of piece owner (own or enemy),
piece type and square, giving 2 x 6 x 64 = 768 features.

- **Orientation:** the board is flipped vertically for Black.
- **Mirroring:** when that side's king is on files e to h, the board is also mirrored horizontally.
- **King buckets:** that side's king square selects one of 16 separate weight sets.

```text
index = bucket * 768 + (is_enemy * 6 + piece_type) * 64 + square
```

Bucket by king square, after flipping and mirroring:

| Rank | a  | b  | c  | d  |
|-----:|---:|---:|---:|---:|
| 8    | 14 | 14 | 15 | 15 |
| 7    | 12 | 12 | 13 | 13 |
| 6    | 10 | 10 | 11 | 11 |
| 5    | 10 | 10 | 11 | 11 |
| 4    | 8  | 8  | 9  | 9  |
| 3    | 8  | 8  | 9  | 9  |
| 2    | 4  | 5  | 6  | 7  |
| 1    | 0  | 1  | 2  | 3  |

## Forward pass

1. Clip both accumulators to `[0, QA]`.
2. In each one, multiply the first half by the second half element by element: `(a * b + 128) >> 8`.
3. Concatenate the results, side to move first.
4. Pass them through the dense layers (16, then 32), clipping each to `[0, 1]`.
5. Multiply the output by the scale to get centipawns for the side to move.

The output bucket is `(piece_count - 2) / 4`, limited to 0..7.

After the network, a few hand-written endgame rules (mop-up, drawish material, opposite-coloured bishops) may
adjust the score when little material is left. The result is limited to +/-20000.

## Efficient updates

A move changes only a few features, so the engine adds and subtracts those columns instead of recomputing the
accumulator. When a king changes bucket or mirroring, that perspective is rebuilt from a per-bucket cache
("Finny table"), applying only the difference from the position stored there.

`make verify` builds a slow version that checks every incremental update against a full refresh.

## Quantisation

| Constant | v4 value | Meaning                                  |
|----------|---------:|------------------------------------------|
| `QA`     |      255 | Scale of the accumulator weights         |
| `QW`     |       96 | Scale of the first dense layer's weights |
| `scale`  |      400 | Converts the output to centipawns        |

The first dense layer is stored as `int16` and converted to `int8` on load, rescaling any row whose largest
weight exceeds 64. Later layers use floats.

## File format (`CHSNNUE3`)

All values are little-endian. The header is the 8-byte magic `CHSNNUE3` followed by eight 32-bit integers:
hidden size, QA, QW, scale, king buckets, output buckets, L2 size and L3 size.

| Block                | Type    | Count        |   v4 bytes |
|----------------------|---------|--------------|-----------:|
| Header               | -       | -            |         40 |
| Accumulator weights  | `int16` | 16 x 768 x H | 18,874,368 |
| Accumulator biases   | `int16` | H            |      1,536 |
| First layer weights  | `int16` | 8 x 16 x H   |    196,608 |
| First layer biases   | `float` | 8 x 16       |        512 |
| Second layer weights | `float` | 8 x 32 x 16  |     16,384 |
| Second layer biases  | `float` | 8 x 32       |      1,024 |
| Output weights       | `float` | 8 x 32       |      1,024 |
| Output biases        | `float` | 8            |         32 |
| **Total**            |         |              | **19,091,528** |

`H` is the hidden size (768 in v4). The loader accepts multiples of 64 up to 1024, and rejects files of any
other length. Older `CHSNNUE1` and `CHSNNUE2` files are not supported.

## Using another network

At run time:

```text
setoption name EvalFile value path/to/net.bin
```

To build a different network into the executable:

```sh
make DEFAULT_NET=path/to/net.bin
```

## Training data

v4 was trained on Stockfish evaluations of positions from the
[Lichess evaluation database](https://database.lichess.org/) (CC0). Training on self-play data is planned.