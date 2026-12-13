# Changelog

## Unreleased

### Game
- Promotion picker: a human pawn reaching the last rank asks for a queen, knight, rook or bishop (it used to
  always promote to a queen).
- The AI's hash table is 256 MB (was 64 MB), which suits several search threads.
- Removed the legacy "Train New AI Model" menu option and the old trainer modules (`chess_trainer.py`,
  `chess_net.py`, `pgn_processor.py`) and the `--train` command line options. Menu options are renumbered
  (3 Play vs Stockfish, 4 Estimate AI Elo, 5 Exit).
- Added `LICENSE` (MIT) and `requirements.txt`.

### Engine
- Better late move reductions (adjusted for improving positions, killer and history moves): about +30 Elo in
  self-play, interval above 0.
- Countermove and continuation history, and internal iterative reduction, both on by default: about +20 Elo
  together in self-play, not statistically proven (the interval includes 0). Both can be switched off with the
  `ContHist` and `IIR` options.
- The experimental NNUE path now updates its first layer incrementally and uses int16 arithmetic with AVX2
  (about 2x faster per node). It is still weaker than the hand-written evaluation at equal depth and time, so
  it stays off.
- Eight extra evaluation terms (pawn structure, outposts, pawn threats and others) are in the code with weight 0:
  fitted weights showed no measurable gain.

- Retrained the experimental network on 17.4M positions and shrank it to 64 hidden units: it now matches the
  hand-written evaluation at equal time (-8 Elo, interval -44 to +27), so it stays off. Faster dense layers in the
  quantized evaluation (no measurable Elo change).

- Singular extensions (new `Singular` option, on by default): the hash move is searched one ply deeper when a
  reduced search that skips it shows every other move is clearly worse. +22 and +23 Elo in two 1000-game
  self-play matches on different openings (intervals +4 to +41 and +5 to +42).
- Internal iterative reduction now starts at depth 6 (was 4): +19 Elo in a 1000-game self-play match (interval
  +1 to +38), +22 in an earlier 400-game one. Also tested without a gain: `RFP` 50/120, `FP` 80/170,
  `Aspiration` 12/50, `IIR` 2.
- Both changes together: +35 Elo against the previous build in a 1000-game self-play match (interval +17 to +53).

### Tools
- `match_engines.py`: `--depth` (fixed-depth matches) and a match no longer aborts when an engine fails to quit.
- `tune_eval.py`: `--only-extra` and `--start` options.
- `bench_nps.py` compares speed with and without the network.

## v1.0.0

A chess game (Python and pygame) with a fast C++ engine behind it, and the tools used to measure and improve it.

### Game
- Play against the AI as White, Black or a random side, against a friend, or against Stockfish.
- Move list next to the board in standard notation. Step through earlier positions with the arrow keys, the
  buttons or by clicking a move, and the board shows that position.
- Ends in checkmate or a draw: stalemate, insufficient material, threefold repetition or the fifty-move rule.
- File letters and rank numbers on the board, undo, reset and a switch-sides key.
- The strong AI plays its first moves from an opening book, thinks on your time (pondering) and uses several
  search threads.

### Engine
- UCI engine written in C++: principal-variation search, transposition table shared between threads,
  null-move, futility and late-move pruning, static exchange evaluation, history ordering, aspiration windows,
  Lazy SMP multi-threading and time management with a game clock.
- Hand-written evaluation (piece-square tables, pawn structure, rook files, bishop pair, king shield) tuned on
  Lichess evaluations, with mobility and king-zone terms.
- Roughly 2800-2900 against Stockfish limited to a given Elo with a 10 s + 0.1 s clock, and 2600-2650 at a
  fixed 0.1 s per move (single-threaded). These are benchmark figures against Stockfish's limited-strength mode,
  not an official rating.

### Tools
- `evaluate_engine.py` plays the engine against Stockfish (fixed time per move or a real game clock).
- `match_engines.py` plays two engine builds or option sets against each other, for testing changes.
- `tune_eval.py` fits the evaluation weights to the prepared Lichess data.
- `build_book.py` builds the opening book (Polyglot format).

### Requirements
Python with `pygame` and `python-chess`. The engine is built with CMake (`cmake -B build`, then
`cmake --build build --config Release`); the Windows download below already contains `engine/bin/chess_engine.exe`.
Stockfish is optional and not included. See the README for details.