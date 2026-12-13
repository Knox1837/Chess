"""
Generate search-labeled training positions with the C++ engine (self-play), in the same format `train_nnue.py train` reads.

python label_positions.py --positions 200000 --depth 8 --out engine/data/processed/search_trial
python train_nnue.py train --data engine/data/processed/search_trial --out engine/models/saved_trial --epochs 30
python train_nnue.py compare --data engine/data/processed/search_trial --net engine/models/saved_trial/nnue.npz
"""
import argparse
import json
import multiprocessing as mp
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.models.nnue import pack_board  # noqa: E402

ENGINE = Path("engine/bin/chess_engine.exe" if sys.platform == "win32" else "engine/bin/chess_engine")
MAX_CP = 2000          # drop labels beyond this (matches `prepare`)
ADJUDICATE_CP = 1500   # end the game once it is clearly decided

class Engine:
    def __init__(self, exe, hash_mb, use_net):
        self.p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")
        self.send(f"setoption name Hash value {hash_mb}")
        self.send("setoption name Threads value 1")
        if use_net:
            self.send(f"setoption name EvalFile value {use_net}")
        else:
            self.send("setoption name UseNNUE value false")
        self.send("isready")
        self.wait("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, prefix):
        for line in self.p.stdout:
            if line.startswith(prefix):
                return line
        raise RuntimeError("engine exited")

    def search(self, moves, depth):
        """Returns (cp or None if mate, best move uci), score relative to the side to move."""
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.send(f"go depth {depth}")
        cp = None
        for line in self.p.stdout:
            if line.startswith("info") and " score " in line:
                t = line.split()
                k = t.index("score")
                cp = int(t[k + 2]) if t[k + 1] == "cp" else None
            elif line.startswith("bestmove"):
                return cp, line.split()[1]
        raise RuntimeError("engine exited")

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()

def worker(wid, a, q, stop):
    import chess
    rng = random.Random(a.seed * 1000 + wid)
    eng = Engine(a.exe, a.hash, a.net)
    try:
        while not stop.is_set():
            board = chess.Board()
            moves = []
            for _ in range(rng.randint(6, 10)):                     # random opening for variety
                m = rng.choice(list(board.legal_moves))
                moves.append(m.uci())
                board.push(m)
                if board.is_game_over():
                    break
            if board.is_game_over():
                continue
            batch = []
            while not board.is_game_over(claim_draw=True) and board.ply() < a.max_ply and not stop.is_set():
                cp, best = eng.search(moves, a.depth)
                if cp is not None and abs(cp) > ADJUDICATE_CP:
                    break
                mv = chess.Move.from_uci(best)
                quiet = not (board.is_check() or board.is_capture(mv) or mv.promotion)
                if cp is not None and abs(cp) <= MAX_CP and quiet and rng.random() < a.keep_prob:
                    batch.append(([int(x) for x in pack_board(board)], cp))
                if rng.random() < a.random_move_prob:               # occasional random move: wider coverage
                    mv = rng.choice(list(board.legal_moves))
                moves.append(mv.uci())
                board.push(mv)
            if batch:
                q.put(batch)
    finally:
        eng.close()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=int, default=200_000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--out", default="engine/data/processed/search_trial")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    ap.add_argument("--hash", type=int, default=16, help="MB per worker")
    ap.add_argument("--net", default=None, help="label with this nnue.bin instead of the hand-written eval")
    ap.add_argument("--exe", default=str(ENGINE))
    ap.add_argument("--max-ply", type=int, default=200)
    ap.add_argument("--keep-prob", type=float, default=0.5, help="fraction of quiet positions kept (decorrelates neighbours)")
    ap.add_argument("--random-move-prob", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    import numpy as np
    if not Path(a.exe).is_file():
        sys.exit(f"{a.exe} not found - build the engine first (cmake -B build && cmake --build build)")

    q, stop = mp.Queue(), mp.Event()
    procs = [mp.Process(target=worker, args=(i, a, q, stop), daemon=True) for i in range(a.workers)]
    for p in procs:
        p.start()

    bbs = np.zeros((a.positions, 12), dtype=np.uint64)
    cps = np.zeros(a.positions, dtype=np.int16)
    n, t0 = 0, time.time()
    try:
        while n < a.positions:
            for planes, cp in q.get():
                if n >= a.positions:
                    break
                bbs[n] = planes
                cps[n] = cp
                n += 1
            print(f"\r{n:,}/{a.positions:,}  ({n / (time.time() - t0):,.0f} pos/s)", end="", flush=True)
    finally:
        stop.set()
        for p in procs:
            p.terminate()
    print()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "bitboards.npy", bbs[:n])
    np.save(out / "labels.npy", cps[:n])
    (out / "meta.json").write_text(json.dumps({"positions": n, "perspective": "stm", "depth": a.depth,
                                               "labeller": "net" if a.net else "hand"}))
    print(f"Saved {n:,} positions to {out}")

if __name__ == "__main__":
    mp.freeze_support()
    main()
