"""
Menu Controller - handles menu navigation
"""
import pygame
import sys
import os
from pathlib import Path


def _play_one_elo_game(args):
    """Worker plays a single game (AI vs Stockfish at a fixed Elo)"""
    model_path, skill_level, stockfish_path, target_elo, ai_is_white, sf_time = args
    import chess
    import chess.engine
    from engine.ai.chess_ai import ChessAI

    ai = ChessAI(model_path=model_path, skill_level=skill_level)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": target_elo})

    try:
        board = chess.Board()
        while not board.is_game_over():
            if (board.turn == chess.WHITE) == ai_is_white:
                move_result = ai.choose_move(board)
                if move_result:
                    board.push(move_result['move'])
                else:
                    break
            else:
                sf_result = engine.play(board, chess.engine.Limit(time=sf_time))
                board.push(sf_result.move)

        outcome = board.outcome()
        if outcome is None:
            return 'incomplete'
        if outcome.winner is None:
            return 'draw'
        return 'win' if (outcome.winner == chess.WHITE) == ai_is_white else 'loss'
    finally:
        engine.quit()


class MenuController:
    """Controls menu navigation and starting games"""
    
    def __init__(self, win, clock):
        from ui.menu import show_menu
        from controllers.game_controller import GameController
        
        self.win = win
        self.clock = clock
        self.show_menu = show_menu
        self.GameController = GameController
    
    def run(self):
        """Main menu loop"""
        print("="*60)
        print("CHESS AI")
        print("="*60)
        print("\nInstructions:")
        print("1. Play against the AI (Option 2)")
        print("2. Play vs Stockfish (Option 3)")
        print("3. Custom game from any position (Option 5)")
        print("4. Chess960 (Option 6)")
        print("5. Exit (Option 7 or ESC)")
        print("="*60)
        
        while True:
            choice = self.show_menu(self.win, self.clock)
            
            if choice == 1:
                print("\nStarting Human vs Human game...")
                self.start_game(use_trained_ai=False)
            
            elif choice == 2:
                side = self.choose_side()
                if side is None:
                    continue
                print("\nStarting game vs Trained AI...")
                self.start_game(use_trained_ai=True, human_color=side)
            
            elif choice == 3:
                self.start_stockfish_game()

            elif choice == 4:
                self.chess960_game()

            elif choice == 5:
                self.custom_game()

            elif choice == 6:
                            self.estimate_elo()
                        
            elif choice == 7:
                print("\n Thanks for playing\n")
                break
        
        pygame.quit()
        sys.exit()
    
    def choose_side(self):
        """Small screen: pick White, Black or Random. Returns chess.WHITE/BLACK, or None for ESC"""
        import random
        import chess
        from ui.display import draw_text, present
        lines = ["W  -  Play as White", "B  -  Play as Black", "R  -  Random", "ESC  -  Back"]
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_w:
                        return chess.WHITE
                    if event.key == pygame.K_b:
                        return chess.BLACK
                    if event.key == pygame.K_r:
                        return random.choice([chess.WHITE, chess.BLACK])
                    if event.key == pygame.K_ESCAPE:
                        return None
            self.win.fill((30, 30, 30))
            w = self.win.get_width()
            draw_text(self.win, "Choose your side", 48, (255, 255, 255), (w // 2, 120), bold=True, anchor="midtop")
            for i, text in enumerate(lines):
                draw_text(self.win, text, 32, (220, 220, 220), (w // 2, 230 + i * 60), anchor="midtop")
            present()
            self.clock.tick(30)

    def chess960_game(self):
        """Chess960: a random start position, then pick the opponent"""
        import random
        import chess
        n = random.randrange(960)
        print(f"Chess960 position #{n}")
        self.custom_game(chess.Board.from_chess960_pos(n).fen(), title=f"Chess960 #{n}")

    def custom_game(self, fen=None, title="Custom game"):
        """Custom game: pick the starting position (unless given), then the opponent"""
        import chess
        from ui.display import draw_text, present
        if fen is None:
            fen = self.choose_position()
        if fen is None:
            return
        lines = ["H  -  Human vs Human", "A  -  Play vs AI", "S  -  Play vs Stockfish", "ESC  -  Back"]
        while True:
            mode = None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    mode = {pygame.K_h: "h", pygame.K_a: "a", pygame.K_s: "s"}.get(event.key)
            if mode == "h":
                self.start_game(use_trained_ai=False, start_fen=fen)
                return
            if mode == "a":
                side = self.choose_side()
                if side is not None:
                    self.start_game(use_trained_ai=True, human_color=side, start_fen=fen)
                    return
            if mode == "s":
                self.start_stockfish_game(start_fen=fen)
                return
            self.win.fill((30, 30, 30))
            w = self.win.get_width()
            draw_text(self.win, title, 48, (255, 255, 255), (w // 2, 120), bold=True, anchor="midtop")
            for i, text in enumerate(lines):
                draw_text(self.win, text, 32, (220, 220, 220), (w // 2, 230 + i * 60), anchor="midtop")
            present()
            self.clock.tick(30)

    def choose_position(self):
        """Small screen: standard start, Chess960, set up the board by hand, or enter a FEN. Returns the FEN, "" for the standard start, or None for ESC"""
        import random
        import chess
        from ui.display import draw_text, present
        from ui.editor import edit_position
        lines = ["S  -  Standard start", "9  -  Chess960 (random start)", "E  -  Set up the board", "F  -  Enter a FEN", "ESC  -  Back"]
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_s:
                        return ""
                    if event.key in (pygame.K_9, pygame.K_KP9):
                        n = random.randrange(960)
                        print(f"Chess960 position #{n}")
                        return chess.Board.from_chess960_pos(n).fen()
                    if event.key == pygame.K_e:
                        fen = edit_position(self.win, self.clock)
                        if fen is not None:
                            return fen
                    if event.key == pygame.K_f:
                        fen = self.enter_fen()
                        if fen is not None:
                            return fen
                    if event.key == pygame.K_ESCAPE:
                        return None
            self.win.fill((30, 30, 30))
            w = self.win.get_width()
            draw_text(self.win, "Starting position", 48, (255, 255, 255), (w // 2, 120), bold=True, anchor="midtop")
            for i, text in enumerate(lines):
                draw_text(self.win, text, 32, (220, 220, 220), (w // 2, 230 + i * 60), anchor="midtop")
            present()
            self.clock.tick(30)

    def enter_fen(self):
        """Small screen: type or paste a FEN. Returns the FEN, "" for the standard start, or None for ESC"""
        import chess
        from ui.display import draw_text, present
        text, error = "", ""
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if not text.strip():
                            return ""
                        try:
                            board = chess.Board(text.strip())
                        except ValueError:
                            error = "Invalid FEN"
                            continue
                        if not board.is_valid():
                            error = "Illegal position"
                            continue
                        return board.fen()
                    elif event.key == pygame.K_TAB:
                        from ui.editor import edit_position
                        edited = edit_position(self.win, self.clock, text.strip() or None)
                        if edited is not None:
                            text, error = edited, ""
                    elif event.key == pygame.K_BACKSPACE:
                        text, error = text[:-1], ""
                    elif event.key == pygame.K_v and event.mod & pygame.KMOD_CTRL:
                        text, error = self._clipboard_text().strip().replace("", " "), ""
                    elif event.unicode and event.unicode.isprintable():
                        text, error = text + event.unicode, ""
            self.win.fill((30, 30, 30))
            w = self.win.get_width()
            draw_text(self.win, "Starting position", 48, (255, 255, 255), (w // 2, 100), bold=True, anchor="midtop")
            draw_text(self.win, "Type or paste (Ctrl+V) a FEN, or leave empty for the standard start", 24, (180, 180, 180), (w // 2, 190), anchor="midtop")
            shown = text if len(text) <= 70 else "..." + text[-67:]
            draw_text(self.win, shown + "_", 26, (255, 255, 255), (w // 2, 250), anchor="midtop")
            if error:
                draw_text(self.win, error, 28, (230, 80, 80), (w // 2, 300), anchor="midtop")
            draw_text(self.win, "TAB  -  Edit on board      ENTER  -  Start      ESC  -  Back", 28, (220, 220, 220), (w // 2, 380), anchor="midtop")
            present()
            self.clock.tick(30)

    @staticmethod
    def _clipboard_text():
        try:
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            try:
                return root.clipboard_get()
            finally:
                root.destroy()
        except Exception:
            return ""

    def start_game(self, use_trained_ai=False, human_color=None, start_fen=None):
        """Start a new game"""
        import chess
        game = self.GameController(self.win, self.clock, use_trained_ai,
                                   human_color=chess.WHITE if human_color is None else human_color,
                                   start_fen=start_fen or None)
        game.run()
    
    def quick_start(self, start_fen=None):
        """Quick start for immediate play"""
        print("Quick Start: Loading chess game...")
        
        game = self.GameController(self.win, self.clock, True, start_fen=start_fen)
        game.game.ai_enabled = True
        
        print("\nGame Started!")
        print("Controls:")
        print("  Click/Drag - Select and move pieces")
        print("  A - Toggle AI")
        print("  S - Switch AI side")
        print("  R - Reset board")
        print("  Z - Undo move")
        print("  ESC - Quit")
        print("\n" + "="*50)
        
        game.run()
    
    def start_stockfish_game(self, start_fen=None):
        """Play directly against Stockfish engine"""
        import chess.engine
        from pathlib import Path

        stockfish_path = Path("engine/stockfish.exe")
        if not stockfish_path.exists():
            print("Stockfish not found at engine/stockfish.exe")
            print("Please download from https://stockfishchess.org/download/")
            input("Press Enter to return to menu...")
            return

        side = self.choose_side()
        if side is None:
            return
        game = self.GameController(self.win, self.clock, use_trained_ai=False, human_color=side,
                                   start_fen=start_fen or None)
        game.game.ai_enabled = True

        # Patch the AI's choose_move to use Stockfish directly
        engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path))

        original_choose_move = game.game.ai.choose_move

        def stockfish_move(board):
            try:
                result = engine.play(board, chess.engine.Limit(time=1.0))
                return {
                    'move': result.move,
                    'eval': 0,
                    'move_san': board.san(result.move)
                }
            except Exception as e:
                print(f"Stockfish error: {e}")
                return original_choose_move(board)

        game.game.ai.choose_move = stockfish_move

        print("Playing vs Stockfish (1 second per move)")
        print("Controls: A=toggle AI, S=switch sides, R=reset, Z=undo, ESC=menu")

        game.run()
        engine.quit()

    def estimate_elo(self):
        """Estimate AI Elo by playing against Stockfish at different levels"""
        import chess.engine
        from pathlib import Path

        print("\n" + "="*60)
        print("AI ELO ESTIMATOR")
        print("="*60)

        stockfish_path = Path("engine/stockfish.exe")
        if not stockfish_path.exists():
            print("Stockfish not found at engine/stockfish.exe")
            print("Please download from https://stockfishchess.org/download/")
            input("Press Enter to return to menu...")
            return

        try:
            num_games = int(input("Games per Elo level (5-50, recommend 10): ") or "10")
            num_games = max(5, min(50, num_games))
        except ValueError:
            num_games = 20

        try:
            num_workers = int(input(f"Parallel workers (1-{os.cpu_count()}, recommend {max(1, os.cpu_count() - 1)}): ") or str(max(1, os.cpu_count() - 1)))
            num_workers = max(1, min(os.cpu_count(), num_workers))
        except ValueError:
            num_workers = max(1, os.cpu_count() - 1)

        import concurrent.futures

        test_elos = [1320, 1400, 1500, 1600, 1800]  # 1320 is the min allowed by stockfish used
        results = {}

        print(f"\nPlaying {num_games} games at each Elo level, {num_workers} in parallel...")
        print("Press Ctrl+C to stop early.\n")

        try:
            for target_elo in test_elos:
                jobs = [
                    (None, 4, str(stockfish_path), target_elo, game_num % 2 == 0, 0.1)
                    for game_num in range(num_games)
                ]

                wins = draws = losses = 0
                with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as pool:
                    for outcome in pool.map(_play_one_elo_game, jobs):
                        if outcome == 'win':
                            wins += 1
                        elif outcome == 'draw':
                            draws += 1
                        elif outcome == 'loss':
                            losses += 1
                        # 'incomplete' games (no legal move returned) are dropped

                total = wins + draws + losses
                score = (wins + 0.5 * draws) / total if total > 0 else 0
                results[target_elo] = score

                print(f"vs Stockfish {target_elo}: "
                    f"{wins}W {draws}D {losses}L  "
                    f"score={score:.2f}  "
                    f"{'→ Stronger ↑' if score > 0.6 else '→ Roughly equal ≈' if score > 0.4 else '→ Weaker ↓'}")

                # Stop early if clearly outmatched
                if score < 0.15:
                    print(f"  Stopping:- AI is too weak for higher levels")
                    break
                if score > 0.85:
                    print(f"  Clearly stronger at this level")

        except KeyboardInterrupt:
            print("\nStopped early.")

        # Estimate Elo from results
        print("\n" + "="*60)
        print("RESULT")
        print("="*60)

        import math

        implied_elos = []
        for target_elo, score in sorted(results.items()):
            games_played = num_games  # same fixed count per level in this loop
            if 0.0 < score < 1.0:
                diff = 400 * math.log10(score / (1 - score))
                implied_elos.append((target_elo + diff, games_played))

        if implied_elos:
            total_weight = sum(w for _, w in implied_elos)
            estimated_elo = int(sum(e * w for e, w in implied_elos) / total_weight)

            elo_variances = []
            for target_elo, score in sorted(results.items()):
                if 0.0 < score < 1.0:
                    se = math.sqrt(score * (1 - score) / max(1, num_games))
                    # local derivative of 400*log10(s/(1-s)) w.r.t. s
                    slope = 400 / math.log(10) * (1 / score + 1 / (1 - score))
                    elo_variances.append((slope * se) ** 2)
            if elo_variances:
                combined_se = math.sqrt(sum(elo_variances)) / len(elo_variances)
                print(f"Estimated Elo: ~{estimated_elo} (95% CI: ±{int(1.96 * combined_se)})")
            else:
                print(f"Estimated Elo: ~{estimated_elo}")
        else:
            scores = list(results.values())
            elos = list(results.keys())
            if all(s > 0.6 for s in scores):
                print(f"Estimated Elo: >{max(elos)} (stronger than all tested levels)")
            elif all(s < 0.4 for s in scores):
                print(f"Estimated Elo: <{min(elos)} (weaker than all tested levels)")

        input("\nPress Enter to return to menu...")