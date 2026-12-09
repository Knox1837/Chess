"""
Position editor: place and remove pieces on a board, then return the FEN
"""
import pygame
import chess
from utils.config import *
from ui.display import draw_text, present
from ui.game_ui import load_piece_images, draw_board, draw_pieces, draw_coordinates

PANEL_BG = (38, 36, 33)
BTN = (62, 60, 57)
BTN_ON = (92, 130, 80)
CELL = 42
PIECES = [chess.Piece(t, c) for t in (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)
          for c in (chess.WHITE, chess.BLACK)]


def _image_key(piece):
    color = 'w' if piece.color == chess.WHITE else 'b'
    sym = piece.symbol()
    return f"N{color}" if sym.lower() == "n" else f"{sym.upper() if color == 'w' else sym.lower()}{color}"


def edit_position(win, clock, fen=None):
    """Edit a position with the mouse. Returns the new FEN on Done, or None on Cancel/ESC"""
    try:
        board = chess.Board(fen) if fen else chess.Board()
    except ValueError:
        board = chess.Board()
    images = load_piece_images()
    wanted = board.castling_rights                  # castling rights the user asked for (cleaned on Done)
    turn = board.turn
    tool = chess.Piece(chess.PAWN, chess.WHITE)     # None = eraser
    message = ""

    x0 = WIDTH + 20
    palette = {i: pygame.Rect(x0 + (i % 2) * (CELL + 6), 60 + (i // 2) * (CELL + 2), CELL, CELL) for i in range(len(PIECES))}
    eraser = pygame.Rect(x0, 60 + 6 * (CELL + 2) + 4, 240, 30)
    turn_btn = pygame.Rect(x0, eraser.bottom + 6, 240, 30)
    castle_btns = {flag: pygame.Rect(x0 + i * 34, turn_btn.bottom + 6, 30, 30)
                   for i, flag in enumerate((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8))}
    castle_names = {chess.BB_H1: "K", chess.BB_A1: "Q", chess.BB_H8: "k", chess.BB_A8: "q"}
    row_y = castle_btns[chess.BB_H1].bottom + 6
    clear_btn = pygame.Rect(x0, row_y, 116, 30)
    start_btn = pygame.Rect(x0 + 124, row_y, 116, 30)
    done_btn = pygame.Rect(x0, row_y + 38, 116, 34)
    cancel_btn = pygame.Rect(x0 + 124, row_y + 38, 116, 34)

    def square_at(pos):
        col, row = pos[0] // SQUARE_SIZE, pos[1] // SQUARE_SIZE
        if 0 <= col < 8 and 0 <= row < 8 and pos[0] < WIDTH:
            return chess.square(col, 7 - row)
        return None

    def paint(pos, erase=False):
        sq = square_at(pos)
        if sq is None:
            return
        if erase or tool is None:
            board.remove_piece_at(sq)
        else:
            board.set_piece_at(sq, tool)

    dragging = None                                 # mouse button held down over the board (paint while dragging)
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return None
            if event.type == pygame.MOUSEBUTTONUP:
                dragging = None
            if event.type == pygame.MOUSEMOTION and dragging and square_at(event.pos) is not None:
                paint(event.pos, erase=(dragging == 3))
            if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                pos = event.pos
                if square_at(pos) is not None:
                    dragging = event.button
                    paint(pos, erase=(event.button == 3))
                    message = ""
                    continue
                if event.button != 1:
                    continue
                for i, rect in palette.items():
                    if rect.collidepoint(pos):
                        tool = PIECES[i]
                if eraser.collidepoint(pos):
                    tool = None
                elif turn_btn.collidepoint(pos):
                    turn = not turn
                elif clear_btn.collidepoint(pos):
                    board.clear_board()
                    wanted = 0
                elif start_btn.collidepoint(pos):
                    board = chess.Board()
                    wanted, turn = board.castling_rights, chess.WHITE
                elif cancel_btn.collidepoint(pos):
                    return None
                elif done_btn.collidepoint(pos):
                    board.turn = turn
                    board.ep_square = None
                    board.castling_rights = wanted & board.clean_castling_rights()
                    if board.is_valid():
                        return board.fen()
                    message = "Illegal position"
                else:
                    for flag, rect in castle_btns.items():
                        if rect.collidepoint(pos):
                            wanted ^= flag

        win.fill((30, 30, 30))
        draw_board(win)
        draw_coordinates(win)
        draw_pieces(win, board, images)
        pygame.draw.rect(win, PANEL_BG, (WIDTH, 0, PANEL_WIDTH, HEIGHT))
        draw_text(win, "Edit position", 26, (255, 255, 255), (WIDTH + PANEL_WIDTH // 2, 16), bold=True, anchor="midtop")
        small = pygame.transform.smoothscale
        for i, rect in palette.items():
            pygame.draw.rect(win, BTN_ON if tool == PIECES[i] else BTN, rect, border_radius=5)
            win.blit(small(images[_image_key(PIECES[i])], (CELL - 8, CELL - 8)), (rect.x + 4, rect.y + 4))
        for rect, label, on in ((eraser, "Eraser", tool is None),
                                (turn_btn, f"{'White' if turn else 'Black'} to move", False),
                                (clear_btn, "Clear", False), (start_btn, "Start", False),
                                (done_btn, "Done", False), (cancel_btn, "Cancel", False)):
            pygame.draw.rect(win, BTN_ON if on else BTN, rect, border_radius=5)
            draw_text(win, label, 20, (230, 230, 230), rect.center, anchor="center")
        for flag, rect in castle_btns.items():
            pygame.draw.rect(win, BTN_ON if wanted & flag else BTN, rect, border_radius=5)
            draw_text(win, castle_names[flag], 20, (230, 230, 230), rect.center, anchor="center")
        draw_text(win, "Left click: place   Right click: erase", 16, (150, 150, 150), (x0, done_btn.bottom + 10))
        if message:
            draw_text(win, message, 22, (230, 80, 80), (x0, done_btn.bottom + 32))
        present()
        clock.tick(60)
