"""
UI drawing functions
"""
import pygame
import chess
from utils.config import *
from ui.display import draw_text, text_size

def load_piece_images():
    """Load chess piece images"""
    pieces = ["pawn", "rook", "knight", "bishop", "queen", "king"]
    colors = ["w", "b"]
    images = {}
    
    for piece in pieces:
        for color in colors:
            try:
                import os
                path = os.path.join(ASSETS_DIR, f"{color}-{piece}.png")
                image = pygame.image.load(path)
                image = pygame.transform.smoothscale(image, (SQUARE_SIZE, SQUARE_SIZE))
                
                if piece == "knight":
                    key = f"N{color}"
                else:
                    key = f"{piece[0].upper() if color == 'w' else piece[0].lower()}{color}"
                images[key] = image
            except Exception as e:
                print(f"Warning: Could not load {path}: {e}")
                # Create placeholder
                surf = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE))
                surf.fill((255, 0, 0) if color == 'w' else (0, 0, 255))
                images[key] = surf
    
    return images

def draw_board(win):
    """Draw chess board"""
    for row in range(ROWS):
        for col in range(COLS):
            color = WHITE if (row + col) % 2 == 0 else BLACK
            pygame.draw.rect(win, color, (col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))

_coord_size = max(12, SQUARE_SIZE // 5)

def draw_coordinates(win, flipped=False):
    """Draw file letters (bottom edge) and rank numbers (left edge) inside the edge squares"""
    pad = 3
    for i in range(8):
        # file letter on the bottom row, at that column's bottom-right corner
        file_char = chr(ord('a') + (7 - i if flipped else i))
        light = (7 + i) % 2 == 0                      # square colour at (row 7, col i)
        draw_text(win, file_char, _coord_size, BLACK if light else WHITE,
                  ((i + 1) * SQUARE_SIZE - pad, HEIGHT - pad), bold=True, anchor="bottomright")
        # rank number on the left column, at that row's top-left corner
        rank_char = str(i + 1 if flipped else 8 - i)
        light = (i + 0) % 2 == 0                      # square colour at (row i, col 0)
        draw_text(win, rank_char, _coord_size, BLACK if light else WHITE,
                  (pad, i * SQUARE_SIZE + pad), bold=True)

def draw_pieces(win, board, piece_images, flipped=False):
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            row = 7 - chess.square_rank(square) if not flipped else chess.square_rank(square)
            col = chess.square_file(square) if not flipped else 7 - chess.square_file(square)
            
            symbol = piece.symbol()
            color = 'w' if piece.color == chess.WHITE else 'b'
            if symbol.lower() == "n":
                key = f"N{color}"
            else:
                key = f"{symbol.upper() if color == 'w' else symbol.lower()}{color}"
            
            if key in piece_images:
                win.blit(piece_images[key], (col * SQUARE_SIZE, row * SQUARE_SIZE))

# move list panel (to the right of the board)
PANEL_BG = (38, 36, 33)
ROW_ALT = (44, 42, 39)
LAST_MOVE_BG = (88, 86, 82)
HEADER_H = 40
FOOTER_H = 52
ROW_H = 30
ROWS_VISIBLE = (HEIGHT - HEADER_H - FOOTER_H - 12) // ROW_H
NUM_W = 46
COL_W = (PANEL_WIDTH - NUM_W - 14) // 2

def move_list_max_scroll(n_plies, has_result=False):
    """Highest scroll value (first visible row) for a move list with n_plies half-moves"""
    rows = (n_plies + 1) // 2 + (1 if has_result else 0)
    return max(0, rows - ROWS_VISIBLE)

def panel_buttons():
    """The four navigation buttons under the move list: start, back, forward, end"""
    w, h, gap = 54, 34, 8
    left = WIDTH + (PANEL_WIDTH - (4 * w + 3 * gap)) // 2
    top = HEIGHT - FOOTER_H + 9
    return {name: pygame.Rect(left + i * (w + gap), top, w, h) for i, name in enumerate(("start", "back", "fwd", "end"))}

def panel_move_at(pos, scroll, n_plies):
    """The half-move (0-based index) whose cell is at pos in the move list, or None"""
    x, y = pos
    if x < WIDTH or y < HEADER_H + 6:
        return None
    row = (y - (HEADER_H + 6)) // ROW_H
    if row >= ROWS_VISIBLE:
        return None
    idx = scroll + row
    col = 0 if x - WIDTH - NUM_W < COL_W else 1
    ply = idx * 2 + col
    return ply if ply < n_plies else None

def _draw_nav_button(win, name, rect, enabled):
    pygame.draw.rect(win, (62, 60, 57) if enabled else (46, 44, 41), rect, border_radius=5)
    color = (230, 230, 230) if enabled else (100, 98, 94)
    cx, cy = rect.center
    tri_l = [(cx + 6, cy - 9), (cx + 6, cy + 9), (cx - 7, cy)]     # points left
    tri_r = [(cx - 6, cy - 9), (cx - 6, cy + 9), (cx + 7, cy)]     # points right
    if name == "start":
        pygame.draw.polygon(win, color, [(x - 4, y) for x, y in tri_l])
        pygame.draw.rect(win, color, (cx - 12, cy - 9, 3, 18))
    elif name == "back":
        pygame.draw.polygon(win, color, tri_l)
    elif name == "fwd":
        pygame.draw.polygon(win, color, tri_r)
    else:
        pygame.draw.polygon(win, color, [(x + 4, y) for x, y in tri_r])
        pygame.draw.rect(win, color, (cx + 9, cy - 9, 3, 18))

def draw_review_banner(win, text):
    """A bar across the top of the board while an earlier position is shown"""
    text_h = text_size(text, 18, True)[1]
    bar = pygame.Surface((WIDTH, text_h + 14), pygame.SRCALPHA)
    bar.fill((30, 30, 30, 205))
    win.blit(bar, (0, 0))
    draw_text(win, text, 18, (245, 245, 245), (WIDTH // 2, 7), bold=True, anchor="midtop")

def draw_move_list(win, moves, scroll, result=None, current=None):
    """Chess.com-style move list: one row per full move (number, White's move, Black's move). The current move is highlighted. If current is None, no move is highlighted."""
    if current is None:
        current = len(moves)
    x0 = WIDTH
    pygame.draw.rect(win, PANEL_BG, (x0, 0, PANEL_WIDTH, HEIGHT))
    pygame.draw.line(win, (20, 20, 20), (x0, 0), (x0, HEIGHT), 2)

    draw_text(win, "Moves", 22, (235, 235, 235), (x0 + 14, HEADER_H // 2), bold=True, anchor="midleft")
    pygame.draw.line(win, (62, 60, 57), (x0, HEADER_H), (x0 + PANEL_WIDTH, HEADER_H), 1)

    num_w, col_w = NUM_W, COL_W
    full_rows = (len(moves) + 1) // 2
    total_rows = full_rows + (1 if result else 0)

    for r in range(ROWS_VISIBLE):
        idx = scroll + r
        if idx >= total_rows:
            break
        y = HEADER_H + 6 + r * ROW_H
        if idx % 2 == 1:
            pygame.draw.rect(win, ROW_ALT, (x0, y, PANEL_WIDTH, ROW_H))
        if idx >= full_rows:                                  # the result line under the last move
            draw_text(win, result, 20, (235, 235, 235), (x0 + PANEL_WIDTH // 2, y + ROW_H // 2), bold=True, anchor="center")
            continue
        draw_text(win, f"{idx + 1}.", 18, (150, 150, 150), (x0 + num_w - 8, y + ROW_H // 2), anchor="midright")
        for c in (0, 1):
            ply = idx * 2 + c
            if ply >= len(moves):
                break
            cell = pygame.Rect(x0 + num_w + c * col_w, y + 2, col_w - 4, ROW_H - 4)
            if ply == current - 1:                            # the move leading to the position on the board
                pygame.draw.rect(win, LAST_MOVE_BG, cell, border_radius=4)
            draw_text(win, moves[ply], 20, (240, 240, 240), (cell.x + 8, cell.centery), bold=True, anchor="midleft")

    pygame.draw.line(win, (62, 60, 57), (x0, HEIGHT - FOOTER_H), (x0 + PANEL_WIDTH, HEIGHT - FOOTER_H), 1)
    for name, rect in panel_buttons().items():
        enabled = current > 0 if name in ("start", "back") else current < len(moves)
        _draw_nav_button(win, name, rect, enabled)

    if total_rows > ROWS_VISIBLE:                             # scrollbar
        track_h = ROWS_VISIBLE * ROW_H
        bar_h = max(24, track_h * ROWS_VISIBLE // total_rows)
        max_scroll = total_rows - ROWS_VISIBLE
        bar_y = HEADER_H + 6 + (track_h - bar_h) * scroll // max(1, max_scroll)
        pygame.draw.rect(win, (100, 98, 94), (x0 + PANEL_WIDTH - 7, bar_y, 4, bar_h), border_radius=2)

def draw_status(win, text, hint=None):
    """Draw the game status (check, checkmate, draws) on a light box in the middle of the board"""
    if not text:
        return
    lines = [(text, 34, (0, 0, 0))]
    if hint:
        lines.append((hint, 24, (60, 60, 60)))
    sizes = [text_size(t, s, font=None) for t, s, _ in lines]
    width = max(w for w, _ in sizes) + 40
    height = sum(h for _, h in sizes) + 24 + 6 * (len(lines) - 1)
    box = pygame.Surface((width, height), pygame.SRCALPHA)
    box.fill((255, 255, 255, 225))
    pygame.draw.rect(box, (90, 90, 90), box.get_rect(), 2)
    box_rect = box.get_rect(center=(WIDTH // 2, HEIGHT // 2))
    win.blit(box, box_rect)
    y = box_rect.y + 12
    for (t, s, color), (_, h) in zip(lines, sizes):
        draw_text(win, t, s, color, (box_rect.centerx, y), anchor="midtop", font=None)
        y += h + 6

def draw_highlights(win, selected_square, valid_moves, square_size, flipped=False):
    """Draw square highlights for selected piece and valid moves"""
    if selected_square is not None:
        # Create highlight surfaces
        highlight_surf = pygame.Surface((square_size, square_size), pygame.SRCALPHA)
        highlight_surf.fill((255, 255, 0, 120))
        
        valid_move_surf = pygame.Surface((square_size, square_size), pygame.SRCALPHA)
        valid_move_surf.fill((0, 255, 0, 100))
        
        # Draw selected square
        row = 7 - chess.square_rank(selected_square) if not flipped else chess.square_rank(selected_square)
        col = chess.square_file(selected_square) if not flipped else 7 - chess.square_file(selected_square)
        win.blit(highlight_surf, (col * square_size, row * square_size))
        
        # Draw valid move squares
        for move in valid_moves:
            row = 7 - chess.square_rank(move.to_square) if not flipped else chess.square_rank(move.to_square)
            col = chess.square_file(move.to_square) if not flipped else 7 - chess.square_file(move.to_square)
            win.blit(valid_move_surf, (col * square_size, row * square_size))