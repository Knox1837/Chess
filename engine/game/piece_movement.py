"""
Piece movement and dragging logic
"""
import pygame
import chess
from utils.config import *
from ui.sounds import play_move_sound

PROMOTION_CHOICES = [chess.QUEEN, chess.KNIGHT, chess.ROOK, chess.BISHOP]


def piece_image_key(color, piece_type):
    """Key of a piece in the piece_images dict (same scheme as the dragged piece)"""
    c = 'w' if color == chess.WHITE else 'b'
    symbol = chess.piece_symbol(piece_type)
    if symbol == 'n':
        return f"N{c}"
    return f"{symbol.upper() if c == 'w' else symbol.lower()}{c}"


class ChessMovement:
    """Handles piece movement and dragging"""
    def __init__(self, board, square_size, width, height, flipped = False):
        self.board = board
        self.square_size = square_size
        self.width = width
        self.height = height
        self.board_flipped = flipped
        self.selected_square = None
        self.dragged_piece = None
        self.drag_pos = None
        self.valid_moves = []
        self.promotion = None            # (from_square, to_square, colour) while the promotion picker is open
        self._ignore_click = False       # the mouse-up that opened the picker must not also choose a piece
        self.mouse_pos = (0, 0)
    
    @property
    def promotion_pending(self):
        return self.promotion is not None

    def _try_move(self, to_square):
        """Play the selected piece to to_square. A pawn reaching the last rank opens the promotion picker instead.
        Returns 'moved', 'picker' or None (no legal move there)."""
        moves = [m for m in self.valid_moves if m.to_square == to_square]
        if not moves:
            return None
        if len(moves) > 1 and any(m.promotion for m in moves):
            self.promotion = (moves[0].from_square, to_square, self.board.turn)
            return 'picker'
        capture = self.board.is_capture(moves[0])
        self.board.push(moves[0])
        play_move_sound(capture)
        return 'moved'

    def promotion_boxes(self):
        """[(rect, piece_type)] for the picker: a column of four squares starting at the promotion square and
        running towards the middle of the board."""
        if self.promotion is None:
            return []
        _, to_square, _ = self.promotion
        file, rank = chess.square_file(to_square), chess.square_rank(to_square)
        col = 7 - file if self.board_flipped else file
        row = rank if self.board_flipped else 7 - rank
        step = 1 if row == 0 else -1
        sq = self.square_size
        return [(pygame.Rect(col * sq, (row + step * i) * sq, sq, sq), pt) for i, pt in enumerate(PROMOTION_CHOICES)]

    def cancel_promotion(self):
        self.promotion = None
        self._ignore_click = False
        self.selected_square = None
        self.valid_moves = []

    def _finish_promotion(self, piece_type):
        from_sq, to_sq, _ = self.promotion
        move = chess.Move(from_sq, to_sq, promotion=piece_type)
        if move in self.board.legal_moves:
            capture = self.board.is_capture(move)
            self.board.push(move)
            play_move_sound(capture)
        self.cancel_promotion()

    def draw_promotion_picker(self, win, piece_images):
        """Dim the board and show the four promotion pieces"""
        if self.promotion is None:
            return
        sq = self.square_size
        shade = pygame.Surface((8 * sq, 8 * sq), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 130))
        win.blit(shade, (0, 0))
        color = self.promotion[2]
        for rect, pt in self.promotion_boxes():
            hover = rect.collidepoint(self.mouse_pos)
            pygame.draw.rect(win, (255, 240, 170) if hover else (235, 235, 235), rect)
            pygame.draw.rect(win, (60, 60, 60), rect, 2)
            img = piece_images.get(piece_image_key(color, pt))
            if img is not None:
                win.blit(img, img.get_rect(center=rect.center))
    
    def get_square_from_mouse(self, pos):
        """Convert mouse position to chess square"""
        col = pos[0] // self.square_size
        row = pos[1] // self.square_size
        if 0 <= row < 8 and 0 <= col < 8:
            if self.board_flipped:
                return chess.square(7 - col, row)
            return chess.square(col, 7 - row)
        return None
    
    def handle_mouse_down(self, pos):
        """Handle mouse down event for dragging"""
        if self.promotion is not None:      # the picker is open: the click is handled on mouse-up
            return True
        square = self.get_square_from_mouse(pos)
        if square is not None:
            piece = self.board.piece_at(square)
            if piece and ((self.board.turn == chess.WHITE and piece.color == chess.WHITE) or
                         (self.board.turn == chess.BLACK and piece.color == chess.BLACK)):
                self.selected_square = square
                self.dragged_piece = piece
                self.drag_pos = pos
                self.valid_moves = [move for move in self.board.legal_moves 
                                  if move.from_square == square]
                return True
        return False
    
    def handle_mouse_up(self, pos):
        """Handle mouse up event (for dragging)"""
        if self.promotion is not None:
            return False
        if self.dragged_piece and self.selected_square is not None:
            to_square = self.get_square_from_mouse(pos)
            outcome = self._try_move(to_square) if to_square is not None else None
            if outcome == 'picker':
                self._ignore_click = True       # handle_click follows this mouse-up with the same position
            self.dragged_piece = None
            self.drag_pos = None
            self.selected_square = None
            self.valid_moves = []
        return False
    
    def handle_click(self, pos):
        """Handle click (alternative to drag)"""
        if self.promotion is not None:
            if self._ignore_click:
                self._ignore_click = False
                return True
            for rect, pt in self.promotion_boxes():
                if rect.collidepoint(pos):
                    self._finish_promotion(pt)
                    return True
            self.cancel_promotion()          # a click anywhere else cancels
            return True
        square = self.get_square_from_mouse(pos)
        if square is None:
            return False
        
        piece = self.board.piece_at(square)
        
        # If a square is already selected
        if self.selected_square is not None:
            # Clicking same square deselects
            if square == self.selected_square:
                self.selected_square = None
                self.valid_moves = []
                return True
            
            # Try to move to clicked square
            outcome = self._try_move(square)
            if outcome is not None:
                self.selected_square = None
                self.valid_moves = []
                return True
            
            # If clicked a different piece, select it
            if piece:
                self.selected_square = square
                self.valid_moves = [move for move in self.board.legal_moves 
                                  if move.from_square == square]
                return True
            
            # Clicked empty square - deselect
            self.selected_square = None
            self.valid_moves = []
            return False
        
        # No square selected yet - try to select a piece
        if piece and ((self.board.turn == chess.WHITE and piece.color == chess.WHITE) or
                     (self.board.turn == chess.BLACK and piece.color == chess.BLACK)):
            self.selected_square = square
            self.valid_moves = [move for move in self.board.legal_moves 
                              if move.from_square == square]
            return True
        
        return False
    
    def handle_mouse_motion(self, pos):
        """Update drag position"""
        self.mouse_pos = pos
        if self.dragged_piece:
            self.drag_pos = pos
    
    def handle_keydown(self, event):
        """Handle keyboard input"""
        if event.key == pygame.K_r:
            self.board.reset()
            self.selected_square = None
            self.valid_moves = []
            print("Board reset")
        elif event.key == pygame.K_z:
            if self.board.move_stack:
                self.board.pop()
                self.selected_square = None
                self.valid_moves = []
                print("Undo move")
    
    def draw_dragged_piece(self, win, piece_images):
        """Draw piece being dragged"""
        if self.dragged_piece and self.drag_pos:
            symbol = self.dragged_piece.symbol()
            color = 'w' if self.dragged_piece.color == chess.WHITE else 'b'
            if symbol.lower() == "n":
                key = f"N{color}"
            else:
                key = f"{symbol.upper() if color == 'w' else symbol.lower()}{color}"
            
            if key in piece_images:
                # Draw at mouse position
                x, y = self.drag_pos
                win.blit(piece_images[key], (x - self.square_size//2, y - self.square_size//2))