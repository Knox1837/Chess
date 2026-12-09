"""
Game Controller - handles the main game loop and events
"""
import pygame
import chess
import os
from ui.display import present

class GameController:
    """Controls the chess game loop and user input"""
    
    def __init__(self, win, clock, use_trained_ai=False, human_color=chess.WHITE, start_fen=None):
        from engine.game.chess_game import ChessGame
        
        self.win = win
        self.clock = clock
        
        # use_trained_ai now just selects the strong AI setting (skill level 4); no model file is needed
        self.game = ChessGame(strong_ai=use_trained_ai, human_color=human_color, start_fen=start_fen)
        
        # Enable AI if requested
        if use_trained_ai:
            self.game.ai_enabled = True
        
    def handle_events(self):
        """Process all pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            if self._handle_keydown(event) is False:      # ESC
                return False
            self._handle_mouse_events(event)
        
        return True
    
    def _handle_keydown(self, event):
        """Handle keyboard input"""
        if event.type == pygame.KEYDOWN:
            if self.game.movement.promotion_pending:        # any key closes the promotion picker; ESC only does that
                self.game.movement.cancel_promotion()
                if event.key == pygame.K_ESCAPE:
                    return True
            if event.key == pygame.K_ESCAPE:
                return False
            
            # AI controls
            elif event.key == pygame.K_a:
                self.game.ai_enabled = not self.game.ai_enabled
                status = "enabled" if self.game.ai_enabled else "disabled"
                print(f"AI {status}")
            
            elif event.key == pygame.K_s:
                self.game.switch_sides()
            
            # Review earlier positions: left/right = one move, up/home = start, down/end = back to the game
            elif event.key == pygame.K_LEFT:
                self.game.step_view(-1)
            elif event.key == pygame.K_RIGHT:
                self.game.step_view(1)
            elif event.key in (pygame.K_UP, pygame.K_HOME):
                self.game.set_view(0)
            elif event.key in (pygame.K_DOWN, pygame.K_END):
                self.game.go_live()
            
            elif event.key == pygame.K_r:
                self.game.go_live()
                self.game.board.set_fen(self.game.start_fen)
                self.game.movement.selected_square = None
                self.game.movement.valid_moves = []
                print("Board reset")
            
            elif event.key == pygame.K_z:
                self.game.go_live()
                if self.game.board.move_stack:
                    self.game.board.pop()
                    self.game.movement.selected_square = None
                    self.game.movement.valid_moves = []
                    print("Undo move")
        
        return True
    
    def _handle_mouse_events(self, event):
        """Handle mouse events"""
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                self.game.handle_mouse_down(event.pos)
        
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.game.handle_mouse_up(event.pos)
                # Also handle as click
                self.game.handle_click(event.pos)
        
        elif event.type == pygame.MOUSEMOTION:
            self.game.handle_mouse_motion(event.pos)
        
        elif event.type == pygame.MOUSEWHEEL:
            self.game.handle_scroll(event.y)
    
    def update(self):
        """Update game state"""
        return self.game.update()
    
    def draw(self):
        """Draw everything to the screen"""
        self.win.fill((0, 0, 0))
        self.game.draw(self.win)
        present()
    
    def run(self):
        """Main game loop"""
        running = True
        while running:
            # Handle events
            running = self.handle_events()
            
            # Update game state
            self.update()
            
            # Draw everything
            self.draw()
            
            # Control frame rate
            self.clock.tick(60)
        
        # Stop the AI's background thinking and close its engine process
        self.game.ai.close()
        return True