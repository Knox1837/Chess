"""
Menu functions
"""
import pygame
from utils.config import *
from ui.display import draw_text, present

def show_menu(win, clock):
    """Show main menu"""
    menu_items = [
        "1. Play Chess (Human vs Human)",
        "2. Play vs AI",
        "3. Play vs Stockfish",
        "4. Chess960 (Fischer Random)",
        "5. Custom Game",
        "6. Estimate AI Elo",
        "7. Exit"
    ]
    # Key -> value returned to MenuController.run() (the number shown in front of each entry)
    key_to_choice = {
        pygame.K_1: 1,
        pygame.K_2: 2,
        pygame.K_3: 3,
        pygame.K_4: 4,
        pygame.K_5: 5,
        pygame.K_6: 6,
        pygame.K_7: 7,
        pygame.K_ESCAPE: 7,
    }
    
    while True:
        win.fill((50, 50, 50))
        
        # Draw title
        draw_text(win, "CHESS AI SYSTEM", 48, (255, 255, 255), (win.get_width() // 2, 50), anchor="midtop", font=None)

        # Draw menu items
        for i, item in enumerate(menu_items):
            draw_text(win, item, 34, (200, 200, 200), (100, 150 + i * 55), font=None)

        # Draw instructions
        instructions = [
            "During game: A=toggle AI, S=switch sides, R=reset, Z=undo, ESC=menu"
        ]
        for i, inst in enumerate(instructions):
            draw_text(win, inst, 24, (150, 150, 150), (win.get_width() // 2, HEIGHT - 40 + i * 30), anchor="midtop", font=None)

        present()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return 7
            
            if event.type == pygame.KEYDOWN and event.key in key_to_choice:
                return key_to_choice[event.key]
        
        clock.tick(60)