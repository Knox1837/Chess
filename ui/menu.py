"""
Menu functions
"""
import pygame
from utils.config import *

def show_menu(win, clock):
    """Show main menu"""
    menu_items = [
        "1. Play Chess (Human vs Human)",
        "2. Play vs AI",
        "3. Play vs Stockfish",
        "4. Estimate AI Elo",
        "5. Exit"
    ]
    # Key -> value returned to MenuController.run() (the number shown in front of each entry)
    key_to_choice = {
        pygame.K_1: 1,
        pygame.K_2: 2,
        pygame.K_3: 3,
        pygame.K_4: 4,
        pygame.K_5: 5,
        pygame.K_ESCAPE: 5,
    }
    
    while True:
        win.fill((50, 50, 50))
        
        # Draw title
        title_font = pygame.font.SysFont(None, 48)
        title = title_font.render("CHESS AI SYSTEM", True, (255, 255, 255))
        win.blit(title, (win.get_width()//2 - title.get_width()//2, 50))
        
        # Draw menu items
        font = pygame.font.SysFont(None, 34)
        for i, item in enumerate(menu_items):
            text = font.render(item, True, (200, 200, 200))
            win.blit(text, (100, 150 + i * 55))
        
        # Draw instructions
        inst_font = pygame.font.SysFont(None, 24)
        instructions = [
            "During game: A=toggle AI, S=switch sides, R=reset, Z=undo, ESC=menu"
        ]
        for i, inst in enumerate(instructions):
            text = inst_font.render(inst, True, (150, 150, 150))
            win.blit(text, (win.get_width()//2 - text.get_width()//2, HEIGHT - 40 + i * 30))
        
        pygame.display.flip()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return 5
            
            if event.type == pygame.KEYDOWN and event.key in key_to_choice:
                return key_to_choice[event.key]
        
        clock.tick(60)