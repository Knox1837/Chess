"""
Main entry point for Chess AI System
"""
import os
import sys
import pygame
import argparse
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import local modules
from utils.config import *
from ui import display
from controllers.menu_controller import MenuController
from controllers.game_controller import GameController

def install_fullscreen_hotkey():
    """Make F11 toggle fullscreen from any screen (menu or game)."""
    original_get = pygame.event.get

    def get(*args, **kwargs):
        events = original_get(*args, **kwargs)
        for event in events:
            if event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                try:
                    pygame.display.toggle_fullscreen()
                except pygame.error as e:
                    print(f"Could not toggle fullscreen: {e}")
        return events

    pygame.event.get = get

def maximize_window():
    """Maximize the game window (best effort; returns True on success)."""
    try:
        from pygame._sdl2.video import Window
        Window.from_display_module().maximize()
        return True
    except Exception:
        pass
    if sys.platform == "win32":                      # fallback: plain Win32 call
        try:
            import ctypes
            hwnd = pygame.display.get_wm_info()["window"]
            ctypes.windll.user32.ShowWindow(hwnd, 3)  # 3 = SW_MAXIMIZE
            return True
        except Exception:
            pass
    return False

def main():
    """Main program entry point"""
    if sys.platform == "win32":                      # without this Windows stretches the window on scaled displays, which blurs everything
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

    # Setup pygame
    pygame.init()
    # The game draws on a fixed-size canvas (the 600x600 board plus the move-list panel) that is stretched to the resizable window; text is drawn at the window's real resolution to stay sharp (see ui/display.py).
    WIN = display.init((WIDTH + PANEL_WIDTH, HEIGHT), pygame.RESIZABLE)
    display.install_mouse_mapping()
    install_fullscreen_hotkey()
    pygame.display.set_caption("Chess AI")
    CLOCK = pygame.time.Clock()
    
    # Check command line arguments
    parser = argparse.ArgumentParser(description='Chess AI System')
    parser.add_argument('--play', action='store_true', help='Play immediately')
    parser.add_argument('--fen', help='Start from this position (with --play)')
    parser.add_argument('--windowed', action='store_true', help='Start in a normal window instead of maximized')
    
    args = parser.parse_args()

    if not args.windowed and not maximize_window():
        print("Note: could not maximize the window automatically; use the maximize button or F11.")
    
    if args.play:
        # Play immediately
        play_immediately(WIN, CLOCK, args.fen)
    else:
        # Show menu
        show_menu_interface(WIN, CLOCK)

def play_immediately(win, clock, fen=None):
    """Handle --play command line argument"""
    menu_controller = MenuController(win, clock)
    menu_controller.quick_start(fen)

def show_menu_interface(win, clock):
    """Show the main menu interface"""
    menu_controller = MenuController(win, clock)
    menu_controller.run()

if __name__ == "__main__":
    main()