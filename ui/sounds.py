"""Move and capture sounds loaded from assets/Sounds"""
import os
import pygame

_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "Sounds")
_sounds = {}
_failed = False


def _load(name):
    if pygame.mixer.get_init() is None:
        pygame.mixer.init()
    if name not in _sounds:
        _sounds[name] = pygame.mixer.Sound(os.path.join(_DIR, name))
    return _sounds[name]


def play_move_sound(capture=False):
    """Play the capture or move sound; silently does nothing if audio is unavailable"""
    global _failed
    if _failed:
        return
    try:
        _load("capture.mp3" if capture else "move.mp3").play()
    except Exception as e:
        print(f"Move sound unavailable: {e}")
        _failed = True
