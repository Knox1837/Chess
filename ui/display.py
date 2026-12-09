"""
Display layer: the game draws on a fixed-size canvas that is stretched (letterboxed) onto the resizable window.
Text is not drawn on the canvas but queued, and rendered at the window's real resolution in present(), so it stays sharp when the window is enlarged.
"""
import pygame

_canvas = None
_text_queue = []     # (font name, size, bold, text, color, logical top-left)
_fonts = {}
_layout = (1.0, 0, 0)  # scale, x offset, y offset of the canvas on the window

def init(size, flags=0):
    """Create the window and return the canvas (a plain Surface of the given logical size) that all drawing goes to"""
    global _canvas
    pygame.display.set_mode(size, flags)
    _canvas = pygame.Surface(size).convert()
    return _canvas

def _font(name, size, bold):
    key = (name, size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont(name, size, bold=bold)
    return _fonts[key]

def text_size(text, size, bold=False, font="arial"):
    """Size of the text in canvas pixels"""
    return _font(font, size, bold).size(text)

def draw_text(win, text, size, color, pos, bold=False, anchor="topleft", font="arial"):
    """Draw text with the given anchor (a pygame.Rect attribute name, e.g. "center") at pos. Returns its rect in canvas pixels."""
    rect = pygame.Rect((0, 0), text_size(text, size, bold, font))
    setattr(rect, anchor, pos)
    if win is _canvas:
        _text_queue.append((font, size, bold, text, color, rect.topleft))
    else:
        win.blit(_font(font, size, bold).render(text, True, color), rect)
    return rect

def present():
    """Show the canvas and the queued text on the window"""
    global _layout
    screen = pygame.display.get_surface()
    sw, sh = screen.get_size()
    cw, ch = _canvas.get_size()
    scale = min(sw / cw, sh / ch)
    dw, dh = round(cw * scale), round(ch * scale)
    dx, dy = (sw - dw) // 2, (sh - dh) // 2
    _layout = (scale, dx, dy)

    screen.fill((0, 0, 0))
    if (dw, dh) == (cw, ch):
        screen.blit(_canvas, (dx, dy))
    else:
        screen.blit(pygame.transform.smoothscale(_canvas, (dw, dh)), (dx, dy))
    for font, size, bold, text, color, (x, y) in _text_queue:
        surf = _font(font, max(1, round(size * scale)), bold).render(text, True, color)
        screen.blit(surf, (dx + round(x * scale), dy + round(y * scale)))
    _text_queue.clear()
    pygame.display.flip()

def to_canvas(pos):
    """Convert a window position to canvas coordinates"""
    scale, dx, dy = _layout
    return int((pos[0] - dx) / scale), int((pos[1] - dy) / scale)

def install_mouse_mapping():
    """Make mouse events report canvas coordinates, so the rest of the game doesn't need to know about the window size"""
    original_get = pygame.event.get

    def get(*args, **kwargs):
        events = original_get(*args, **kwargs)
        for event in events:
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                event.pos = to_canvas(event.pos)
        return events

    pygame.event.get = get
