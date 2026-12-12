"""Menus of the game, controlled with the keyboard or the first gamepad.

The keyboard selects with the up and down keys, changes values with the left and right keys, goes
forward with Enter and back with Backspace. The first gamepad does the same with the D-pad, A and B,
by their position on an XBOX controller, e.g., cross and circle on a PlayStation controller. Hints
at the bottom of the screen show the keys or the gamepad buttons, depending on which was used last.
"""

from __future__ import annotations

import functools
import logging

import pygame
import pygame._sdl2.controller as sdl_controller

logger = logging.getLogger(__name__)

KEYS = {
    pygame.K_UP: "up",
    pygame.K_DOWN: "down",
    pygame.K_LEFT: "left",
    pygame.K_RIGHT: "right",
    pygame.K_RETURN: "forward",
    pygame.K_KP_ENTER: "forward",
    pygame.K_BACKSPACE: "back",
    pygame.K_c: "camera",
    pygame.K_ESCAPE: "quit",
}
BUTTONS = {
    pygame.CONTROLLER_BUTTON_DPAD_UP: "up",
    pygame.CONTROLLER_BUTTON_DPAD_DOWN: "down",
    pygame.CONTROLLER_BUTTON_DPAD_LEFT: "left",
    pygame.CONTROLLER_BUTTON_DPAD_RIGHT: "right",
    pygame.CONTROLLER_BUTTON_A: "forward",
    pygame.CONTROLLER_BUTTON_B: "back",
    pygame.CONTROLLER_BUTTON_Y: "camera",
    pygame.CONTROLLER_BUTTON_START: "quit",
}
BACKGROUND = (18, 20, 26)
SELECTED = (255, 140, 0)
UNSELECTED = (150, 152, 160)
UNSAVED = (110, 190, 255)
KEYCAP = (70, 72, 80)
BUTTON_A = (90, 170, 60)
BUTTON_B = (210, 50, 40)
BUTTON_Y = (230, 180, 30)


class MenuInput:
    """Turn the events of the keyboard and the gamepads into actions.

    Menus take the actions of the keyboard and the first gamepad, see `action`. Screens on which
    each player uses their own device, e.g., a split screen, take the actions of every device, see
    `device_action`.
    """

    def __init__(self):
        """Open the connected gamepads."""
        sdl_controller.init()
        self.gamepads: dict[int, sdl_controller.Controller] = {}  # By instance id, first first
        for index in range(pygame.joystick.get_count()):
            self._open(index)
        self.device = "gamepad" if self.gamepads else "keyboard"  # The device whose hints to show

    @property
    def gamepad(self) -> sdl_controller.Controller | None:
        """The first connected gamepad, which controls the menus, or None."""
        return next(iter(self.gamepads.values()), None)

    def action(self, event: pygame.event.Event) -> str | None:
        """Return the action of the keyboard or the first gamepad, see KEYS and BUTTONS, or None."""
        result = self.device_action(event)
        if result is None or result[0] not in ("keyboard", next(iter(self.gamepads), None)):
            return None
        self.device = "keyboard" if result[0] == "keyboard" else "gamepad"
        return result[1]

    def device_action(self, event: pygame.event.Event) -> tuple[int | str, str] | None:
        """Return the device of an event and its action, or None for events without action.

        Devices are "keyboard" or the instance id of a gamepad. Keeps track of gamepads that come
        and go.
        """
        if event.type == pygame.KEYDOWN and event.key in KEYS:
            return "keyboard", KEYS[event.key]
        if event.type == pygame.CONTROLLERDEVICEADDED:
            self._open(event.device_index)
        elif event.type == pygame.CONTROLLERDEVICEREMOVED and event.instance_id in self.gamepads:
            self.gamepads.pop(event.instance_id).quit()
        elif event.type == pygame.CONTROLLERBUTTONDOWN and event.button in BUTTONS:
            if event.instance_id in self.gamepads:
                return event.instance_id, BUTTONS[event.button]
        return None

    def _open(self, index: int):
        """Open the gamepad with the given index, unless it is open already."""
        joystick = pygame.joystick.Joystick(index)
        if joystick.get_instance_id() in self.gamepads:
            return
        if not sdl_controller.is_controller(index):
            logger.warning(f"SDL does not know the layout of gamepad {joystick.get_name()}")
            return
        self.gamepads[joystick.get_instance_id()] = sdl_controller.Controller(index)


@functools.cache
def font(size: int) -> pygame.font.Font:
    """Return pygame's default font in the given size in pixels."""
    return pygame.font.Font(None, size)


def draw_title(screen: pygame.Surface, title: str):
    """Draw a title at the top of the screen."""
    text = font(screen.get_height() // 7).render(title, True, "white")
    screen.blit(text, text.get_rect(midtop=(screen.get_width() // 2, screen.get_height() // 10)))


def draw_subtitle(screen: pygame.Surface, subtitle: str):
    """Draw a subtitle below the title."""
    text = font(screen.get_height() // 18).render(subtitle, True, UNSELECTED)
    screen.blit(text, text.get_rect(midtop=(screen.get_width() // 2, screen.get_height() // 4)))


def draw_menu(screen: pygame.Surface, items: list[str], selected: int):
    """Draw the menu items centered on the screen, with the selected one highlighted."""
    item_font = font(screen.get_height() // 13)
    spacing = item_font.get_linesize() * 1.4
    top = screen.get_height() * 0.55 - spacing * (len(items) - 1) / 2
    for i, item in enumerate(items):
        color = SELECTED if i == selected else UNSELECTED
        text = item_font.render(f"> {item} <" if i == selected else item, True, color)
        screen.blit(text, text.get_rect(center=(screen.get_width() // 2, top + i * spacing)))


def draw_options(
    screen: pygame.Surface, options: list[tuple[str, str]], selected: int, unsaved: list[bool]
):
    """Draw options as their name and value, highlighting the selected one and unsaved values."""
    option_font = font(screen.get_height() // 15)
    spacing = option_font.get_linesize() * 1.4
    top = screen.get_height() * 0.55 - spacing * (len(options) - 1) / 2
    center = screen.get_width() // 2
    for i, (name, value) in enumerate(options):
        color = SELECTED if i == selected else UNSELECTED
        y = top + i * spacing
        text = option_font.render(name, True, color)
        screen.blit(text, text.get_rect(midright=(center - option_font.size("  ")[0], y)))
        text = option_font.render(value, True, UNSAVED if unsaved[i] else color)
        screen.blit(text, text.get_rect(midleft=(center + option_font.size("  ")[0], y)))


def draw_lines(screen: pygame.Surface, lines: list[str], highlight: int | None = None):
    """Draw lines of text centered on the screen, with the line at index highlight highlighted."""
    line_font = font(screen.get_height() // 20)
    spacing = line_font.get_linesize() * 1.3
    top = screen.get_height() * 0.55 - spacing * (len(lines) - 1) / 2
    for i, line in enumerate(lines):
        text = line_font.render(line, True, SELECTED if i == highlight else "white")
        screen.blit(text, text.get_rect(center=(screen.get_width() // 2, top + i * spacing)))


def draw_hints(screen: pygame.Surface, hints: list[tuple[str, str]], device: str):
    """Draw what to press at the bottom of the screen, for the keyboard or the gamepad.

    Hints that do not fit next to each other go into more rows.

    Args:
        screen: The screen to draw on.
        hints: The actions with what they do, e.g., ("back", "Back"). See `_hint` for the
            actions.
        device: "keyboard" or "gamepad".
    """
    size = max(screen.get_height() // 22, 12)
    surfaces = [_hint(action, label, device, size) for action, label in hints]
    gap = 2 * size
    rows = [[]]
    for surface in surfaces:
        width = sum(s.get_width() + gap for s in rows[-1]) + surface.get_width()
        if rows[-1] and width > 0.95 * screen.get_width():
            rows.append([])
        rows[-1].append(surface)
    for i, row in enumerate(rows):
        x = (screen.get_width() - sum(s.get_width() for s in row) - gap * (len(row) - 1)) // 2
        y = screen.get_height() - 2 * size * (len(rows) - i)
        for surface in row:
            screen.blit(surface, surface.get_rect(midleft=(x, y)))
            x += surface.get_width() + gap


def _hint(action: str, label: str, device: str, size: int) -> pygame.Surface:
    """Draw the keys or buttons of an action followed by what it does."""
    glyphs = {
        ("keyboard", "select"): [_arrow_key(size, "up"), _arrow_key(size, "down")],
        ("keyboard", "change"): [_arrow_key(size, "left"), _arrow_key(size, "right")],
        ("keyboard", "forward"): [_key("Enter", size)],
        ("keyboard", "back"): [_key("Backspace", size)],
        ("keyboard", "cancel"): [_key("Esc", size)],
        ("keyboard", "quit"): [_key("Esc", size)],
        ("keyboard", "camera"): [_key("C", size)],
        ("keyboard", "reset"): [_key("R", size)],
        ("keyboard", "thrust"): [_key("W", size), _key("S", size)],
        ("keyboard", "yaw"): [_key("A", size), _key("D", size)],
        ("keyboard", "tilt"): [_arrow_key(size, d) for d in ("up", "down", "left", "right")],
        ("gamepad", "select"): [_dpad(size, vertical=True)],
        ("gamepad", "change"): [_dpad(size, vertical=False)],
        ("gamepad", "forward"): [_button("A", BUTTON_A, size)],
        ("gamepad", "back"): [_button("B", BUTTON_B, size)],
        ("gamepad", "quit"): [_key("Start", size)],
        ("gamepad", "camera"): [_button("Y", BUTTON_Y, size)],
        ("gamepad", "reset"): [_button("A", BUTTON_A, size)],
        ("gamepad", "thrust"): [_key("LT", size), _key("RT", size)],
        ("gamepad", "yaw"): [_key("Left stick", size)],
        ("gamepad", "tilt"): [_key("Right stick", size)],
    }[(device, action)]
    glyphs.append(font(size).render(label, True, "white"))
    pad = size // 3
    width = sum(g.get_width() for g in glyphs) + pad * (len(glyphs) - 1)
    surface = pygame.Surface((width, max(g.get_height() for g in glyphs)), pygame.SRCALPHA)
    x = 0
    for glyph in glyphs:
        surface.blit(glyph, glyph.get_rect(midleft=(x, surface.get_height() // 2)))
        x += glyph.get_width() + pad
    return surface


def _key(label: str, size: int) -> pygame.Surface:
    text = font(size).render(label, True, "white")
    return _keycap(text.get_width() + size // 2, size, text)


def _arrow_key(size: int, direction: str) -> pygame.Surface:
    arrow = pygame.Surface((size // 2, size // 2), pygame.SRCALPHA)
    w = arrow.get_width()
    corners = {
        "up": [(w / 2, 0), (w, w), (0, w)],
        "down": [(0, 0), (w, 0), (w / 2, w)],
        "left": [(0, w / 2), (w, 0), (w, w)],
        "right": [(0, 0), (w, w / 2), (0, w)],
    }[direction]
    pygame.draw.polygon(arrow, "white", corners)
    return _keycap(int(size * 1.2), size, arrow)


def _keycap(width: int, height: int, content: pygame.Surface) -> pygame.Surface:
    cap = pygame.Surface((width, int(height * 1.2)), pygame.SRCALPHA)
    pygame.draw.rect(cap, KEYCAP, cap.get_rect(), border_radius=height // 5)
    pygame.draw.rect(cap, "white", cap.get_rect(), 2, border_radius=height // 5)
    cap.blit(content, content.get_rect(center=cap.get_rect().center))
    return cap


def _button(label: str, color: tuple[int, int, int], size: int) -> pygame.Surface:
    button = pygame.Surface((int(size * 1.2), int(size * 1.2)), pygame.SRCALPHA)
    center = button.get_rect().center
    pygame.draw.circle(button, color, center, button.get_width() // 2)
    text = font(size).render(label, True, "white")
    button.blit(text, text.get_rect(center=center))
    return button


def _dpad(size: int, vertical: bool) -> pygame.Surface:
    """Draw a D-pad with its vertical or horizontal arms highlighted."""
    side = int(size * 1.4)
    arm = side // 3
    dpad = pygame.Surface((side, side), pygame.SRCALPHA)
    horizontal, upright = (0, arm, side, arm), (arm, 0, arm, side)
    dim, lit = (horizontal, upright) if vertical else (upright, horizontal)
    pygame.draw.rect(dpad, UNSELECTED, dim, border_radius=3)
    pygame.draw.rect(dpad, "white", lit, border_radius=3)
    return dpad
