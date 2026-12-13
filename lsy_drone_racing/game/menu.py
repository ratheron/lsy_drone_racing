"""Menus of the game, controlled with the keyboard or the first gamepad.

The keyboard selects with the up and down keys, changes values with the left and right keys, goes
forward with Enter and back with Backspace. The first gamepad does the same with the D-pad, A and B,
by their position on an XBOX controller, e.g., cross and circle on a PlayStation controller. Hints
at the bottom of the screen show the keys or the gamepad buttons, depending on which was used last.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import TYPE_CHECKING

import pygame
import pygame._sdl2.controller as sdl_controller

from lsy_drone_racing.game.settings import MAX_NAME_LENGTH, save_settings, settings_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from lsy_drone_racing.game.settings import Settings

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


def menu_screen(
    menu_input: MenuInput,
    settings: Settings,
    title: str,
    items: list[str],
    selected: int,
    hints: list[tuple[str, str]],
    subtitle: str = "",
) -> tuple[str | None, int]:
    """Show a menu until the player goes forward or back.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
        title: The title of the menu.
        items: The menu items.
        selected: The item selected at first.
        hints: What the actions do. Back only works if it is in the hints.
        subtitle: A line below the title.

    Returns:
        The action "forward" or "back", or None if the window was closed, and the selected item.
    """
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None, selected
            action = menu_input.action(event)
            if action in ("up", "down"):
                selected = (selected + (1 if action == "down" else -1)) % len(items)
            elif action in [a for a, _ in hints]:
                return action, selected
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, title)
        draw_subtitle(screen, subtitle)
        draw_menu(screen, items, selected)
        draw_hints(screen, hints, menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


def choice_screen(
    menu_input: MenuInput,
    settings: Settings,
    title: str,
    options: Callable[[list[int]], list[tuple[str, list[str]]]],
    chosen: list[int],
) -> tuple[str | None, list[int]]:
    """Let the player choose options until they go forward or back.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
        title: The title of the screen.
        options: Returns the name and the possible values of each option for the chosen values,
            e.g., fewer bots for more players. Chosen values beyond the possible ones move back.
        chosen: The index of the current value of each option.

    Returns:
        The action "forward" or "back", or None if the window was closed, and the index of the
        chosen value of each option.
    """
    chosen = chosen.copy()
    selected = 0
    hints = [("select", "Select"), ("change", "Change"), ("forward", "Continue"), ("back", "Back")]
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None, chosen
            action = menu_input.action(event)
            if action in ("up", "down"):
                selected = (selected + (1 if action == "down" else -1)) % len(chosen)
            elif action in ("left", "right"):
                chosen[selected] += 1 if action == "right" else -1
            elif action in ("forward", "back"):
                return action, chosen
            counts = [len(values) for _, values in options(chosen)]
            chosen = [min(max(c, 0), n - 1) for c, n in zip(chosen, counts)]
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, title)
        rows = [(name, values[c]) for (name, values), c in zip(options(chosen), chosen)]
        rows[selected] = (rows[selected][0], f"< {rows[selected][1]} >")
        draw_options(screen, rows, selected, [False] * len(rows))
        draw_hints(screen, hints, menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


def options_screen(
    menu_input: MenuInput,
    settings: Settings,
    title: str,
    options: list[tuple[str, list[str] | None, int | str]],
    apply: Callable[[list[int | str]], None],
) -> bool:
    """Let the player change options, and apply and save them when they confirm.

    Going back drops the changes that the player did not confirm.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
        title: The title of the screen.
        options: The name, the possible values and the index of the current value of each option.
            Text options have None as values and their text as current value. The player types
            them on the keyboard.
        apply: Applies the chosen value index, or text, of each option to the settings.

    Returns:
        False if the window was closed, True otherwise.
    """
    saved = [value for _, _, value in options]
    chosen = saved.copy()
    selected = 0
    clock = pygame.time.Clock()
    while True:
        values = options[selected][1]
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            action = menu_input.action(event)
            if action in ("up", "down"):
                selected = (selected + (1 if action == "down" else -1)) % len(options)
                values = options[selected][1]
            elif action in ("left", "right") and values is not None:
                step = 1 if action == "right" else -1
                chosen[selected] = min(max(chosen[selected] + step, 0), len(values) - 1)
            elif action == "forward" and values is None:
                text = text_screen(menu_input, settings, options[selected][0], chosen[selected])
                if text is None:
                    return False
                chosen[selected] = text
            if action == "forward" and chosen != saved:
                apply(chosen)
                save_settings(settings, settings_path())
                saved = chosen.copy()
            elif action == "back":
                return True
        unsaved = [c != s for c, s in zip(chosen, saved)]
        hints = [("select", "Select")]
        hints += [("forward", "Edit")] if values is None else [("change", "Change")]
        hints += [("forward", "Save")] if any(unsaved) else []
        hints += [("back", "Back")]
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, title)
        rows = [(name, c if v is None else v[c]) for (name, v, _), c in zip(options, chosen)]
        if values is not None:  # Arrows show that left and right change the value
            rows[selected] = (rows[selected][0], f"< {rows[selected][1]} >")
        draw_options(screen, rows, selected, unsaved)
        draw_hints(screen, hints, menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


def text_screen(menu_input: MenuInput, settings: Settings, title: str, text: str) -> str | None:
    """Let the player type a text on the keyboard, e.g., their name.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
        title: The title of the screen.
        text: The text so far. Escape keeps it.

    Returns:
        The typed text, which is not empty, or None if the window was closed.
    """
    typed = text
    clock = pygame.time.Clock()
    pygame.key.start_text_input()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                menu_input.action(event)  # Keeps track of gamepads that come and go
                if event.type == pygame.TEXTINPUT:
                    typed = (typed + event.text)[:MAX_NAME_LENGTH]
                elif event.type != pygame.KEYDOWN:
                    continue
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and typed.strip():
                    return typed.strip()
                elif event.key == pygame.K_BACKSPACE:
                    typed = typed[:-1]
                elif event.key == pygame.K_ESCAPE and text:
                    return text
            screen = pygame.display.get_surface()
            screen.fill(BACKGROUND)
            draw_title(screen, title)
            cursor = "_" if int(time.perf_counter() * 2) % 2 else " "
            draw_lines(screen, [typed + cursor])
            hints = [("forward", "Save"), ("back", "Delete")] + (
                [("cancel", "Cancel")] if text else []
            )
            draw_hints(screen, hints, "keyboard")  # Typing needs the keyboard
            pygame.display.flip()
            clock.tick(settings.framerate)
    finally:
        pygame.key.stop_text_input()


def message_screen(
    menu_input: MenuInput,
    settings: Settings,
    title: str,
    lines: list[str],
    hints: list[tuple[str, str]],
    colors: list[tuple[int, int, int] | str] | None = None,
) -> str | None:
    """Show a message until the player presses one of the hinted actions.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
        title: The title of the screen.
        lines: The lines of the message.
        hints: The actions that end the message, "forward" or "back", with what they do.
        colors: The color of each line, or None for white lines.

    Returns:
        The action that ended the message, or None if the window was closed.
    """
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            action = menu_input.action(event)
            if action in [a for a, _ in hints]:
                return action
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, title)
        draw_lines(screen, lines, colors=colors)
        draw_hints(screen, hints, menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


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


def draw_lines(
    screen: pygame.Surface,
    lines: list[str],
    highlight: int | None = None,
    colors: list[tuple[int, int, int] | str] | None = None,
):
    """Draw lines of text centered on the screen, with the line at index highlight highlighted.

    Lines are white unless colors gives the color of each line.
    """
    line_font = font(screen.get_height() // 20)
    spacing = line_font.get_linesize() * 1.3
    top = screen.get_height() * 0.55 - spacing * (len(lines) - 1) / 2
    colors = colors or ["white"] * len(lines)
    for i, (line, color) in enumerate(zip(lines, colors, strict=True)):
        text = line_font.render(line, True, SELECTED if i == highlight else color)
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
