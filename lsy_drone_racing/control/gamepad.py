"""Read gamepads with the same layout for every gamepad model.

Gamepads number their axes and buttons differently, e.g., a Nintendo Pro Controller has no trigger
axes and reports ZL/ZR as buttons. SDL knows the layout of most gamepads and maps them onto the
layout of an XBOX controller. Gamepads without an SDL mapping fall back to the XBOX layout. Stick
axes follow SDL's convention, i.e., up is negative. Buttons are named by their XBOX position, e.g.,
"y" is the top face button, which is the triangle on a PlayStation controller.
"""

from __future__ import annotations

import pygame
import pygame._sdl2.controller as sdl_controller

# Raw inputs of an XBOX controller as (kind, index, sign). Kind "a" is an axis, "b" a button
XBOX_LAYOUT = {
    "leftx": ("a", 0, 1.0),
    "lefty": ("a", 1, 1.0),
    "lefttrigger": ("a", 2, 1.0),
    "rightx": ("a", 3, 1.0),
    "righty": ("a", 4, 1.0),
    "righttrigger": ("a", 5, 1.0),
    "a": ("b", 0, 1.0),
    "b": ("b", 1, 1.0),
    "x": ("b", 2, 1.0),
    "y": ("b", 3, 1.0),
}


def load_layout(index: int) -> dict[str, tuple[str, int, float]]:
    """Find the raw axis or button of each input of the gamepad with the given index.

    Args:
        index: The index of the gamepad in pygame.

    Returns:
        The kind ("a" for axis, "b" for button), raw index and sign of each input in XBOX_LAYOUT.
    """
    layout = dict(XBOX_LAYOUT)
    pygame.init()
    sdl_controller.init()
    if not sdl_controller.is_controller(index):
        return layout
    mapping = sdl_controller.Controller(index).get_mapping()
    for name in layout:
        source = mapping.get(name, "").lstrip("+-")
        sign = -1.0 if source.endswith("~") else 1.0  # "~" marks an inverted axis
        source = source.rstrip("~")
        if len(source) > 1 and source[0] in "ab" and source[1:].isdigit():
            layout[name] = (source[0], int(source[1:]), sign)
    return layout


class Gamepad:
    """A gamepad whose inputs are read by their XBOX names."""

    def __init__(self, index: int):
        """Open the gamepad with the given index in pygame."""
        pygame.init()
        pygame.joystick.init()
        self.joystick = pygame.joystick.Joystick(index)
        self.joystick.init()
        self.layout = load_layout(index)

    def read(self, name: str) -> float:
        """Read an input in [-1, 1]. Buttons read -1 when released and 1 when pressed."""
        kind, index, sign = self.layout[name]
        if kind == "b":
            return 1.0 if self.joystick.get_button(index) else -1.0
        return sign * self.joystick.get_axis(index)
