"""Drone racing game for one or more players with gamepads.

Run as:

    $ pixi run -e gamepad python scripts/game.py

The menus work with the keyboard or the first gamepad, see `lsy_drone_racing.game.menu`. If OpenGL
does not render on an NVIDIA GPU, the game warns that it may run slowly before the main menu.
"""

from __future__ import annotations

import logging
import os

# Gamepad buttons go by their position on an XBOX controller, also on Nintendo controllers, whose
# A and B are swapped
os.environ.setdefault("SDL_GAMECONTROLLER_USE_BUTTON_LABELS", "0")

import mujoco
import pygame
from OpenGL import GL  # After mujoco, which picks the OpenGL platform

from lsy_drone_racing.game.menu import (
    BACKGROUND,
    MenuInput,
    draw_hints,
    draw_lines,
    draw_menu,
    draw_title,
)

logger = logging.getLogger(__name__)

WINDOW_SIZE = (1280, 720)
FPS = 30
MAIN_MENU = ["Single player", "Multiplayer", "Leaderboard", "Settings", "Quit"]


def main():
    """Warn without an NVIDIA GPU, then show the main menu until the players quit."""
    vendor, renderer = opengl_gpu()
    logger.info(f"OpenGL renders on {renderer} ({vendor})")
    pygame.init()
    pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
    pygame.display.set_caption("Drone Racing")
    try:
        menu_input = MenuInput()
        if "NVIDIA" not in vendor.upper():
            lines = [f"The game renders on {renderer},", "so it may run slowly."]
            hints = [("forward", "Continue"), ("back", "Quit")]
            if message_screen(menu_input, "No NVIDIA GPU", lines, hints) != "forward":
                return
        main_menu(menu_input)
    finally:
        pygame.quit()


def main_menu(menu_input: MenuInput):
    """Show the main menu until the players quit or close the window."""
    selected = 0
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            action = menu_input.action(event)
            if action in ("up", "down"):
                selected = (selected + (1 if action == "down" else -1)) % len(MAIN_MENU)
            elif action == "forward" and MAIN_MENU[selected] == "Quit":
                return
            elif action == "forward":
                hints = [("back", "Back")]
                if message_screen(menu_input, MAIN_MENU[selected], ["Coming soon"], hints) is None:
                    return
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, "Drone Racing")
        draw_menu(screen, MAIN_MENU, selected)
        draw_hints(screen, [("select", "Select"), ("forward", "OK")], menu_input.device)
        pygame.display.flip()
        clock.tick(FPS)


def opengl_gpu() -> tuple[str, str]:
    """Return the vendor and the name of the GPU that MuJoCo renders with."""
    context = mujoco.GLContext(1, 1)
    try:
        context.make_current()
        return GL.glGetString(GL.GL_VENDOR).decode(), GL.glGetString(GL.GL_RENDERER).decode()
    finally:
        context.free()


def message_screen(
    menu_input: MenuInput, title: str, lines: list[str], hints: list[tuple[str, str]]
) -> str | None:
    """Show a message until the player presses one of the hinted actions.

    Args:
        menu_input: The input of the menus.
        title: The title of the screen.
        lines: The lines of the message.
        hints: The actions that end the message, "forward" or "back", with what they do.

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
        draw_lines(screen, lines)
        draw_hints(screen, hints, menu_input.device)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    logging.basicConfig()
    logger.setLevel(logging.INFO)
    main()
