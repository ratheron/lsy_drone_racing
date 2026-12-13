"""Settings menus of the game, which apply and save what the player changes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from lsy_drone_racing.game.menu import menu_screen, options_screen
from lsy_drone_racing.game.settings import (
    CAMERA_TILTS,
    CONTROL_FREQS,
    CONTROL_MODES,
    FRAMERATES,
    PARTICLES,
    SIM_FREQS,
    VOLUMES,
)

if TYPE_CHECKING:
    from lsy_drone_racing.game.menu import MenuInput
    from lsy_drone_racing.game.settings import Settings

SETTINGS_MENU = ["Gameplay", "Video", "Audio"]


def settings_menu(menu_input: MenuInput, settings: Settings) -> bool:
    """Show the settings menus until the player goes back.

    Returns:
        False if the window was closed, True otherwise.
    """
    selected = 0
    hints = [("select", "Select"), ("forward", "OK"), ("back", "Back")]
    while True:
        action, selected = menu_screen(
            menu_input, settings, "Settings", SETTINGS_MENU, selected, hints
        )
        if action != "forward":
            return action == "back"
        if SETTINGS_MENU[selected] == "Gameplay" and not gameplay_settings(menu_input, settings):
            return False
        if SETTINGS_MENU[selected] == "Video" and not video_settings(menu_input, settings):
            return False
        if SETTINGS_MENU[selected] == "Audio" and not audio_settings(menu_input, settings):
            return False


def gameplay_settings(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the player change and save the gameplay settings.

    Returns:
        False if the window was closed, True otherwise.
    """
    control_freqs = [f"{f} Hz" for f in CONTROL_FREQS]
    sim_freqs = [f"{f} Hz" for f in SIM_FREQS]
    options = [
        ("Player name", None, settings.player_name),
        ("Control frequency", control_freqs, CONTROL_FREQS.index(settings.control_freq)),
        ("Sim frequency", sim_freqs, SIM_FREQS.index(settings.sim_freq)),
        ("Camera tilt", list(CAMERA_TILTS), list(CAMERA_TILTS).index(settings.camera_tilt)),
        ("Control mode", CONTROL_MODES, CONTROL_MODES.index(settings.control_mode)),
    ]

    def apply(chosen: list[int | str]):
        settings.player_name = chosen[0]
        settings.control_freq = CONTROL_FREQS[chosen[1]]
        settings.sim_freq = SIM_FREQS[chosen[2]]
        settings.camera_tilt = list(CAMERA_TILTS)[chosen[3]]
        settings.control_mode = CONTROL_MODES[chosen[4]]

    return options_screen(menu_input, settings, "Gameplay", options, apply)


def video_settings(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the player change, apply and save the video settings.

    Returns:
        False if the window was closed, True otherwise.
    """
    # The display's fullscreen modes, which also make good window sizes
    resolutions = sorted(set(pygame.display.list_modes()) | {settings.resolution}, reverse=True)
    sizes = [f"{w} x {h}" for w, h in resolutions]
    options = [
        ("Window", ["Windowed", "Fullscreen"], int(settings.fullscreen)),
        ("Resolution", sizes, resolutions.index(settings.resolution)),
        ("Framerate", [f"{f} fps" for f in FRAMERATES], FRAMERATES.index(settings.framerate)),
        ("Particles", PARTICLES, PARTICLES.index(settings.particles)),
    ]

    def apply(chosen: list[int]):
        settings.fullscreen = chosen[0] == 1
        settings.resolution = resolutions[chosen[1]]
        settings.framerate = FRAMERATES[chosen[2]]
        settings.particles = PARTICLES[chosen[3]]
        apply_video(settings)

    return options_screen(menu_input, settings, "Video", options, apply)


def audio_settings(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the player change and save the volumes.

    Returns:
        False if the window was closed, True otherwise.
    """
    percent = [f"{v} %" for v in VOLUMES]
    options = [
        ("Master", percent, VOLUMES.index(settings.master_volume)),
        ("Drones", percent, VOLUMES.index(settings.drone_volume)),
        ("Music", percent, VOLUMES.index(settings.music_volume)),
        ("Effects", percent, VOLUMES.index(settings.effects_volume)),
    ]

    def apply(chosen: list[int]):
        settings.master_volume = VOLUMES[chosen[0]]
        settings.drone_volume = VOLUMES[chosen[1]]
        settings.music_volume = VOLUMES[chosen[2]]
        settings.effects_volume = VOLUMES[chosen[3]]

    return options_screen(menu_input, settings, "Audio", options, apply)


def apply_video(settings: Settings):
    """Open the window, or change it, in the resolution and window mode of the settings."""
    flags = pygame.FULLSCREEN if settings.fullscreen else pygame.RESIZABLE
    pygame.display.set_mode(settings.resolution, flags)
