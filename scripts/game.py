"""Drone racing game for one or more players with gamepads.

Run as:

    $ pixi run -e gamepad python scripts/game.py

The menus work with the keyboard or the first gamepad, see `lsy_drone_racing.game.menu`. If OpenGL
does not render on an NVIDIA GPU, the game warns that it may run slowly before the main menu. The
settings are kept in a file, see `lsy_drone_racing.game.settings`.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import TYPE_CHECKING

# Gamepad buttons go by their position on an XBOX controller, also on Nintendo controllers, whose
# A and B are swapped
os.environ.setdefault("SDL_GAMECONTROLLER_USE_BUTTON_LABELS", "0")
# SDL would draw the window with OpenGL, which breaks once MuJoCo's renderer switches the OpenGL
# context, and leaves the window black. A software window does not use OpenGL
os.environ["SDL_FRAMEBUFFER_ACCELERATION"] = "0"

import mujoco
import numpy as np
import pygame
from crazyflow.dynamics import load_params
from OpenGL import GL  # After mujoco, which picks the OpenGL platform
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.game.env import TRACKS_DIR, GameEnv
from lsy_drone_racing.game.menu import (
    BACKGROUND,
    MenuInput,
    draw_hints,
    draw_lines,
    draw_menu,
    draw_options,
    draw_subtitle,
    draw_title,
    font,
)
from lsy_drone_racing.game.pilot import Pilot, reset_held
from lsy_drone_racing.game.settings import (
    CONTROL_FREQS,
    FRAMERATES,
    MAX_NAME_LENGTH,
    PARTICLES,
    SIM_FREQS,
    VOLUMES,
    Settings,
    load_settings,
    save_settings,
    settings_path,
)
from lsy_drone_racing.game.view import RaceView, draw_arrow
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

MAIN_MENU = ["Single player", "Multiplayer", "Leaderboard", "Settings", "Quit"]
TRACK = "figure8"
COUNTDOWN = 3  # s before the start
GO_TIME = 1.0  # s that "GO!" stays on screen
RESET_HOLD = 2.0  # s that the player holds A or R to reset the drone to the last gate
IDLE_THRUST = 0.9  # Share of the hover thrust before the start, which spins up the rotors
# Most physics steps between two frames. If drawing a frame takes longer than this many steps, the
# race slows down instead of skipping ever more steps
MAX_STEPS_PER_FRAME = 5
SETTINGS_MENU = ["Gameplay", "Video", "Audio"]


def main():
    """Warn without an NVIDIA GPU, then show the main menu until the players quit."""
    vendor, renderer = opengl_gpu()
    logger.info(f"OpenGL renders on {renderer} ({vendor})")
    settings = load_settings(settings_path())
    pygame.init()
    apply_video(settings)
    pygame.display.set_caption("Drone Racing")
    try:
        menu_input = MenuInput()
        if "NVIDIA" not in vendor.upper():
            lines = [f"The game renders on {renderer},", "so it may run slowly."]
            hints = [("forward", "Continue"), ("back", "Quit")]
            if message_screen(menu_input, settings, "No NVIDIA GPU", lines, hints) != "forward":
                return
        while not settings.player_name:  # First start
            name = text_screen(menu_input, settings, "Your name", "")
            if name is None:
                return
            settings.player_name = name
            save_settings(settings, settings_path())
        main_menu(menu_input, settings)
    finally:
        pygame.quit()


def main_menu(menu_input: MenuInput, settings: Settings):
    """Show the main menu until the players quit or close the window."""
    selected = 0
    hints = [("select", "Select"), ("forward", "OK")]
    while True:
        action, selected = menu_screen(
            menu_input, settings, "Drone Racing", MAIN_MENU, selected, hints
        )
        if action is None or MAIN_MENU[selected] == "Quit":
            return
        if MAIN_MENU[selected] == "Single player":
            if not time_trial(menu_input, settings):
                return
        elif MAIN_MENU[selected] == "Settings":
            if not settings_menu(menu_input, settings):
                return
        else:
            hints_back = [("back", "Back")]
            title = MAIN_MENU[selected]
            if message_screen(menu_input, settings, title, ["Coming soon"], hints_back) is None:
                return


def time_trial(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the player race the track alone against the clock until they go back to the menu.

    Returns:
        False if the window was closed, True otherwise.
    """
    screen = pygame.display.get_surface()
    screen.fill(BACKGROUND)
    draw_title(screen, "Loading")
    pygame.display.flip()
    track = load_config(TRACKS_DIR / f"{TRACK}.toml")
    env = GameEnv(track, 1, settings.control_freq, settings.sim_freq)
    view = RaceView(env)
    try:
        # Compile all functions of the race now, so it does not stall later
        env.reset()
        env.step(np.zeros((1, 4), dtype=np.float32))
        env.reset_to_gates(np.ones(1, dtype=bool))
        hints = [("select", "Select"), ("forward", "OK")]
        while True:
            status, race_time = race(menu_input, settings, env, view)
            if status != "finished":
                return status == "quit"
            title = format_time(race_time)
            action, selected = menu_screen(
                menu_input, settings, title, ["Retry", "Menu"], 0, hints, "Finished!"
            )
            if action is None:
                return False
            if selected == 1:
                return True
    finally:
        view.close()
        env.close()


def race(
    menu_input: MenuInput, settings: Settings, env: GameEnv, view: RaceView
) -> tuple[str, float]:
    """Fly one run of the time trial: count down, then race until the finish.

    The drone steps at the control frequency by the clock, independent of the framerate.

    Returns:
        "finished" and the race time in s, or "quit" or "closed" if the player quit or closed the
        window, and NaN.
    """
    freq = settings.control_freq
    params = load_params(env.sim.dynamics, env.sim.drone)
    hover_thrust = params["mass"] * 9.81
    pilot = Pilot(freq, hover_thrust, params["thrust_max"] * 4)
    obs, _ = env.reset()
    start_yaw = R.from_quat(np.asarray(obs["quat"][0])).as_euler("xyz")[2]
    pilot.reset(start_yaw)
    idle = np.array([[0.0, 0.0, start_yaw, IDLE_THRUST * hover_thrust]], dtype=np.float32)
    start_step = COUNTDOWN * freq
    n_gates = len(env.track.gates)
    n_laps = env.data.gate_sequence.shape[0] // n_gates
    chase, reset_step, step = False, None, 0
    clock = pygame.time.Clock()
    t_start = time.perf_counter()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "closed", math.nan
            action = menu_input.action(event)
            if action == "quit":
                return "quit", math.nan
            if action == "camera":
                chase = not chase
        n_steps = int((time.perf_counter() - t_start) * freq) - step
        if n_steps > MAX_STEPS_PER_FRAME:
            t_start += (n_steps - MAX_STEPS_PER_FRAME) / freq
            n_steps = MAX_STEPS_PER_FRAME
        for _ in range(n_steps):
            if step < start_step:
                action = idle
            else:
                action = pilot.command(menu_input.gamepad, np.asarray(obs["quat"][0]))[None]
            obs, _, terminated, _, _ = env.step(action)
            step += 1
            if terminated:
                return "finished", float(env.finish_times[0]) - COUNTDOWN
            if step <= start_step or not reset_held(menu_input.gamepad):
                reset_step = None
            elif reset_step is None:
                reset_step = step + round(RESET_HOLD * freq)
            elif step >= reset_step:
                obs = env.reset_to_gates(np.ones(1, dtype=bool))
                pilot.reset(R.from_quat(np.asarray(obs["quat"][0])).as_euler("xyz")[2])
                reset_step = None

        env.sync_render()
        n_passed = int(obs["n_gates_passed"][0])
        next_gate = int(env.data.gate_sequence[n_passed])
        screen = pygame.display.get_surface()
        size = screen.get_size()
        image = view.render(size, 0, chase, next_gate)
        screen.blit(pygame.image.frombuffer(image, size, "RGB"), (0, 0))
        if step >= start_step:  # Before the start, the hints are at the bottom
            gate_pos = env.sim.mj_data.xpos[view.gate_ids[next_gate]]
            draw_arrow(screen, np.asarray(obs["pos"][0]), np.asarray(obs["quat"][0]), gate_pos)
        hud_font = font(size[1] // 16)
        race_time = max(step - start_step, 0) / freq
        lap, gate = n_passed // n_gates + 1, n_passed % n_gates + 1
        status = hud_font.render(
            f"Lap {lap}/{n_laps}   Gate {gate}/{n_gates}", True, "white", "black"
        )
        screen.blit(status, (16, 16))
        clock_text = hud_font.render(format_time(race_time), True, "white", "black")
        screen.blit(clock_text, clock_text.get_rect(topright=(size[0] - 16, 16)))
        center = (size[0] // 2, size[1] // 2)
        if step < start_step:
            count = font(size[1] // 3).render(
                str(math.ceil((start_step - step) / freq)), True, "white"
            )
            screen.blit(count, count.get_rect(center=center))
            hints = [("thrust", "Thrust"), ("yaw", "Yaw"), ("tilt", "Roll and pitch")]
            hints += [("reset", "Hold to reset"), ("camera", "Camera"), ("quit", "Quit")]
            draw_hints(screen, hints, menu_input.device)
        elif race_time < GO_TIME:
            go = font(size[1] // 3).render("GO!", True, (90, 220, 90))
            screen.blit(go, go.get_rect(center=center))
        if reset_step is not None:
            seconds = (reset_step - step) / freq
            text = hud_font.render(f"Reset in {seconds:.1f}", True, (255, 140, 0), "black")
            screen.blit(text, text.get_rect(center=center))
        pygame.display.flip()
        clock.tick(settings.framerate)


def format_time(seconds: float) -> str:
    """Format a time in s as minutes, seconds and hundredths, e.g., 1:23.45."""
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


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
    ]

    def apply(chosen: list[int | str]):
        settings.player_name = chosen[0]
        settings.control_freq = CONTROL_FREQS[chosen[1]]
        settings.sim_freq = SIM_FREQS[chosen[2]]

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


def opengl_gpu() -> tuple[str, str]:
    """Return the vendor and the name of the GPU that MuJoCo renders with."""
    context = mujoco.GLContext(1, 1)
    try:
        context.make_current()
        return GL.glGetString(GL.GL_VENDOR).decode(), GL.glGetString(GL.GL_RENDERER).decode()
    finally:
        context.free()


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
) -> str | None:
    """Show a message until the player presses one of the hinted actions.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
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
        clock.tick(settings.framerate)


if __name__ == "__main__":
    logging.basicConfig()
    logger.setLevel(logging.INFO)
    main()
