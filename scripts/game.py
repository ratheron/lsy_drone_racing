"""Drone racing game for one or more players with gamepads.

Run as:

    $ pixi run -e gamepad python scripts/game.py

The menus work with the keyboard or the first gamepad, see `lsy_drone_racing.game.menu`. If OpenGL
does not render on an NVIDIA GPU, the game warns that it may run slowly before the main menu. The
settings are kept in a file, see `lsy_drone_racing.game.settings`.
"""

from __future__ import annotations

import dataclasses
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
    UNSELECTED,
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
from lsy_drone_racing.game.records import (
    Run,
    add_finish,
    best_times,
    ghost_path,
    load_run,
    save_run,
)
from lsy_drone_racing.game.settings import (
    CONTROL_FREQS,
    FRAMERATES,
    MAX_NAME_LENGTH,
    PARTICLES,
    SIM_FREQS,
    VOLUMES,
    Settings,
    data_dir,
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
SPLIT_TIME = 2.0  # s that the time difference to the best run stays on screen after each gate
LEADERBOARD_SIZE = 10
MULTIPLAYER_MENU = ["Local", "LAN", "Online"]
MAX_PLAYERS = 4  # Local players, each with their own view
PLAYER_COLORS = {
    "Red": (230, 25, 75),
    "Green": (60, 180, 75),
    "Blue": (0, 130, 200),
    "Yellow": (255, 225, 25),
    "Orange": (245, 130, 48),
    "Purple": (145, 30, 180),
    "Cyan": (70, 240, 240),
    "Magenta": (240, 50, 230),
}
DRONES = ["Crazyflie 2.1 Brushless"]  # The sim has one drone model for all drones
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
        elif MAIN_MENU[selected] == "Multiplayer":
            if not multiplayer(menu_input, settings):
                return
        elif MAIN_MENU[selected] == "Leaderboard":
            if not leaderboard(menu_input, settings):
                return
        elif MAIN_MENU[selected] == "Settings":
            if not settings_menu(menu_input, settings):
                return
        else:
            hints_back = [("back", "Back")]
            title = MAIN_MENU[selected]
            if message_screen(menu_input, settings, title, ["Coming soon"], hints_back) is None:
                return


@dataclasses.dataclass
class Player:
    """A player of a race and the devices they fly with."""

    name: str
    color: tuple[int, int, int]
    gamepad: int | None  # Instance id of the player's gamepad
    keyboard: bool  # Whether the player flies with the keyboard


def multiplayer(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the players pick local, LAN or online multiplayer until they go back.

    Returns:
        False if the window was closed, True otherwise.
    """
    selected = 0
    hints = [("select", "Select"), ("forward", "OK"), ("back", "Back")]
    while True:
        action, selected = menu_screen(
            menu_input, settings, "Multiplayer", MULTIPLAYER_MENU, selected, hints
        )
        if action != "forward":
            return action == "back"
        if MULTIPLAYER_MENU[selected] == "Local":
            if not local_multiplayer(menu_input, settings):
                return False
        elif (
            message_screen(
                menu_input,
                settings,
                MULTIPLAYER_MENU[selected],
                ["Coming soon"],
                [("back", "Back")],
            )
            is None
        ):
            return False


def local_multiplayer(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the players set up a race on this computer, each with a gamepad or the keyboard.

    Returns:
        False if the window was closed, True otherwise.
    """
    max_players = min(MAX_PLAYERS, len(menu_input.gamepads) + 1)  # The keyboard is a device too
    counts = [str(n) for n in range(1, max_players + 1)]
    chosen = [min(1, max_players - 1)]
    while True:
        action, chosen = choice_screen(
            menu_input, settings, "Local multiplayer", [("Players", counts, chosen[0])]
        )
        if action != "forward":
            return action == "back"
        action, players = setup_players(menu_input, settings, chosen[0] + 1)
        if action is None:
            return False
        if (
            action == "forward"
            and message_screen(menu_input, settings, "Race", ["Coming soon"], [("back", "Back")])
            is None
        ):
            return False


def setup_players(
    menu_input: MenuInput, settings: Settings, n_players: int
) -> tuple[str | None, list[Player]]:
    """Let each player join with their gamepad or the keyboard, and pick a color and a drone.

    The screen splits into a view per player. A or Enter joins, left and right pick, A or Enter
    gets ready, and B or Backspace undoes. The race starts once all players are ready. A device
    that has not joined goes back with B or Backspace.

    Returns:
        "forward" and the players once all are ready, "back" if a player went back, or None if the
        window was closed.
    """
    devices: list[int | str | None] = [None] * n_players  # The device of each view
    colors = [0] * n_players  # Index in PLAYER_COLORS
    ready = [False] * n_players
    names = [settings.player_name] + [f"Player {i + 1}" for i in range(1, n_players)]
    color_names = list(PLAYER_COLORS)
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None, []
            result = menu_input.device_action(event)
            if result is None:
                continue
            device, action = result
            if device not in devices:
                if action == "back":
                    return "back", []
                if action == "forward" and None in devices:
                    i = devices.index(None)
                    devices[i] = device
                    taken = {
                        colors[j] for j in range(n_players) if devices[j] is not None and j != i
                    }
                    colors[i] = next(c for c in range(len(color_names)) if c not in taken)
                continue
            i = devices.index(device)
            if action in ("left", "right") and not ready[i]:
                taken = {colors[j] for j in range(n_players) if devices[j] is not None and j != i}
                step = 1 if action == "right" else -1
                colors[i] = (colors[i] + step) % len(color_names)
                while colors[i] in taken:  # Each player has their own color
                    colors[i] = (colors[i] + step) % len(color_names)
            elif action == "forward":
                ready[i] = True
            elif action == "back" and ready[i]:
                ready[i] = False
            elif action == "back":
                devices[i] = None
        if all(ready):
            players = [
                Player(
                    names[i],
                    PLAYER_COLORS[color_names[colors[i]]],
                    None if devices[i] == "keyboard" else devices[i],
                    devices[i] == "keyboard",
                )
                for i in range(n_players)
            ]
            return "forward", players
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        for i, panel in enumerate(split(screen, n_players)):
            device = devices[i]
            color = PLAYER_COLORS[color_names[colors[i]]]
            pygame.draw.rect(
                panel, color if device is not None else UNSELECTED, panel.get_rect(), 4
            )
            size = panel.get_height()
            name = font(size // 8).render(names[i], True, "white")
            panel.blit(name, name.get_rect(midtop=(panel.get_width() // 2, size // 12)))
            if device is None:
                draw_lines(panel, ["Press A or Enter to join"])
                continue
            if ready[i]:
                draw_lines(panel, ["Ready!"], highlight=0)
                hints = [("back", "Not ready")]
            else:
                draw_options(
                    panel,
                    [("Color", f"< {color_names[colors[i]]} >"), ("Drone", DRONES[0])],
                    0,
                    [False, False],
                )
                pygame.draw.circle(
                    panel, color, (panel.get_width() // 2, size * 3 // 10), size // 14
                )
                hints = [("change", "Color"), ("forward", "Ready"), ("back", "Leave")]
            draw_hints(panel, hints, "keyboard" if device == "keyboard" else "gamepad")
        pygame.display.flip()
        clock.tick(settings.framerate)


def split(screen: pygame.Surface, n: int) -> list[pygame.Surface]:
    """Split the screen into n views, stacked so that they stay wide, e.g., 2 above each other."""
    rows = math.ceil(math.sqrt(n))
    cols = math.ceil(n / rows)
    width, height = screen.get_width() // cols, screen.get_height() // rows
    return [
        screen.subsurface(((i % cols) * width, (i // cols) * height, width, height))
        for i in range(n)
    ]


def choice_screen(
    menu_input: MenuInput, settings: Settings, title: str, options: list[tuple[str, list[str], int]]
) -> tuple[str | None, list[int]]:
    """Let the player choose options until they go forward or back.

    Args:
        menu_input: The input of the menus.
        settings: The settings of the game.
        title: The title of the screen.
        options: The name, the possible values and the index of the current value of each option.

    Returns:
        The action "forward" or "back", or None if the window was closed, and the index of the
        chosen value of each option.
    """
    chosen = [index for _, _, index in options]
    selected = 0
    hints = [("select", "Select"), ("change", "Change"), ("forward", "Continue"), ("back", "Back")]
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None, chosen
            action = menu_input.action(event)
            if action in ("up", "down"):
                selected = (selected + (1 if action == "down" else -1)) % len(options)
            elif action in ("left", "right"):
                step = 1 if action == "right" else -1
                chosen[selected] = min(
                    max(chosen[selected] + step, 0), len(options[selected][1]) - 1
                )
            elif action in ("forward", "back"):
                return action, chosen
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, title)
        rows = [(name, values[i]) for (name, values, _), i in zip(options, chosen)]
        rows[selected] = (rows[selected][0], f"< {rows[selected][1]} >")
        draw_options(screen, rows, selected, [False] * len(rows))
        draw_hints(screen, hints, menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


def leaderboard(menu_input: MenuInput, settings: Settings) -> bool:
    """Show the best time of each player on the track, with the player highlighted.

    Returns:
        False if the window was closed, True otherwise.
    """
    track = load_config(TRACKS_DIR / f"{TRACK}.toml")
    times = best_times(data_dir() / "leaderboard.json", TRACK)[:LEADERBOARD_SIZE]
    lines = [f"{i + 1}.   {name}   {format_time(t)}" for i, (name, t) in enumerate(times)]
    players = [name for name, _ in times]
    highlight = players.index(settings.player_name) if settings.player_name in players else None
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if menu_input.action(event) == "back":
                return True
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, "Leaderboard")
        draw_subtitle(screen, track.name)
        draw_lines(screen, lines or ["No times yet"], highlight)
        draw_hints(screen, [("back", "Back")], menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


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
        best_path = ghost_path(data_dir(), TRACK, settings.player_name)
        while True:
            best = load_run(best_path)
            status, run = race(menu_input, settings, env, view, best)
            if status != "finished":
                return status == "quit"
            board_path = data_dir() / "leaderboard.json"
            add_finish(board_path, TRACK, settings.player_name, run.time)
            players = [name for name, _ in best_times(board_path, TRACK)]
            rank = f"Rank {players.index(settings.player_name) + 1} of {len(players)}"
            if best is None or run.time < best.time:
                save_run(run, best_path)
                subtitle = f"New best!   {rank}"
            else:
                subtitle = f"Best {format_time(best.time)}   +{run.time - best.time:.2f}   {rank}"
            action, selected = menu_screen(
                menu_input, settings, format_time(run.time), ["Retry", "Menu"], 0, hints, subtitle
            )
            if action is None:
                return False
            if selected == 1:
                return True
    finally:
        view.close()
        env.close()


def race(
    menu_input: MenuInput, settings: Settings, env: GameEnv, view: RaceView, best: Run | None
) -> tuple[str, Run | None]:
    """Fly one run of the time trial: count down, then race until the finish.

    The drone steps at the control frequency by the clock, independent of the framerate. The best
    run flies along as a ghost, and each gate shows how far ahead or behind of it the player is.

    Returns:
        "finished" and the recorded run, or "quit" or "closed" if the player quit or closed the
        window, and None.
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
    times, positions, quats, gate_times = [], [], [], []
    split = None  # Time difference to the best run at the last gate, as (until, text, color)
    clock = pygame.time.Clock()
    t_start = time.perf_counter()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "closed", None
            action = menu_input.action(event)
            if action == "quit":
                return "quit", None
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
            n_passed = int(obs["n_gates_passed"][0])
            obs, _, terminated, _, _ = env.step(action)
            step += 1
            if step >= start_step:
                race_time = (step - start_step) / freq
                times.append(race_time)
                positions.append(np.asarray(obs["pos"][0]))
                quats.append(np.asarray(obs["quat"][0]))
                if int(obs["n_gates_passed"][0]) > n_passed:
                    gate_times.append(race_time)
                    if best is not None:
                        delta = race_time - best.gate_times[len(gate_times) - 1]
                        color = (90, 220, 90) if delta <= 0 else (255, 90, 90)
                        split = (race_time + SPLIT_TIME, f"{delta:+.2f}", color)
            if terminated:
                run = Run(
                    np.array(times), np.array(positions), np.array(quats), np.array(gate_times)
                )
                return "finished", run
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
        race_time = max(step - start_step, 0) / freq
        ghost = None if best is None else best.pose(race_time)
        image = view.render(size, 0, chase, next_gate, ghost)
        screen.blit(pygame.image.frombuffer(image, size, "RGB"), (0, 0))
        if step >= start_step:  # Before the start, the hints are at the bottom
            gate_pos = env.sim.mj_data.xpos[view.gate_ids[next_gate]]
            draw_arrow(screen, np.asarray(obs["pos"][0]), np.asarray(obs["quat"][0]), gate_pos)
        hud_font = font(size[1] // 16)
        lap, gate = n_passed // n_gates + 1, n_passed % n_gates + 1
        status = hud_font.render(
            f"Lap {lap}/{n_laps}   Gate {gate}/{n_gates}", True, "white", "black"
        )
        screen.blit(status, (16, 16))
        clock_text = hud_font.render(format_time(race_time), True, "white", "black")
        screen.blit(clock_text, clock_text.get_rect(topright=(size[0] - 16, 16)))
        if split is not None and race_time < split[0]:
            text = hud_font.render(split[1], True, split[2], "black")
            screen.blit(text, text.get_rect(topright=(size[0] - 16, 24 + clock_text.get_height())))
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
