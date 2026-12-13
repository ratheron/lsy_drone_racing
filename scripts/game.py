"""Drone racing game for one or more players with gamepads.

Run as:

    $ pixi run -e gamepad python scripts/game.py

The menus work with the keyboard or the first gamepad, see `lsy_drone_racing.game.menu`. If OpenGL
does not render on an NVIDIA GPU, the game warns that it may run slowly before the main menu. The
settings are kept in a file, see `lsy_drone_racing.game.settings`.
"""

from __future__ import annotations

import logging
import os
import sys

# Gamepad buttons go by their position on an XBOX controller, also on Nintendo controllers, whose
# A and B are swapped
os.environ.setdefault("SDL_GAMECONTROLLER_USE_BUTTON_LABELS", "0")
# SDL would draw the window with OpenGL, which breaks once MuJoCo's renderer switches the OpenGL
# context, and leaves the window black. A software window does not use OpenGL
os.environ["SDL_FRAMEBUFFER_ACCELERATION"] = "0"
# SDL has no software window on Wayland
if sys.platform == "linux":
    os.environ["SDL_VIDEODRIVER"] = "x11"

import mujoco
import numpy as np
import pygame
from OpenGL import GL  # After mujoco, which picks the OpenGL platform

from lsy_drone_racing.game.bots import DIFFICULTIES, Bot
from lsy_drone_racing.game.env import START_POSITIONS, GameEnv, load_track
from lsy_drone_racing.game.menu import (
    BACKGROUND,
    UNSELECTED,
    MenuInput,
    choice_screen,
    draw_hints,
    draw_lines,
    draw_options,
    draw_subtitle,
    draw_title,
    font,
    menu_screen,
    message_screen,
    text_screen,
)
from lsy_drone_racing.game.race import Player, format_time, ordinal, race, split_screen
from lsy_drone_racing.game.records import add_finish, best_times, ghost_path, load_run, save_run
from lsy_drone_racing.game.settings import (
    CAMERA_TILTS,
    Settings,
    data_dir,
    load_settings,
    save_settings,
    settings_path,
)
from lsy_drone_racing.game.settings_menu import apply_video, settings_menu
from lsy_drone_racing.game.view import RaceView

logger = logging.getLogger(__name__)

MAIN_MENU = ["Single player", "Multiplayer", "Leaderboard", "Settings", "Quit"]
TRACKS = ["figure8", "oval"]  # Names in TRACKS_DIR, in the order in which the menus list them
LEADERBOARD_SIZE = 10
MULTIPLAYER_MENU = ["Local", "LAN", "Online"]
MAX_PLAYERS = 4  # Local players, each with their own view
PLAYER_COLORS = {  # From Sasha Trubetskoy's list of 20 distinct colors
    "Red": (230, 25, 75),
    "Green": (60, 180, 75),
    "Blue": (0, 130, 200),
    "Yellow": (255, 225, 25),
    "Orange": (245, 130, 48),
    "Purple": (145, 30, 180),
    "Cyan": (70, 240, 240),
    "Magenta": (240, 50, 230),
    "Lime": (210, 245, 60),
    "Pink": (250, 190, 190),
    "Teal": (0, 128, 128),
    "Lavender": (230, 190, 255),
    "Brown": (170, 110, 40),
    "Beige": (255, 250, 200),
    "Maroon": (128, 0, 0),
    "Mint": (170, 255, 195),
}
DRONES = ["Crazyflie 2.1 Brushless"]  # The sim has one drone model for all drones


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
    difficulties = list(DIFFICULTIES)
    track_names = [load_track(track).name for track in TRACKS]

    def options(chosen: list[int]) -> list[tuple[str, list[str]]]:
        n_bots = START_POSITIONS - (chosen[0] + 1)  # Bots take the start positions players leave
        return [
            ("Players", [str(n) for n in range(1, max_players + 1)]),
            ("Bots", [str(n) for n in range(n_bots + 1)]),
            ("Bot difficulty", difficulties),
            ("Map", track_names),
        ]

    chosen = [min(1, max_players - 1), 0, 0, 0]
    while True:
        action, chosen = choice_screen(menu_input, settings, "Local multiplayer", options, chosen)
        if action != "forward":
            return action == "back"
        n_players = chosen[0] + 1
        action, players = setup_players(menu_input, settings, n_players)
        if action is None:
            return False
        speed = DIFFICULTIES[difficulties[chosen[2]]]
        if action == "forward" and not multiplayer_race(
            menu_input, settings, TRACKS[chosen[3]], players, chosen[1], speed
        ):
            return False


def multiplayer_race(
    menu_input: MenuInput,
    settings: Settings,
    track: str,
    players: list[Player],
    n_bots: int,
    speed: float,
) -> bool:
    """Race the players and bots against each other, again and again until they go back.

    Args:
        menu_input: The input of the devices.
        settings: The settings of the game.
        track: The track, see TRACKS.
        players: The players.
        n_bots: The number of bots.
        speed: The speed factor of the bots, see DIFFICULTIES.

    Returns:
        False if the window was closed, True otherwise.
    """
    n_players = len(players)
    env, view = load_race(settings, track, n_players + n_bots)
    bots = [Bot(n_players + i, speed, env.sim.drone) for i in range(n_bots)]
    taken = [player.color for player in players]
    colors = taken + [c for c in PLAYER_COLORS.values() if c not in taken][:n_bots]
    view.color_drones(colors)
    names = [player.name for player in players] + [f"Bot {i + 1}" for i in range(n_bots)]
    try:
        hints = [("forward", "Retry"), ("back", "Lobby")]
        while True:
            result = race(menu_input, settings, env, view, players, bots)
            if result.status != "finished":
                return result.status == "quit"
            lines = []
            for drone in np.argsort(result.places):
                finish = result.finish_times[drone]
                time_text = "DNF" if np.isnan(finish) else format_time(finish)
                place = ordinal(result.places[drone])
                lines.append(f"{place}   {names[drone]}   {time_text}")
            action = message_screen(menu_input, settings, "Results", lines, hints)
            if action != "forward":
                return action == "back"
    finally:
        view.close()
        env.close()


def load_race(settings: Settings, track: str, n_drones: int) -> tuple[GameEnv, RaceView]:
    """Show a loading screen while the race of a track compiles, and return it and its view."""
    screen = pygame.display.get_surface()
    screen.fill(BACKGROUND)
    draw_title(screen, "Loading")
    pygame.display.flip()
    env = GameEnv(load_track(track), n_drones, settings.control_freq, settings.sim_freq)
    # Compile all functions of the race now, so it does not stall later
    env.reset()
    env.step(np.zeros((n_drones, 4), dtype=np.float32))
    env.reset_to_gates(np.ones(n_drones, dtype=bool))
    return env, RaceView(env)


def setup_players(
    menu_input: MenuInput, settings: Settings, n_players: int
) -> tuple[str | None, list[Player]]:
    """Let each player join with their gamepad or the keyboard, and pick a color and camera tilt.

    The screen splits into a view per player. A or Enter joins, up and down select color or camera
    tilt, left and right change it, A or Enter gets ready, and B or Backspace undoes. The race
    starts once all players are ready. A device that has not joined goes back with B or Backspace.

    Returns:
        "forward" and the players once all are ready, "back" if a player went back, or None if the
        window was closed.
    """
    devices: list[int | str | None] = [None] * n_players  # The device of each view
    colors = [0] * n_players  # Index in PLAYER_COLORS
    tilt_names = list(CAMERA_TILTS)
    tilts = [tilt_names.index(settings.camera_tilt)] * n_players  # Index in CAMERA_TILTS
    selected = [0] * n_players  # 0 if the player changes the color, 1 for the camera tilt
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
            step = 1 if action == "right" else -1
            if action in ("up", "down") and not ready[i]:
                selected[i] = 1 - selected[i]
            elif action in ("left", "right") and not ready[i] and selected[i] == 1:
                tilts[i] = min(max(tilts[i] + step, 0), len(tilt_names) - 1)
            elif action in ("left", "right") and not ready[i]:
                taken = {colors[j] for j in range(n_players) if devices[j] is not None and j != i}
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
                    tilt_names[tilts[i]],
                )
                for i in range(n_players)
            ]
            return "forward", players
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        for i, panel in enumerate(split_screen(screen, n_players)):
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
                rows = [
                    ("Color", color_names[colors[i]]),
                    ("Camera tilt", tilt_names[tilts[i]]),
                    ("Drone", DRONES[0]),
                ]
                rows[selected[i]] = (rows[selected[i]][0], f"< {rows[selected[i]][1]} >")
                draw_options(panel, rows, selected[i], [False] * len(rows))
                pygame.draw.circle(
                    panel, color, (panel.get_width() // 2, size * 3 // 10), size // 14
                )
                hints = [("select", "Select"), ("change", "Change"), ("forward", "Ready")]
                hints += [("back", "Leave")]
            draw_hints(panel, hints, "keyboard" if device == "keyboard" else "gamepad")
        pygame.display.flip()
        clock.tick(settings.framerate)


def leaderboard(menu_input: MenuInput, settings: Settings) -> bool:
    """Show the best time of each player on a track, with the player highlighted.

    Left and right change the track.

    Returns:
        False if the window was closed, True otherwise.
    """
    track_names = [load_track(track).name for track in TRACKS]
    board_path = data_dir() / "leaderboard.json"
    boards = [best_times(board_path, track)[:LEADERBOARD_SIZE] for track in TRACKS]
    shown = 0  # Index of the track in TRACKS
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            action = menu_input.action(event)
            if action == "back":
                return True
            if action in ("left", "right"):
                shown = (shown + (1 if action == "right" else -1)) % len(TRACKS)
        times = boards[shown]
        lines = [f"{i + 1}.   {name}   {format_time(t)}" for i, (name, t) in enumerate(times)]
        players = [name for name, _ in times]
        highlight = players.index(settings.player_name) if settings.player_name in players else None
        screen = pygame.display.get_surface()
        screen.fill(BACKGROUND)
        draw_title(screen, "Leaderboard")
        draw_subtitle(screen, f"< {track_names[shown]} >")
        draw_lines(screen, lines or ["No times yet"], highlight)
        draw_hints(screen, [("change", "Map"), ("back", "Back")], menu_input.device)
        pygame.display.flip()
        clock.tick(settings.framerate)


def time_trial(menu_input: MenuInput, settings: Settings) -> bool:
    """Let the player choose a track and race it alone against the clock until they go back.

    Returns:
        False if the window was closed, True otherwise.
    """
    track_names = [load_track(track).name for track in TRACKS]
    action, chosen = choice_screen(
        menu_input, settings, "Time trial", lambda _: [("Map", track_names)], [0]
    )
    if action != "forward":
        return action == "back"
    track = TRACKS[chosen[0]]
    env, view = load_race(settings, track, 1)
    gamepad = menu_input.gamepad  # Players fly with the first gamepad and the keyboard
    gamepad_id = None if gamepad is None else gamepad.as_joystick().get_instance_id()
    player = Player(settings.player_name, (255, 255, 255), gamepad_id, True, settings.camera_tilt)
    try:
        hints = [("select", "Select"), ("forward", "OK")]
        best_path = ghost_path(data_dir(), track, settings.player_name)
        while True:
            best = load_run(best_path)
            result = race(menu_input, settings, env, view, [player], ghost=best)
            if result.status != "finished":
                return result.status == "quit"
            run = result.runs[0]
            board_path = data_dir() / "leaderboard.json"
            add_finish(board_path, track, settings.player_name, run.time)
            players = [name for name, _ in best_times(board_path, track)]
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


def opengl_gpu() -> tuple[str, str]:
    """Return the vendor and the name of the GPU that MuJoCo renders with."""
    context = mujoco.GLContext(1, 1)
    try:
        context.make_current()
        return GL.glGetString(GL.GL_VENDOR).decode(), GL.glGetString(GL.GL_RENDERER).decode()
    finally:
        context.free()


if __name__ == "__main__":
    logging.basicConfig()
    logger.setLevel(logging.INFO)
    main()
