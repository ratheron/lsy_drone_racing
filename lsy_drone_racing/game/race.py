"""The race of the game, in which one or more players fly the track, each in their own view.

Bots can race along. The race counts down, starts the clock at Go, and ends once all players
finished. The drones step
at the control frequency by the clock, independent of the framerate. Players who finished watch
the leading drone from behind.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import TYPE_CHECKING

import numpy as np
import pygame
from crazyflow.dynamics import load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.game.audio import RaceSounds
from lsy_drone_racing.game.control import ControlThread
from lsy_drone_racing.game.menu import draw_hints, font
from lsy_drone_racing.game.pilot import TILT, Pilot, reset_held
from lsy_drone_racing.game.records import Run
from lsy_drone_racing.game.settings import CAMERA_TILTS
from lsy_drone_racing.game.view import draw_arrow

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.game.bots import Bot
    from lsy_drone_racing.game.env import GameEnv
    from lsy_drone_racing.game.menu import MenuInput
    from lsy_drone_racing.game.settings import Settings
    from lsy_drone_racing.game.view import RaceView

COUNTDOWN = 3  # s before the start
GO_TIME = 1.0  # s that "GO!" stays on screen
RESET_HOLD = 2.0  # s that players hold A or R to reset their drone to the last gate
IDLE_THRUST = 0.9  # Share of the hover thrust before the start, which spins up the rotors
# Most physics steps between two frames. If drawing a frame takes longer than this many steps, the
# race slows down instead of skipping ever more steps
MAX_STEPS_PER_FRAME = 5
SPLIT_TIME = 2.0  # s that the time difference to the ghost stays on screen after each gate
AHEAD, BEHIND, ORANGE = (90, 220, 90), (255, 90, 90), (255, 140, 0)
CONTROL_HINTS = [("thrust", "Thrust"), ("yaw", "Yaw"), ("tilt", "Roll and pitch")]
CONTROL_HINTS += [("reset", "Hold to reset"), ("camera", "Camera"), ("quit", "Quit")]


@dataclasses.dataclass
class Player:
    """A player of a race and the devices they fly with."""

    name: str
    color: tuple[int, int, int]
    gamepad: int | None  # Instance id of the player's gamepad
    keyboard: bool  # Whether the player flies with the keyboard
    camera_tilt: str  # See CAMERA_TILTS

    def uses(self, device: int | str) -> bool:
        """Return whether the player flies with a device, "keyboard" or a gamepad instance id."""
        return device == self.gamepad or (device == "keyboard" and self.keyboard)


@dataclasses.dataclass
class Result:
    """The outcome of a race."""

    status: str  # "finished" once all players finished, "quit", or "closed" with the window
    finish_times: np.ndarray  # s from the start of each drone, NaN if it did not finish
    places: np.ndarray  # Place of each drone, from 1
    runs: list[Run]  # Recorded run of each player


def race(
    menu_input: MenuInput,
    settings: Settings,
    env: GameEnv,
    view: RaceView,
    players: list[Player],
    bots: list[Bot] = (),
    ghost: Run | None = None,
) -> Result:
    """Race until all players finished, one of them quit, or the window closed.

    Args:
        menu_input: The input of the devices.
        settings: The settings of the game.
        env: The race, whose first drones the players fly, and the next ones the bots.
        view: The view of the race.
        players: The players.
        bots: The bots.
        ghost: A run that flies along as ghost in the first player's view, e.g., their best run.
            Each gate shows how far ahead or behind of it the first player is.

    Returns:
        The result of the race.
    """
    freq = settings.control_freq
    n_players, n_drones = len(players), env.sim.n_drones
    params = load_params(env.sim.dynamics, env.sim.drone)
    hover_thrust = params["mass"] * 9.81
    thrust_max = params["thrust_max"] * 4
    pilots = [
        Pilot(i, menu_input.gamepads, player.gamepad, player.keyboard, hover_thrust, thrust_max)
        for i, player in enumerate(players)
    ]
    view.tilt_cameras([CAMERA_TILTS[player.camera_tilt] * TILT for player in players])
    obs = _numpy(env.reset()[0])
    yaws = R.from_quat(obs["quat"]).as_euler("xyz")[:, 2]
    idle = np.zeros((n_drones, 4), dtype=np.float32)
    idle[:, 2], idle[:, 3] = yaws, IDLE_THRUST * hover_thrust
    controls = {c.rank: ControlThread(c, freq, idle[c.rank]) for c in [*pilots, *bots]}
    sounds = RaceSounds(settings, n_drones, n_players)
    start_step = COUNTDOWN * freq
    record = Record(n_players)
    chase = [False] * n_players
    # Step at which each player's drone resets, None while they do not hold reset, and inf after a
    # reset until they let go
    reset_steps: list[float | None] = [None] * n_players
    split = None  # Time difference to the ghost at the last gate, as (until, text, color)
    places = np.arange(1, n_drones + 1)
    step = 0
    clock = pygame.time.Clock()
    t_start = time.perf_counter()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return record.result("closed", env, places)
                device_action = menu_input.device_action(event)
                if device_action is None:
                    continue
                device, action = device_action
                if action == "quit" and any(player.uses(device) for player in players):
                    return record.result("quit", env, places)
                for i, player in enumerate(players):
                    if action == "camera" and player.uses(device):
                        chase[i] = not chase[i]
            n_steps = int((time.perf_counter() - t_start) * freq) - step
            if n_steps > MAX_STEPS_PER_FRAME:
                t_start += (n_steps - MAX_STEPS_PER_FRAME) / freq
                n_steps = MAX_STEPS_PER_FRAME
            # What happens in this frame's steps as (name, drone): "count" at 3, 2 and 1 and "go"
            # without drone, and "gate", "crash" and "finish" (instead of the last gate) of a drone
            events = []
            for _ in range(n_steps):
                if step <= start_step and (start_step - step) % freq == 0:
                    events.append(("go" if step == start_step else "count", None))
                actions = idle.copy()
                if step >= start_step:
                    for rank, control in controls.items():
                        actions[rank] = control.action()
                n_passed = np.asarray(obs["n_gates_passed"])[:n_players]
                prev = obs
                obs = _numpy(env.step(actions)[0])
                step += 1
                sounds.engines(actions[:, 3] / thrust_max * np.isnan(env.finish_times))
                for i in np.flatnonzero(obs["n_gates_passed"] > prev["n_gates_passed"]):
                    events.append(("gate" if np.isnan(env.finish_times[i]) else "finish", i))
                events += [("crash", i) for i in np.flatnonzero(env.respawned)]
                for bot in bots:
                    if env.respawned[bot.rank]:
                        controls[bot.rank].reset()  # The bot plans from where it respawned
                if step >= start_step:
                    race_time = (step - start_step) / freq
                    for i in record.add(race_time, obs, n_passed):
                        if ghost is not None and i == 0:
                            delta = race_time - ghost.gate_times[len(record.gate_times[0]) - 1]
                            color = AHEAD if delta <= 0 else BEHIND
                            split = (race_time + SPLIT_TIME, f"{delta:+.2f}", color)
                if not np.isnan(env.finish_times[:n_players]).any():
                    sounds.play(events)  # The finish plays on over the results
                    return record.result("finished", env, places)
                for i, player in enumerate(players):
                    held = reset_held(menu_input.gamepads.get(player.gamepad), player.keyboard)
                    if step <= start_step or not held or not np.isnan(env.finish_times[i]):
                        reset_steps[i] = None
                    elif reset_steps[i] is None:
                        reset_steps[i] = step + round(RESET_HOLD * freq)
                    elif step >= reset_steps[i]:
                        obs = _numpy(env.reset_to_gates(np.arange(n_drones) == i))
                        controls[i].reset()
                        reset_steps[i] = math.inf
                if step >= start_step:
                    for control in controls.values():
                        control.observe(obs, step)
            sounds.play(events)

            env.sync_render()
            places = _places(env, obs)
            racing = np.flatnonzero(np.isnan(env.finish_times))
            leader = int(racing[np.argmin(places[racing])]) if racing.size else 0
            race_time = max(step - start_step, 0) / freq
            gate_sequence = np.asarray(env.data.gate_sequence)
            n_gates = len(env.track.gates)
            screen = pygame.display.get_surface()
            screen.fill("black")  # The corner without a view, e.g., with 3 players
            for i, (player, panel) in enumerate(zip(players, split_screen(screen, n_players))):
                finished = not np.isnan(env.finish_times[i])
                drone = leader if finished else i  # Players who finished watch the race
                n_passed = int(obs["n_gates_passed"][drone])
                next_gate = int(gate_sequence[min(n_passed, len(gate_sequence) - 1)])
                after = n_passed + 1
                after_gate = int(gate_sequence[after]) if after < len(gate_sequence) else None
                pose = ghost.pose(race_time) if ghost is not None and i == 0 else None
                chased = chase[i] or finished
                image = view.render(panel.get_size(), drone, chased, next_gate, after_gate, pose)
                panel.blit(pygame.image.frombuffer(image, panel.get_size(), "RGB"), (0, 0))
                width, height = panel.get_size()
                small, big = font(height // 16), font(height // 3)
                place = f"{ordinal(places[i])}   " if n_drones > 1 else ""
                if finished:
                    finish = format_time(env.finish_times[i] - COUNTDOWN)
                    _label(
                        panel, small, f"{place}{player.name} finished in {finish}", topleft=(16, 16)
                    )
                    continue
                lap, gate = n_passed // n_gates + 1, n_passed % n_gates + 1
                n_laps = len(gate_sequence) // n_gates
                status = f"{place}{player.name}   Lap {lap}/{n_laps}   Gate {gate}/{n_gates}"
                _label(panel, small, status, topleft=(16, 16))
                clock_label = _label(
                    panel, small, format_time(race_time), topright=(width - 16, 16)
                )
                if step >= start_step:  # Before the start, the hints are at the bottom
                    gate_pos = env.sim.mj_data.xpos[view.gate_ids[next_gate]]
                    draw_arrow(panel, obs["pos"][i], obs["quat"][i], gate_pos)
                if i == 0 and split is not None and race_time < split[0]:
                    _label(panel, small, split[1], split[2], topright=clock_label.bottomright)
                center = (width // 2, height // 2)
                if step < start_step:
                    _label(panel, big, str(math.ceil((start_step - step) / freq)), center=center)
                    if player.keyboard and player.gamepad is not None:
                        device = menu_input.device  # The device used last
                    else:
                        device = "keyboard" if player.keyboard else "gamepad"
                    draw_hints(panel, CONTROL_HINTS, device)
                elif race_time < GO_TIME:
                    _label(panel, big, "GO!", AHEAD, center=center)
                if reset_steps[i] is not None and math.isfinite(reset_steps[i]):
                    seconds = (reset_steps[i] - step) / freq
                    _label(panel, small, f"Reset in {seconds:.1f}", ORANGE, center=center)
            pygame.display.flip()
            clock.tick(settings.framerate)
    finally:
        for control in controls.values():
            control.close()


class Record:
    """The positions and gate passes of the players from the start on."""

    def __init__(self, n_players: int):
        """Start an empty record."""
        self.n_players = n_players
        self.times, self.positions, self.quats = [], [], []
        self.gate_times = [[] for _ in range(n_players)]

    def add(self, race_time: float, obs: dict, n_passed: np.ndarray) -> np.ndarray:
        """Add the state after a step, and return the players who passed a gate in it.

        Args:
            race_time: The time from the start in s.
            obs: The observation after the step.
            n_passed: The number of gates each player had passed before the step.
        """
        self.times.append(race_time)
        self.positions.append(np.asarray(obs["pos"][: self.n_players]))
        self.quats.append(np.asarray(obs["quat"][: self.n_players]))
        passed = np.flatnonzero(np.asarray(obs["n_gates_passed"])[: self.n_players] > n_passed)
        for i in passed:
            self.gate_times[i].append(race_time)
        return passed

    def result(self, status: str, env: GameEnv, places: np.ndarray) -> Result:
        """Return the result of the race, with the run of each player."""
        times = np.array(self.times)
        positions = np.array(self.positions).reshape(len(times), self.n_players, 3)
        quats = np.array(self.quats).reshape(len(times), self.n_players, 4)
        runs = [
            Run(times, positions[:, i], quats[:, i], np.array(self.gate_times[i]))
            for i in range(self.n_players)
        ]
        return Result(status, env.finish_times - COUNTDOWN, places, runs)


def _numpy(obs: dict[str, Array]) -> dict[str, NDArray]:
    """Return the observation as NumPy arrays, which controllers read much faster than JAX's."""
    return {key: np.asarray(value) for key, value in obs.items()}


def split_screen(screen: pygame.Surface, n: int) -> list[pygame.Surface]:
    """Split the screen into n views, stacked so that they stay wide, e.g., 2 above each other."""
    rows = math.ceil(math.sqrt(n))
    cols = math.ceil(n / rows)
    width, height = screen.get_width() // cols, screen.get_height() // rows
    cells = [((i % cols) * width, (i // cols) * height, width, height) for i in range(n)]
    return [screen.subsurface(cell) for cell in cells]


def format_time(seconds: float) -> str:
    """Format a time in s as minutes, seconds and hundredths, e.g., 1:23.45."""
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def ordinal(place: int) -> str:
    """Return 1st, 2nd, 3rd, 4th, ... for a place."""
    return f"{place}" + {1: "st", 2: "nd", 3: "rd"}.get(place if place < 20 else place % 10, "th")


def _places(env: GameEnv, obs: dict) -> np.ndarray:
    """Rank finished drones by time, the others by gates passed and distance to the next gate."""
    sequence = np.asarray(env.data.gate_sequence)
    n_passed = np.asarray(obs["n_gates_passed"])
    gates_pos = np.asarray(env.data.gates_pos[0])
    next_gates = sequence[np.minimum(n_passed, len(sequence) - 1)]
    distance = np.linalg.norm(np.asarray(obs["pos"]) - gates_pos[next_gates], axis=-1)
    order = np.lexsort((distance, -n_passed, np.nan_to_num(env.finish_times, nan=np.inf)))
    places = np.empty(len(order), dtype=int)
    places[order] = np.arange(1, len(order) + 1)
    return places


def _label(
    surface: pygame.Surface,
    label_font: pygame.font.Font,
    text: str,
    color: tuple[int, int, int] | str = "white",
    **anchor: tuple[int, int],
) -> pygame.Rect:
    """Draw text on a black background at an anchor of its rectangle, e.g., center=(x, y)."""
    label = label_font.render(text, True, color, "black")
    rect = label.get_rect(**anchor)
    surface.blit(label, rect)
    return rect
