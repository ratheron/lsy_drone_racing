"""Race multiple drones in split screen, showing each drone's FPV camera in a grid.

Run as:

    $ pixi run -e gamepad python scripts/split_screen.py --config multi_gamepad.toml

To fly all drones with the gamepad state controller instead of the controllers in the config, run:

    $ pixi run -e gamepad python scripts/split_screen.py --controller state_input_multi.py \
        --control_mode state

Every connected gamepad adds a player, up to the number of start positions in the config. Player n
flies drone n with the n-th connected gamepad, using the n-th controller, env kwargs and start
position of the config. Drones that crash respawn at rest 0.5m behind the point where they crashed.
The race ends when all drones have finished or the time runs out. Close the window or press Escape
to end the race early. Each view shows the player's place and the time left in the race. Finished
players rank by time, the others by gates passed and distance to their next gate. Players who
finished watch the race from above the track, with markers on the drones that are still racing.

Configs with an enabled [env.random_layout] get a random track like level 3 for every race, in
which stacked gates, e.g., of a split-S, stay stacked. Drones that come too close bounce apart.
Item boxes between the gates give items like in Mario Kart, which players use with B (circle on
PlayStation): mushrooms, green and blue shells, squids, lightning and rockets, see ITEMS.

Gamepad buttons, named by their XBOX position (Y is the triangle on a PlayStation controller):
    Y: Switch between the first and third person view.
    X: Cycle between attitude, state and rate control. Only in attitude control mode. In state
       control, the state gamepad controller moves a setpoint, and the Mellinger state controller
       of the simulation, run here for this player, turns it into attitude commands. In rate
       control, the sticks set the body rates like in the acro mode of FPV drones.
    A: Hold for 2s to reset the drone at rest 0.5m in front of the last gate it passed, facing
       through the gate, or to its start position if it has not passed a gate yet.
    B: Use the item, if the player has one.

A small arrow at the bottom of each view points to the next gate. When the race ends by itself,
the biggest overtakes, the fastest gate passes, the hardest crash and the winner's finish are
replayed at 1.25x speed with crashes exploding, followed by the results. Escape skips. Each drone
always draws a fading trail of its last 2s in its color.

The physics runs in real time and the views are drawn as often as the GPU allows. On laptops with
NVIDIA hybrid graphics, OpenGL draws on the integrated GPU by default, which is much slower. Run on
the NVIDIA GPU with:

    $ __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        pixi run -e gamepad python scripts/split_screen.py --config multi_gamepad.toml
"""

from __future__ import annotations

import colorsys
import json
import logging
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["SCIPY_ARRAY_API"] = "1"  # crazyflow requires this before scipy is imported
# SDL would draw the window with OpenGL, which breaks once MuJoCo's renderer switches the OpenGL
# context, and leaves the window black. A software window does not use OpenGL
os.environ["SDL_FRAMEBUFFER_ACCELERATION"] = "0"
# Gamepads keep working when another window has the focus
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
# The env steps as fast on one thread, and XLA's idle worker threads would otherwise spin next to the
# main thread, which runs the race and draws all views
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import fire
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pygame
from crazyflow.control.core import load_fn_params
from crazyflow.control.mellinger.control import state2attitude
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.gamepad import load_layout
from lsy_drone_racing.control.race_bot import RaceBot
from lsy_drone_racing.envs import race_core
from lsy_drone_racing.envs.multi_drone_race import MultiDroneRaceEnv
from lsy_drone_racing.envs.randomize import build_random_track_fn
from lsy_drone_racing.utils import load_config, load_controller

if TYPE_CHECKING:
    from crazyflow import Sim

logger = logging.getLogger(__name__)

WINDOW_SIZE = (1280, 720)
PERF_LOG_PERIOD = 10.0  # s between logs of the frame rate and the time of each part of a frame
PLACE_COLORS = {1: (255, 215, 0), 2: (192, 192, 192), 3: (205, 127, 50)}
# Most physics steps between two frames. If drawing a frame takes longer than this many steps, the
# race slows down instead of skipping ever more steps
MAX_STEPS_PER_FRAME = 5
RESET_DELAY = 2.0  # s between pressing A and the reset
ARROW_COLOR = (255, 140, 0)  # Color of the arrow to the next gate
TUM_BLUE = (48, 112, 179)  # #3070B3, the TUM logo on the gate exits
GATE_BACK_MARKS = (115, 115, 120)  # Gray checkers and text on the white gate exits
# The studio look (--look studio) after the clean white robot course renders
STUDIO_FLOOR = {  # Checker colors, from the builtin checker of crazyflow's scene to the new ones
    "old": ((51, 76, 102), (25, 51, 76), (204, 204, 204)),  # rgb1, rgb2, edge marks
    "new": ((235, 235, 235), (224, 224, 227), (179, 179, 184)),
}
STUDIO_LIGHT = {
    "head_ambient": (0.45, 0.45, 0.45),
    "head_diffuse": (0.45, 0.45, 0.45),
    "head_specular": (0.05, 0.05, 0.05),
    "dir": (-0.4, 0.4, -1.0),
    "diffuse": (0.5, 0.5, 0.5),
    "ambient": (0.1, 0.1, 0.1),
    "specular": (0.1, 0.1, 0.1),
}
STUDIO_FOG = (6.0, 30.0)  # m from the camera where the white fog starts and where it is complete
STUDIO_GATE_ARROW = (0.05, 0.2, 0.45, 1.0)  # Dark blue reads on the orange gate and the white sky
# The DODGE look (--look dodge) after the DODGE render studio: a light floor with soft gray + marks
# every 0.5m that fades into a light gray horizon under a white sky. Its fog ends at 9m, which
# would hide gates, so ours ends at 25m. Our model has one light, so we leave out its rim light
DODGE_FLOOR = {
    "tile": 0.5,  # m
    "fill": (0.90, 0.90, 0.91),
    "mark": (0.55, 0.56, 0.58),
    "arm": 0.07,  # m from the center of the + to the end of an arm
    "stroke": 0.008,  # m
    "blur": 0.0023,  # m, soft marks do not sparkle at a distance
}
DODGE_SKY = {"top": (0.95, 0.95, 0.96), "horizon": (0.80, 0.81, 0.83), "band": 0.4}
# The dark look (--look dark) is the DODGE look with crazyflow's dark blue floor, a dark sky and
# dimmer light, which is easier on the eyes
DARK_FLOOR_FILL = (0.11, 0.11, 0.12)
DARK_SKY = {"top": (0.30, 0.32, 0.36), "horizon": (0.17, 0.18, 0.20), "band": 0.4}
DARK_HEADLIGHT_AMBIENT = (0.38, 0.39, 0.41)
DODGE_LIGHT = {
    "head_ambient": (0.46, 0.47, 0.49),
    "head_diffuse": (0.10, 0.10, 0.11),
    "head_specular": (0.05, 0.05, 0.05),
    "dir": (1.2, -1.0, -4.9),
    "diffuse": (0.44, 0.43, 0.42),
    "ambient": (0.0, 0.0, 0.0),
    "specular": (0.15, 0.15, 0.15),
}
DODGE_FOG = (6.0, 35.0)  # m
# Themes of the dark look. Each race picks one at random, unless --theme picks one. Floors give the
# new colors of the checker squares and their edge marks in STUDIO_FLOOR["old"], None keeps
# crazyflow's dark blue floor. Sun scales the light from above
# Skies may have clouds as (share of the sky, rgb, scale), the same below the horizon as a sea of
# clouds, stars and suns as (azimuth, elevation, rgb, radius, glow radius, glow) in deg, see _paint_sky
THEMES = {
    "dark": {
        "floor": None,
        "sky": DARK_SKY | {"clouds": (0.35, (0.36, 0.38, 0.43), 0.6)},
        "head_ambient": DARK_HEADLIGHT_AMBIENT,
        "sun": 1.0,
    },
    "night": {  # Each drone carries a lamp
        "floor": ((64, 70, 86), (48, 53, 66), (110, 118, 136)),  # Dark only without light
        "sky": {
            "top": (0.01, 0.015, 0.04),
            "horizon": (0.05, 0.06, 0.10),
            "band": 0.4,
            "stars": 3000,
            "suns": [(40.0, 35.0, (0.85, 0.88, 0.95), 1.6, 6.0, 0.25)],  # The moon
        },
        "head_ambient": (0.09, 0.09, 0.12),
        "sun": 0.2,
        "lamps": True,
    },
    "snow": {
        "floor": ((212, 220, 230), (196, 205, 218), (236, 240, 246)),
        "sky": {
            "top": (0.55, 0.62, 0.72),
            "horizon": (0.78, 0.81, 0.86),
            "band": 0.4,
            "clouds": (0.7, (0.84, 0.86, 0.90), 0.5),  # Overcast
        },
        "head_ambient": (0.32, 0.33, 0.36),
        "sun": 0.8,
    },
    "desert": {
        "floor": ((196, 158, 104), (182, 144, 93), (220, 190, 140)),
        "sky": {
            "top": (0.30, 0.50, 0.75),
            "horizon": (0.86, 0.74, 0.58),
            "band": 0.4,
            "clouds": (0.12, (1.0, 0.96, 0.90), 0.35),
            "suns": [(30.0, 28.0, (1.0, 0.85, 0.6), 2.0, 14.0, 0.45)],
        },
        "head_ambient": (0.40, 0.37, 0.33),
        "sun": 1.1,
    },
    "water": {
        "floor": ((22, 84, 122), (17, 70, 106), (86, 152, 184)),
        "sky": {
            "top": (0.28, 0.50, 0.76),
            "horizon": (0.62, 0.74, 0.84),
            "band": 0.4,
            "clouds": (0.4, (0.97, 0.97, 1.0), 0.5),
            "suns": [(200.0, 50.0, (1.0, 0.95, 0.85), 1.5, 9.0, 0.3)],
        },
        "head_ambient": (0.38, 0.40, 0.42),
        "sun": 1.0,
    },
    "fog": {  # Thick fog, in which the gates appear only a few meters ahead
        "floor": ((112, 116, 120), (100, 104, 109), (140, 144, 148)),
        "sky": {"top": (0.60, 0.62, 0.64), "horizon": (0.66, 0.68, 0.70), "band": 0.4},
        "head_ambient": (0.40, 0.41, 0.43),
        "sun": 0.5,
        "fog": (1.0, 13.0),  # m
    },
    "sky": {  # Up in the sky over a sea of clouds, without a floor
        "floor": None,
        "hide_floor": True,
        "sky": {
            "top": (0.12, 0.36, 0.85),
            "horizon": (0.72, 0.84, 0.97),
            "below": (0.36, 0.56, 0.86),
            "band": 0.25,
            "clouds": (0.25, (1.0, 1.0, 1.0), 0.5),
            "cloud_sea": (0.55, (0.98, 0.98, 1.0), 0.3),
            "suns": [(120.0, 40.0, (1.0, 0.95, 0.85), 1.6, 10.0, 0.35)],
        },
        "head_ambient": (0.42, 0.43, 0.46),
        "sun": 1.0,
        "fog": (8.0, 45.0),
    },
}
# Lamps of the drones at night: spotlights that point ahead and down. MuJoCo draws up to 8 lights,
# of which the headlight and the sun take 2, so each view lights its own drone and the 5 closest
LAMP = {
    "led": 0.015,  # m radius of the RGB LED on top of the drone
    "led_glow": ((0.03, 0.22), (0.05, 0.07)),  # Layers of its glow as m radius and alpha
    "tilt": 20.0,  # deg below the drone's x axis
    "cutoff": 35.0,  # deg
    "exponent": 6.0,
    "diffuse": (1.4, 1.3, 1.1),
    "specular": (0.3, 0.3, 0.3),
    "attenuation": (1.0, 0.05, 0.012),  # 1 / (a0 + a1 d + a2 d^2) at a distance d in m
}
MAX_LIGHTS = 8
# Items like in Mario Kart. Flying through an item box gives a player without an item a random one,
# which they use with B (circle on PlayStation). The effects are mild, so skill still decides
ITEMS = (
    "mushroom",
    "green_shell",
    "squid",
    "lightning",
    "blue_shell",
    "rocket",
    "red_shell",
    "triple_mushroom",
)
ITEM_NAMES = {
    "mushroom": "MUSHROOM",
    "triple_mushroom": "MUSHROOM",
    "green_shell": "GREEN SHELL",
    "red_shell": "RED SHELL",
    "squid": "SQUID",
    "lightning": "LIGHTNING",
    "blue_shell": "BLUE SHELL",
    "rocket": "ROCKET",
}
ITEM_COLORS = {
    "mushroom": (225, 50, 40),
    "triple_mushroom": (225, 50, 40),
    "green_shell": (40, 175, 60),
    "red_shell": (200, 0, 30),
    "squid": (235, 235, 245),
    "lightning": (255, 215, 0),
    "blue_shell": (40, 100, 235),
    "rocket": (255, 120, 0),
}
# Chances of the items in ITEMS in first and in last place, in between they blend. Like in Mario
# Kart, players in front get weaker items. The strong items are rare and mostly for the players at
# the back: their chances shrink with the square of the distance from last place
ITEM_WEIGHTS_FIRST = (0.45, 0.40, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0)
ITEM_WEIGHTS_LAST = (0.10, 0.10, 0.15, 0.10, 0.20, 0.15, 0.15, 0.15)
STRONG_ITEMS = ("lightning", "rocket")
STRONG_ITEM_COOLDOWN = 30.0  # s after someone gets a lightning before the next one, same for blue
BLUE_SHELL_COOLDOWN = 20.0  # s after someone gets a blue shell before the next one
BLUE_SHELL_FINISHED = 3  # No more blue shells once this many players finished
ROCKET_SPEED = (4.5, 1.0, 4.0)  # The race bot's speed on straight parts and in the sharpest
# corners in m/s, and its acceleration in m/s^2
ROCKET_GATES = 4  # A rocket flies the drone through this many gates on autopilot
ROCKET_TIME = 20.0  # s, a rocket ends after this time at the latest
ROCKET_CRASHES = 2  # A rocket ends after this many crashes, and the player takes over again
ITEM_BOX_SIZE = 0.12  # m, half the edge length
ITEM_BOX_SPACING = 0.7  # m between the 3 boxes of a row between two gates
ITEM_BOX_MIN_DIST = 2.0  # m between two gates for a row of boxes
ITEM_BOX_PICKUP = (0.45, 0.6)  # m horizontally and vertically from a box to pick it up
ITEM_BOX_RESPAWN = 4.0  # s
MUSHROOM_SPEED = 3.5  # m/s added in the direction the drone faces
GREEN_SHELL_SPEED = 6.0  # m/s, it flies straight
GREEN_SHELL_TIME = 3.0  # s until it disappears
SHELL_HIT_RADIUS = 0.35  # m
GREEN_SHELL_STUN = 0.5  # s with the motors off
BLUE_SHELL_SPEED = 10.0  # m/s, it flies through the gates to the leader
BLUE_SHELL_STUN = 1.0
RED_SHELL_SPEED = 8.0  # m/s, it flies through the gates to the player ahead
RED_SHELL_STUN = 0.5
SHELL_GATE_OFFSET = 0.6  # m before and after each gate that shells fly through, so they fly straight
TRIPLE_MUSHROOMS = 3
LIGHTNING_STUN = 0.5  # s with the motors off for everyone else, who is then slower
LIGHTNING_SLOW_TIME = 3.0
SLOW_SPEED = 1.5  # m/s, most horizontal speed of slowed drones
SQUID_TIME = 4.0  # s of ink on the screens of the players ahead
SQUID_FADE = 1.5  # s at the end over which the ink fades
STUN_MIN_Z = 0.5  # m, motors come back on below this height, so hits rarely end in a crash
FLASH_TIME = 0.4  # s
ALERT_TIME = 1.2  # s
# At the end of a race, we replay the biggest overtakes, the longest run without a crash, the most
# gates in a short time, the fastest gate passes and the winner's finish, then show the results
HIGHLIGHT_CLIP = 4.0  # s of race time per clip
HIGHLIGHT_SPEED = 1.25  # Playback speed of the clips
N_OVERTAKE_CLIPS = 3
N_STREAK_CLIPS = 2  # Most gates passed within STREAK_TIME, at most one clip per player
STREAK_TIME = 3.5  # s, which leaves some time before the first and after the last gate in a clip
MIN_STREAK = 3  # Fewest gates that make a streak
N_CLEAN_CLIPS = 1  # Most gates in a row without a crash, reset or rocket, at a decent speed
CLEAN_MIN_GATES = 6
CLEAN_MIN_SPEED = 1.2  # m/s, mean speed of the run
N_GATE_CLIPS = 3
N_CRASH_CLIPS = 1
EXPLOSION_TIME = 1.0  # s of race time that a crash explodes, during which the drone is hidden
CRASH_DROP = 0.5  # m that a drone falls when it crashes, on top of respawning 0.5m back
CLAUDE_COLOR = (255, 140, 0)  # Color of the messages of the CLAUDE bot's pilot
MESSAGE_TIME = 6.0  # s that a message of the pilot stays on screen
MAX_NAME_LENGTH = 12
# Every race adds its results to the all-time leaderboard, which shows after the race results
LEADERBOARD_FILE = Path(__file__).parents[1] / "leaderboard.json"
LEADERBOARD_SIZE = 10  # Fastest finishes to show
LEADERBOARD_TIME = 8.0  # s
TRAIL_TIME = 2.0  # s of trajectory behind each drone, fading out with age
# Trail radius in m in the racing views, the overhead views of finished players and the highlights
# The race views draw trails as lines with a width in pixels, the highlights as tubes with a
# radius in m
TRAIL_WIDTH = {"race": 2.0, "overhead": 3.0, "highlights": 0.012}
TRAIL_SEGMENTS = {"race": 6, "highlights": 40}  # Segments per trail
TRAIL_RANGE = 15.0  # m beyond which the race views skip trails
RESULTS_TIME = 3.0  # s
# Drones closer than BUMP_RADIUS bounce apart, so that they separate at least at BUMP_SPEED
BUMP_RADIUS = 0.25  # m
BUMP_SPEED = 1.0  # m/s
# Colors of the player markers in the overhead view of finished players
PLAYER_COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (255, 225, 25),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
]


@jax.jit
def _respawn(
    data: race_core.EnvData, mask: jax.Array, pos: jax.Array, quat: jax.Array
) -> tuple[race_core.EnvData, dict[str, jax.Array]]:
    """Put the drones in `mask` at rest at `pos` with orientation `quat` and enable them again.

    The mask covers all drones, so this compiles once instead of for every set of crashed drones.
    """
    states = data.sim_data.states
    m = mask[:, None]
    states = states.replace(
        pos=states.pos.at[0].set(jp.where(m, pos, states.pos[0])),
        quat=states.quat.at[0].set(jp.where(m, quat, states.quat[0])),
        vel=states.vel.at[0].set(jp.where(m, 0.0, states.vel[0])),
        ang_vel=states.ang_vel.at[0].set(jp.where(m, 0.0, states.ang_vel[0])),
    )
    data = data.replace(
        sim_data=data.sim_data.replace(states=states),
        disabled_drones=data.disabled_drones.at[0].set(data.disabled_drones[0] & ~mask),
        last_drone_pos=data.last_drone_pos.at[0].set(jp.where(m, pos, data.last_drone_pos[0])),
    )
    return data, race_core.obs(data)


@jax.jit
def _set_gates_pos(data: race_core.EnvData, gates_pos: jax.Array) -> race_core.EnvData:
    """Move the gates of the first world, e.g., for moving gates.

    Collisions, gate passes and rendering all use these gate positions.
    """
    return data.replace(gates_pos=data.gates_pos.at[0].set(gates_pos))


@jax.jit
def _add_velocity(data: race_core.EnvData, dvel: jax.Array) -> race_core.EnvData:
    """Add a velocity change of shape (n_drones, 3) to the drones."""
    states = data.sim_data.states
    states = states.replace(vel=states.vel.at[0].add(dvel))
    return data.replace(sim_data=data.sim_data.replace(states=states))


def _bump_velocities(
    pos: np.ndarray, vel: np.ndarray, active: np.ndarray, radius: float, speed: float
) -> np.ndarray:
    """Return the velocity changes that push active drones closer than `radius` apart.

    Drones of equal mass share the push equally. Pairs that already separate at `speed` or faster
    are left alone, so overlapping drones only get pushed once.

    Args:
        pos: The drone positions with shape (n, 3).
        vel: The drone velocities with shape (n, 3).
        active: Which drones can be bumped, with shape (n,).
        radius: The distance below which drones bump.
        speed: The speed at which bumped drones separate.

    Returns:
        The velocity changes with shape (n, 3).
    """
    diff = pos[:, None] - pos[None]
    dist = np.linalg.norm(diff, axis=-1)
    close = np.triu(dist < radius, k=1) & active[:, None] & active[None]
    dvel = np.zeros_like(vel, dtype=np.float32)
    for i, j in zip(*np.nonzero(close)):
        normal = diff[i, j] / dist[i, j] if dist[i, j] > 1e-6 else np.array([1.0, 0.0, 0.0])
        separation_speed = (vel[i] - vel[j]) @ normal
        if separation_speed < speed:
            push = (speed - separation_speed) / 2 * normal
            dvel[i] += push
            dvel[j] -= push
    return dvel


def _random_layout(
    gates: list, obstacles: list, gate_sequence: np.ndarray, center: np.ndarray, settings, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a random track like level 3, in which stacked gates stay stacked.

    Gates stacked on the same stand, i.e., less than 5cm apart in xy and parallel within 5 deg like
    the env checks it, share one slot of the generator. They keep their heights and their yaw
    relative to each other. The slots are placed in the order in which the gates are first passed.

    Args:
        gates: The gates of the track config with "pos" and "rpy".
        obstacles: The obstacles of the track config with "pos".
        gate_sequence: The gate IDs in the order they have to be passed.
        center: The center of the start positions, which the track keeps free.
        settings: The random layout settings of the config.
        seed: The seed of the layout.

    Returns:
        The gate positions, gate orientations as scalar-last quaternions, and obstacle positions.
    """
    gates_pos = np.array([g["pos"] for g in gates], dtype=np.float64)
    gates_rpy = np.array([g["rpy"] for g in gates], dtype=np.float64)
    near = np.linalg.norm(gates_pos[:, None, :2] - gates_pos[None, :, :2], axis=-1) <= 0.05
    parallel = np.abs(np.cos(gates_rpy[:, None, 2] - gates_rpy[None, :, 2])) >= np.cos(
        np.deg2rad(5)
    )
    stacked = near & parallel
    slot_of = np.full(len(gates), -1)
    slot_gates = []  # The first gate of each slot, whose yaw the generated yaw replaces
    for gate in dict.fromkeys(int(g) for g in gate_sequence):  # First passes in order
        if slot_of[gate] < 0:
            slot_of[stacked[gate]] = len(slot_gates)
            slot_gates.append(gate)
    assert (slot_of >= 0).all(), "Every gate has to be in the gate order"
    n_slots, n_obstacles = len(slot_gates), len(obstacles)
    assert n_obstacles <= n_slots, "The random layout needs at most one obstacle per gate slot"
    obstacles_z = np.array([o["pos"][2] for o in obstacles], dtype=np.float32)
    sample = build_random_track_fn(
        gates_pos[slot_gates, 2],
        np.full(n_slots, obstacles_z.max(), dtype=np.float32),
        settings.pos_limit_low,
        settings.pos_limit_high,
        border_margin=settings.border_margin,
        drone_excl_r=settings.drone_excl_r,
        gate_excl_r=settings.gate_excl_r,
        obstacle_excl_r=settings.obstacle_excl_r,
        obstacle_obstacle_excl_r=settings.obstacle_obstacle_excl_r,
        obstacle_corridor_width=settings.obstacle_corridor_width,
        yaw_range=settings.yaw_range,
    )
    center = jp.array([center[0], center[1], 0.0], dtype=jp.float32)
    slots_pos, slots_quat, slots_obstacles = jax.jit(sample)(center, jax.random.key(seed))
    slots_pos, slots_quat = np.asarray(slots_pos), np.asarray(slots_quat)
    slots_yaw = R.from_quat(slots_quat).as_euler("xyz")[:, 2]
    new_pos, new_rpy = gates_pos.copy(), gates_rpy.copy()
    for gate in range(len(gates)):
        slot = slot_of[gate]
        new_pos[gate, :2] = slots_pos[slot, :2]
        new_rpy[gate, 2] = slots_yaw[slot] + gates_rpy[gate, 2] - gates_rpy[slot_gates[slot], 2]
    # Spread the obstacles over the gate slots, each in the corridor that leads to its slot
    picked = np.unique(np.linspace(0, n_slots - 1, n_obstacles).round().astype(int))
    obstacles_pos = np.asarray(slots_obstacles)[picked].astype(np.float64)
    obstacles_pos[:, 2] = obstacles_z
    return new_pos, R.from_euler("xyz", new_rpy).as_quat(), obstacles_pos


def _ordinal(place: int) -> str:
    """Return 1st, 2nd, 3rd, 4th, ... for a place."""
    if place % 100 in (11, 12, 13):
        return f"{place}th"
    return f"{place}" + {1: "st", 2: "nd", 3: "rd"}.get(place % 10, "th")


def _gate_reset_pose(
    n_passed: int,
    gate_sequence: np.ndarray,
    gate_directions: np.ndarray,
    gates_pos: np.ndarray,
    gates_quat: np.ndarray,
    start_pos: np.ndarray,
    start_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pose 0.5m in front of the last passed gate, facing through it.

    Gates are passed along their x axis, forward passes from -x to +x and reverse passes from +x to
    -x. Drones that have not passed a gate yet go back to their start pose.

    Args:
        n_passed: The number of gates the drone has passed.
        gate_sequence: The gate IDs in the order they have to be passed.
        gate_directions: The passing direction of each entry in the gate sequence, 1 or -1.
        gates_pos: The positions of all gates.
        gates_quat: The orientations of all gates as scalar-last quaternions.
        start_pos: The start position of the drone.
        start_quat: The start orientation of the drone.

    Returns:
        The position and scalar-last orientation quaternion of the drone.
    """
    if n_passed == 0:
        return start_pos, start_quat
    gate = gate_sequence[n_passed - 1]
    through = gate_directions[n_passed - 1] * R.from_quat(gates_quat[gate]).apply([1.0, 0, 0])
    yaw = math.atan2(through[1], through[0])
    return gates_pos[gate] - 0.5 * through, R.from_euler("z", yaw).as_quat()


def _overhead_camera(
    points: np.ndarray, margin: float, fovy: float, aspect: float
) -> mujoco.MjvCamera:
    """Create a camera above the track that looks straight down, with the x axis to the right.

    The camera is just high enough to show every point with the margin around it.

    Args:
        points: The gate, obstacle and start positions of the track with shape (n, 3).
        margin: The distance to show around each point, e.g. for the size of the gates.
        fovy: The vertical field of view of the camera in degrees.
        aspect: The width to height ratio of the view.
    """
    center = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
    offset = np.abs(points[:, :2] - center) + margin
    tan_half_fovy = math.tan(math.radians(fovy) / 2)
    # A point at height z fits if its offset is within the view at the distance below the camera
    height = (
        points[:, 2]
        + margin
        + np.maximum(offset[:, 0] / (tan_half_fovy * aspect), offset[:, 1] / tan_half_fovy)
    )
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [center[0], center[1], 0.0]
    camera.azimuth, camera.elevation = 90.0, -90.0
    camera.distance = float(height.max())
    return camera


def _chase_camera(
    pos: np.ndarray, quat: np.ndarray, distance: float = 0.8, elevation: float = -15.0
) -> mujoco.MjvCamera:
    """Create a third-person camera behind and above a drone that looks along its heading.

    Args:
        pos: The position of the drone.
        quat: The orientation of the drone as scalar-last quaternion.
        distance: The distance of the camera from the drone in m.
        elevation: The elevation of the camera in degrees, negative for looking down.
    """
    heading = R.from_quat(quat).as_matrix()[:, 0]
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = pos + np.array([0.0, 0.0, 0.1])
    camera.azimuth = math.degrees(math.atan2(heading[1], heading[0]))
    camera.elevation, camera.distance = elevation, distance
    return camera


def _arrow_direction(pos: np.ndarray, quat: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Return the unit direction on screen (x right, y down) from a drone to a world point.

    Only horizontal positions count, like on a map that turns with the drone: up on screen is the
    drone's heading, so the arrow shows which way to turn. A point right above or below gives up.
    """
    heading = R.from_quat(quat).as_matrix()[:2, 0]
    rel = np.asarray(point)[:2] - np.asarray(pos)[:2]
    if np.linalg.norm(heading) < 1e-6 or np.linalg.norm(rel) < 1e-6:
        return np.array([0.0, -1.0])
    forward = heading / np.linalg.norm(heading)
    right = np.array([forward[1], -forward[0]])
    direction = np.array([rel @ right, -(rel @ forward)])
    return direction / np.linalg.norm(direction)


def _sky_directions(w: int) -> np.ndarray:
    """Return the view direction of each texel of a skybox with 6 faces of w x w stacked.

    The faces follow OpenGL's cube maps, +x, -x, +y, -y, +z, -z, in whose frame y is up.
    """
    s = (np.arange(w) + 0.5) / w * 2 - 1
    sc, tc = np.meshgrid(s, s)
    one = np.ones_like(sc)
    faces = [(one, -tc, -sc), (-one, -tc, sc), (sc, one, tc), (sc, -one, -tc), (sc, -tc, one)]
    faces.append((-sc, -tc, -one))
    d = np.concatenate([np.stack(f, axis=-1) for f in faces])
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _noise(p: np.ndarray, rng: np.random.Generator, octaves: int = 5) -> np.ndarray:
    """Return fractal value noise in [0, 1] at the 2D points p, which wraps every 64 units."""
    total, norm, amp = np.zeros(len(p), dtype=np.float32), 0.0, 1.0
    for octave in range(octaves):
        grid = rng.random((64, 64)).astype(np.float32)
        q = p * 2**octave + rng.random(2) * 64
        i = np.floor(q).astype(np.int64)
        f = q - i
        f = f * f * (3 - 2 * f)
        i0, i1 = i % 64, (i + 1) % 64
        top = grid[i0[:, 0], i0[:, 1]] * (1 - f[:, 0]) + grid[i1[:, 0], i0[:, 1]] * f[:, 0]
        bottom = grid[i0[:, 0], i1[:, 1]] * (1 - f[:, 0]) + grid[i1[:, 0], i1[:, 1]] * f[:, 0]
        total += amp * (top * (1 - f[:, 1]) + bottom * f[:, 1])
        norm += amp
        amp *= 0.5
    return total / norm


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _paint_sky(model: mujoco.MjModel, sky: dict):
    """Paint the skybox: a gradient from the horizon up, clouds, stars and suns.

    Clouds lie on a plane above the drones, so they shrink and fade towards the horizon. A sea of
    clouds lies on a plane below. Suns have a disc and a glow.
    """
    top, horizon = np.array(sky["top"]), np.array(sky["horizon"])
    below = np.array(sky.get("below", sky["horizon"]))
    for tex in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        h, w, nc = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
        if h != 6 * w or nc < 3:
            continue  # Unknown layout, keep the sky
        rng = np.random.default_rng(3)
        d = _sky_directions(int(w)).reshape(-1, 3)
        y = d[:, 1]
        a = _smoothstep(y / sky["band"])[:, None]
        rgb = (1 - a) * horizon + a * top
        b = _smoothstep(-y / sky["band"])[:, None]
        rgb = np.where((y < 0)[:, None], (1 - b) * horizon + b * below, rgb)
        for key, sign in (("clouds", 1.0), ("cloud_sea", -1.0)):
            if key not in sky:
                continue
            share, color, scale = sky[key]
            mask = sign * y > 0.01
            uv = d[mask][:, [0, 2]] / (sign * y[mask])[:, None]  # On a plane above or below
            n = _noise(uv * scale, rng)
            # Leave out the far parts of the plane near the horizon, which only alias
            near = sign * y[mask] > 0.1
            threshold = np.quantile(n[near], 1 - share) if near.any() else 1.0
            c = _smoothstep((n - threshold) / 0.12) * _smoothstep((sign * y[mask] - 0.02) / 0.2)
            shade = np.clip(0.88 + 0.5 * (n - threshold), 0.75, 1.05)[:, None]
            rgb[mask] = (1 - c[:, None]) * rgb[mask] + c[:, None] * shade * np.array(color)
        if sky.get("stars"):
            up = np.flatnonzero(y > 0.08)
            stars = rng.choice(up, size=min(sky["stars"], up.size), replace=False)
            rgb[stars] = np.maximum(rgb[stars], rng.uniform(0.35, 1.0, (stars.size, 1)))
        for azimuth, elevation, color, radius, glow_radius, glow in sky.get("suns", []):
            az, el = np.radians(azimuth), np.radians(elevation)
            direction = np.array([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
            angle = np.degrees(np.arccos(np.clip(d @ direction, -1.0, 1.0)))
            disc = _smoothstep((radius - angle) / (0.25 * radius))
            halo = glow * np.exp(-((angle / glow_radius) ** 2))
            rgb += (disc + halo)[:, None] * np.array(color)
        data = model.tex_data[model.tex_adr[tex] : model.tex_adr[tex] + h * w * nc]
        rgb = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
        data.reshape(-1, nc)[:, :3] = rgb


def _recolor_floor(model: mujoco.MjModel, colors: tuple):
    """Give each pixel of crazyflow's floor the new color of the closest of its old colors."""
    tex = model.texture("groundplane").id
    h, w, nc = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
    data = model.tex_data[model.tex_adr[tex] : model.tex_adr[tex] + h * w * nc].reshape(-1, nc)
    old = np.array(STUDIO_FLOOR["old"], dtype=np.float32)
    closest = np.argmin(
        np.linalg.norm(data[:, None, :3].astype(np.float32) - old[None], axis=-1), axis=-1
    )
    data[:, :3] = np.array(colors, dtype=np.uint8)[closest]


def _add_lamps(scene: mujoco.MjvScene, pos: np.ndarray, direction: np.ndarray, order: list[int]):
    """Add spotlights at pos pointing along direction, in order, as long as MuJoCo draws them."""
    for i in order:
        if scene.nlight >= MAX_LIGHTS:
            return
        light = scene.lights[scene.nlight]
        light.type = mujoco.mjtLightType.mjLIGHT_SPOT
        light.pos[:] = pos[i]
        light.dir[:] = direction[i]
        light.ambient[:] = 0.0
        light.diffuse[:] = LAMP["diffuse"]
        light.specular[:] = LAMP["specular"]
        light.attenuation[:] = LAMP["attenuation"]
        light.cutoff = LAMP["cutoff"]
        light.exponent = LAMP["exponent"]
        light.castshadow = False
        light.headlight = False
        scene.nlight += 1


def _lamp_poses(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the position and direction of the lamp under the nose of each drone."""
    tilt = np.radians(LAMP["tilt"])
    rot = R.from_quat(quat)
    direction = rot.apply([math.cos(tilt), 0.0, -math.sin(tilt)])
    return np.asarray(pos) + rot.apply([0.06, 0.0, -0.02]), direction


def _led_geoms(pos: np.ndarray, quat: np.ndarray, colors: list, ranks) -> list[tuple[int, tuple]]:
    """Return the RGB LED on top of each drone in ranks and the layers of its glow as (rank, geom).

    The LEDs glow in the color of their player, for the geoms of Items.geoms.
    """
    sphere, eye = mujoco.mjtGeom.mjGEOM_SPHERE, np.eye(3).flatten()
    up = R.from_quat(quat).apply([0.0, 0.0, 0.015])
    geoms = []
    for rank in ranks:
        rank = int(rank)
        rgb = np.array(colors[rank], dtype=np.float32) / 255
        p = np.asarray(pos[rank]) + up[rank]
        geoms.append((rank, (sphere, np.array([LAMP["led"], 0, 0]), p, eye, np.array([*rgb, 1.0]), 1.0)))
        for radius, alpha in LAMP["led_glow"]:
            glow = np.array([*rgb, alpha], dtype=np.float32)
            geoms.append((rank, (sphere, np.array([radius, 0, 0]), p, eye, glow, 1.0)))
    return geoms


def _apply_look(model: mujoco.MjModel, look: str, theme: str = "dark") -> np.ndarray:
    """Change the floor, sky, lights and fog of the scene, and return the gate arrow color.

    The "studio" look follows the clean white look of the robot course renders: a light floor that
    fades into a white sky. The fog and haze cost nothing next to shadows and reflections. The
    "default" look keeps the dark blue floor. The "dark" look comes in the THEMES. It must run
    before creating renderers, which upload the textures once.
    """
    if look == "default":
        return np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    if look == "dark":  # A white arrow reads on the orange gate in front of the gray sky
        _dodge_look(model, dark=True, theme=THEMES[theme])
        return np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    if look == "dodge":
        return _dodge_look(model)
    if look != "studio":
        raise ValueError(f"Unknown look {look}, use dark, dodge, studio or default")
    # Floor: each pixel of the builtin checker takes the new color of the closest old color
    _recolor_floor(model, STUDIO_FLOOR["new"])
    floor = model.material("groundplane").id
    model.mat_reflectance[floor], model.mat_specular[floor], model.mat_shininess[floor] = 0, 0.1, 0.1
    # Sky: white, like the fog, so the floor fades into it
    for tex in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        n = model.tex_width[tex] * model.tex_height[tex] * model.tex_nchannel[tex]
        model.tex_data[model.tex_adr[tex] : model.tex_adr[tex] + n] = 255
    model.vis.headlight.ambient[:] = STUDIO_LIGHT["head_ambient"]
    model.vis.headlight.diffuse[:] = STUDIO_LIGHT["head_diffuse"]
    model.vis.headlight.specular[:] = STUDIO_LIGHT["head_specular"]
    if model.nlight:
        model.light_dir[0] = np.array(STUDIO_LIGHT["dir"]) / np.linalg.norm(STUDIO_LIGHT["dir"])
        model.light_diffuse[0] = STUDIO_LIGHT["diffuse"]
        model.light_ambient[0] = STUDIO_LIGHT["ambient"]
        model.light_specular[0] = STUDIO_LIGHT["specular"]
    model.vis.rgba.haze[:] = [1.0, 1.0, 1.0, 1.0]
    model.vis.rgba.fog[:] = [1.0, 1.0, 1.0, 1.0]
    # Fog distances are relative to the model extent
    model.vis.map.fogstart = STUDIO_FOG[0] / model.stat.extent
    model.vis.map.fogend = STUDIO_FOG[1] / model.stat.extent
    return np.array(STUDIO_GATE_ARROW, dtype=np.float32)


_TEXT_CACHE: dict = {}


def _text(font: pygame.font.Font, text: str, color, background=None) -> pygame.Surface:
    """Render text, or return it from the cache, as most text stays the same between frames."""
    key = (id(font), text, color, background)
    surf = _TEXT_CACHE.get(key)
    if surf is None:
        if len(_TEXT_CACHE) > 2000:
            _TEXT_CACHE.clear()
        surf = font.render(text, True, color, background)
        _TEXT_CACHE[key] = surf
    return surf


def _heading(quat: np.ndarray) -> np.ndarray:
    """Return the horizontal unit direction a drone faces."""
    x = R.from_quat(quat).as_matrix()[:, 0]
    x[2] = 0.0
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])


def _item_box_positions(gates_pos: np.ndarray, lap: np.ndarray) -> np.ndarray:
    """Return rows of 3 item boxes across the middle between consecutive gates of a lap."""
    boxes = []
    for a, b in zip(lap, np.roll(lap, -1)):
        d = gates_pos[b, :2] - gates_pos[a, :2]
        dist = float(np.linalg.norm(d))
        if dist < ITEM_BOX_MIN_DIST:  # E.g., stacked gates of a split-S
            continue
        mid = (gates_pos[a] + gates_pos[b]) / 2
        side = np.array([-d[1], d[0], 0.0]) / dist
        boxes.extend(mid + k * ITEM_BOX_SPACING * side for k in (-1, 0, 1))
    return np.array(boxes, dtype=float).reshape(-1, 3)


def _ink_surface(size: tuple[int, int], rng: np.random.Generator) -> pygame.Surface:
    """Draw the ink of a squid: a big blob near the center, smaller blobs and droplets."""
    w, h = size
    surf = pygame.Surface(size, pygame.SRCALPHA)
    color = (25, 15, 35, 235)
    cx, cy = w * rng.uniform(0.4, 0.6), h * rng.uniform(0.4, 0.6)
    rw, rh = 0.28 * w, 0.42 * h
    pygame.draw.ellipse(surf, color, (cx - rw, cy - rh, 2 * rw, 2 * rh))
    for angle in rng.uniform(0, 2 * np.pi, 6):
        r = rng.uniform(0.08, 0.14) * w
        x, y = cx + 0.9 * rw * np.cos(angle), cy + 0.9 * rh * np.sin(angle)
        pygame.draw.ellipse(surf, color, (x - r, y - 0.8 * r, 2 * r, 1.6 * r))
    for _ in range(14):
        r = rng.uniform(0.02, 0.05) * h
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        pygame.draw.circle(surf, color, (x, y), r)
    return surf


class Items:
    """Item boxes, items, their projectiles and their effects on the drones.

    Effects are stuns, during which the motors of a drone are off, slowdowns, ink on the screen
    and screen flashes. The race applies the stuns and slowdowns to the drones.
    """

    def __init__(
        self, n_drones: int, box_pos: np.ndarray, rng: np.random.Generator, names: list[str]
    ):
        """Create the item boxes at box_pos, with no items held."""
        self.n = n_drones
        self.names = names
        self.rng = rng
        self.boxes = box_pos
        self.box_back = np.zeros(len(box_pos))  # Time at which a taken box is back
        self.held: list[str | None] = [None] * n_drones
        self.held_since = np.zeros(n_drones)
        self.uses = np.zeros(n_drones, dtype=int)  # Mushrooms left of a triple mushroom
        self.stun_until = np.zeros(n_drones)
        self.slow_until = np.zeros(n_drones)
        self.ink_until = np.zeros(n_drones)
        self.ink: dict[int, tuple[int, tuple[int, int], pygame.Surface | None]] = {}
        self.flash = [(0.0, (0, 0, 0))] * n_drones  # (until, color)
        self.alert = [(0.0, "", (0, 0, 0))] * n_drones  # (until, text, color)
        self.projectiles: list[dict] = []
        self.blasts: list[tuple[float, int, np.ndarray, float]] = []  # Like crashes, for explosions
        self.strikes: list[tuple[float, int]] = []  # Lightning strikes as (time, drone)
        self.strong_until = 0.0  # Time until which nobody gets a lightning
        self.blue_until = 0.0  # Time until which nobody gets a blue shell
        self.finished: set[int] = set()

    def roll(self, place: int, t: float) -> str:
        """Draw a random item for a player in the given place."""
        q = (place - 1) / max(self.n - 1, 1)  # 0 in first and 1 in last place
        w = (1 - q) * np.array(ITEM_WEIGHTS_FIRST) + q * np.array(ITEM_WEIGHTS_LAST)
        strong = [ITEMS.index(item) for item in STRONG_ITEMS]
        w[strong] *= q
        if t < self.strong_until:
            w[ITEMS.index("lightning")] = 0.0
        if t < self.blue_until or len(self.finished) >= BLUE_SHELL_FINISHED:
            w[ITEMS.index("blue_shell")] = 0.0
        if w.sum() <= 0:
            w = np.array(ITEM_WEIGHTS_FIRST)
        item = ITEMS[self.rng.choice(len(ITEMS), p=w / w.sum())]
        if item == "lightning":
            self.strong_until = t + STRONG_ITEM_COOLDOWN
        elif item == "blue_shell":
            self.blue_until = t + BLUE_SHELL_COOLDOWN
        return item

    def stunned(self, t: float, pos: np.ndarray) -> np.ndarray:
        """Return which drones have their motors off. Stuns end early close to the floor."""
        low = (self.stun_until > t) & (pos[:, 2] < STUN_MIN_Z)
        self.stun_until[low] = t
        return self.stun_until > t

    def slowed(self, t: float) -> np.ndarray:
        """Return which drones are slowed."""
        return self.slow_until > t

    def slow_dvel(self, t: float, vel: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return the velocity changes that limit slowed drones in mask to SLOW_SPEED."""
        dvel = np.zeros_like(vel, dtype=np.float32)
        speed = np.linalg.norm(vel[:, :2], axis=-1)
        fast = self.slowed(t) & mask & (speed > SLOW_SPEED)
        dvel[fast, :2] = -vel[fast, :2] * (1 - SLOW_SPEED / speed[fast, None])
        return dvel

    def clear(self, ranks: np.ndarray):
        """End the stuns of drones, e.g., when they respawn."""
        self.stun_until[ranks] = 0.0

    def finish(self, rank: int):
        """Remove the item and all effects of a player who finished, and shells chasing them."""
        self.finished.add(int(rank))
        self.held[rank] = None
        for shell in self.projectiles:
            if shell.get("target") == rank:
                shell["gone"] = True
        self.stun_until[rank] = self.slow_until[rank] = self.ink_until[rank] = 0.0

    def _hit(self, target: int, owner: int, t: float, kind: str, pos: np.ndarray, stun: float):
        self.stun_until[target] = max(self.stun_until[target], t + stun)
        self.flash[target] = (t + FLASH_TIME, ITEM_COLORS[kind])
        text = f"{ITEM_NAMES[kind]} from {self.names[owner]}!"
        self.alert[target] = (t + ALERT_TIME, text, ITEM_COLORS[kind])
        self.blasts.append((t, target, pos.copy(), 2.0))

    def update(
        self,
        t: float,
        dt: float,
        pos: np.ndarray,
        places: np.ndarray,
        racing: np.ndarray,
        n_passed: np.ndarray,
        route: np.ndarray,
    ) -> list[tuple[str, int, int]]:
        """Pick up items, move the shells and hit drones.

        Args:
            t: The race time.
            dt: The race time since the last update.
            pos: The drone positions.
            places: The place of each drone.
            racing: Which drones race, i.e., did not finish and are not respawning.
            n_passed: The number of gates each drone has passed.
            route: The points before and after each gate pass of the race, shape (n_passes, 2, 3).

        Returns:
            The pickups and hits as (kind, drone, other drone or -1).
        """
        events = []
        for rank in np.flatnonzero(racing):
            if self.held[rank] is not None or not len(self.boxes):
                continue
            rel = self.boxes - pos[rank]
            near = (np.linalg.norm(rel[:, :2], axis=-1) < ITEM_BOX_PICKUP[0]) & (
                np.abs(rel[:, 2]) < ITEM_BOX_PICKUP[1]
            )
            ready = np.flatnonzero(near & (self.box_back <= t))
            if ready.size:
                self.box_back[ready[0]] = t + ITEM_BOX_RESPAWN
                self.held[rank] = self.roll(int(places[rank]), t)
                self.held_since[rank] = t
                self.uses[rank] = TRIPLE_MUSHROOMS if self.held[rank] == "triple_mushroom" else 1
                events.append(("pickup", int(rank), -1))
        alive = []
        for shell in self.projectiles:
            if shell["kind"] in ("blue_shell", "red_shell"):
                if t > shell["until"]:
                    continue
                if shell["kind"] == "blue_shell":  # The leader, who may change on the way
                    candidates = np.flatnonzero(racing)
                    candidates = candidates[candidates != shell["owner"]]
                    if not candidates.size:
                        continue
                    target = int(candidates[np.argmin(places[candidates])])
                    speed, stun = BLUE_SHELL_SPEED, BLUE_SHELL_STUN
                else:  # The player who was ahead when it was fired
                    target = shell["target"]
                    if shell["gone"]:  # Its target finished
                        continue
                    speed, stun = RED_SHELL_SPEED, RED_SHELL_STUN
                # Through the gates in the order of the race until the shell passed the last gate
                # that its target passed, then straight at the target
                step = speed * dt
                while step > 0 and shell["wp"] < 2 * min(int(n_passed[target]), len(route)):
                    to = route[shell["wp"] // 2, shell["wp"] % 2] - shell["pos"]
                    dist = float(np.linalg.norm(to))
                    if dist <= step:
                        shell["pos"], step = shell["pos"] + to, step - dist
                        shell["wp"] += 1
                    else:
                        shell["pos"], step = shell["pos"] + to / dist * step, 0.0
                if step > 0:
                    to = pos[target] - shell["pos"]
                    dist = float(np.linalg.norm(to))
                    if dist < SHELL_HIT_RADIUS + step:
                        if racing[target]:
                            self._hit(target, shell["owner"], t, shell["kind"], pos[target], stun)
                            events.append((shell["kind"], target, shell["owner"]))
                            continue
                    else:
                        shell["pos"] = shell["pos"] + to / dist * step
            else:
                if t > shell["until"]:
                    continue
                start = shell["pos"]
                shell["pos"] = start + shell["vel"] * dt
                # Closest distance of each drone to the shell's path in this update
                seg = shell["pos"] - start
                k = np.clip(((pos - start) @ seg) / max(seg @ seg, 1e-9), 0.0, 1.0)
                dist = np.linalg.norm(start + k[:, None] * seg - pos, axis=-1)
                hits = np.flatnonzero((dist < SHELL_HIT_RADIUS) & racing)
                hits = hits[hits != shell["owner"]]
                if hits.size:
                    target = int(hits[0])
                    self._hit(target, shell["owner"], t, shell["kind"], pos[target], shell["stun"])
                    events.append((shell["kind"], target, shell["owner"]))
                    continue
            alive.append(shell)
        self.projectiles = alive
        self.blasts = self.blasts[-10:]
        self.strikes = [s for s in self.strikes if t - s[0] < 0.4]
        return events

    def use(
        self,
        rank: int,
        t: float,
        pos: np.ndarray,
        quat: np.ndarray,
        places: np.ndarray,
        racing: np.ndarray,
        n_passed: np.ndarray,
    ) -> str | None:
        """Use the item of a player, and return it. The race applies mushrooms and rockets.

        Only players that an item affects see it, e.g., in an alert with the player who used it. A
        triple mushroom is a mushroom that the player keeps until they used all of them.
        """
        item = self.held[rank]
        if item is None or not racing[rank]:
            return None
        self.uses[rank] -= 1
        if item == "triple_mushroom":
            item = "mushroom"
        if self.uses[rank] > 0:
            self.held_since[rank] = t  # Bots use the next one 2s later
        else:
            self.held[rank] = None
        others = np.flatnonzero(racing)
        others = others[others != rank]
        heading = _heading(quat[rank])
        name = self.names[rank]
        if item == "mushroom":  # Speeding off also wipes off squid ink, like in Mario Kart
            self.flash[rank] = (t + FLASH_TIME, (120, 60, 0))
            self.ink_until[rank] = 0.0
        elif item == "rocket":
            self.flash[rank] = (t + FLASH_TIME, (140, 70, 0))
            self.alert[rank] = (t + ALERT_TIME, "ROCKET!", ITEM_COLORS["rocket"])
        ahead = others[places[others] < places[rank]]
        if item == "red_shell" and not ahead.size:
            item = "green_shell"  # Nobody to chase in first place, so it flies straight
        if item == "green_shell":
            self.projectiles.append(
                {
                    "kind": item,
                    "owner": rank,
                    "pos": pos[rank] + 0.35 * heading,
                    "vel": GREEN_SHELL_SPEED * heading,
                    "until": t + GREEN_SHELL_TIME,
                    "stun": GREEN_SHELL_STUN,
                }
            )
        elif item in ("blue_shell", "red_shell"):
            shell = {
                "kind": item,
                "owner": rank,
                "pos": pos[rank] + (0.35 * heading if item == "red_shell" else [0, 0, 0.5]),
                "wp": 2 * int(n_passed[rank]),  # Next point of the route, 2 per gate pass
                "until": t + (25.0 if item == "blue_shell" else 12.0),
            }
            if item == "red_shell":  # Locks on the next player ahead
                shell["target"] = int(ahead[np.argmax(places[ahead])])
                shell["gone"] = False
            self.projectiles.append(shell)
        elif item == "lightning":
            for other in others:
                self.stun_until[other] = max(self.stun_until[other], t + LIGHTNING_STUN)
                self.slow_until[other] = t + LIGHTNING_STUN + LIGHTNING_SLOW_TIME
                self.flash[other] = (t + FLASH_TIME, (255, 240, 120))
                text = f"LIGHTNING from {name}!"
                self.alert[other] = (t + ALERT_TIME, text, ITEM_COLORS["lightning"])
                self.strikes.append((t, int(other)))
        elif item == "squid":
            for other in ahead if ahead.size else others:
                self.ink_until[other] = t + SQUID_TIME
                self.ink[int(other)] = (int(self.rng.integers(2**31)), (0, 0), None)
                self.alert[other] = (t + ALERT_TIME, f"SQUID from {name}!", ITEM_COLORS["squid"])
        return item

    def geoms(self, t: float, pos: np.ndarray) -> tuple[list, list[tuple[int, tuple]]]:
        """Return the geoms of boxes, shells and strikes, and the auras of slowed drones.

        Geoms are (type, size, position, rotation matrix, rgba, emission), or ("connector", width,
        start, end, rgba, emission) for capsules. Auras are (drone, geom), which the drone's own
        FPV view leaves out.
        """
        geoms = []
        spin = R.from_euler("zx", [2.0 * t, 0.6]).as_matrix().flatten()
        size = np.full(3, ITEM_BOX_SIZE)
        for i in np.flatnonzero(self.box_back <= t):
            rgb = colorsys.hsv_to_rgb((0.25 * t + 0.13 * i) % 1.0, 0.65, 1.0)
            rgba = np.array([*rgb, 0.8], dtype=np.float32)
            geoms.append((mujoco.mjtGeom.mjGEOM_BOX, size, self.boxes[i], spin, rgba, 0.4))
        eye = np.eye(3).flatten()
        for shell in self.projectiles:
            rgba = np.array([*np.array(ITEM_COLORS[shell["kind"]]) / 255, 1.0], dtype=np.float32)
            radius = {"blue_shell": 0.12, "red_shell": 0.11}.get(shell["kind"], 0.1)
            size = np.array([radius, 0, 0])
            geoms.append((mujoco.mjtGeom.mjGEOM_SPHERE, size, shell["pos"], eye, rgba, 0.5))
        bolt = np.array([1.0, 0.95, 0.4, 1.0], dtype=np.float32)
        for t_strike, drone in self.strikes:
            rng = np.random.default_rng(int(t_strike * 1000) + drone)
            points = pos[drone] + np.column_stack(
                [rng.uniform(-0.25, 0.25, 6), rng.uniform(-0.25, 0.25, 6), np.linspace(5, 0, 6)]
            )
            points[-1] = pos[drone]
            for a, b in zip(points[:-1], points[1:]):
                geoms.append(("connector", 0.035, a, b, bolt, 1.0))
        auras = []
        aura = np.array([1.0, 0.85, 0.1, 0.3], dtype=np.float32)
        for drone in np.flatnonzero(self.slowed(t)):
            auras.append(
                (int(drone), (mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.22, 0, 0]), pos[drone], eye, aura, 0.3))
            )
        return geoms, auras

    def draw(self, panel: pygame.Surface, rank: int, t: float, font, big_font):
        """Draw the effects on a player's view and the item they hold."""
        w, h = panel.get_size()
        if self.slowed(t)[rank]:
            panel.fill((45, 40, 0), special_flags=pygame.BLEND_RGB_ADD)
        if self.ink_until[rank] > t and rank in self.ink:
            seed, size, surf = self.ink[rank]
            if surf is None or size != (w, h):
                surf = _ink_surface((w, h), np.random.default_rng(seed))
                self.ink[rank] = (seed, (w, h), surf)
            surf.set_alpha(int(255 * min(1.0, (self.ink_until[rank] - t) / SQUID_FADE)))
            panel.blit(surf, (0, 0))
        until, color = self.flash[rank]
        if until > t:
            k = min((until - t) / FLASH_TIME, 1.0)
            flash = tuple(min(int(c * k), 255) for c in color)
            panel.fill(flash, special_flags=pygame.BLEND_RGB_ADD)
        until, text, color = self.alert[rank]
        if until > t:
            label = _text(big_font, text, color, "black")
            panel.blit(label, ((w - label.get_width()) // 2, int(0.3 * h)))
        if self.stun_until[rank] > t:
            label = _text(font, "MOTORS OFF", (255, 80, 80), "black")
            panel.blit(label, ((w - label.get_width()) // 2, int(0.3 * h) + 50))
        item = self.held[rank]
        if item is not None:
            dark = item in ("lightning", "squid", "rocket")
            name = ITEM_NAMES[item] + (f" x{self.uses[rank]}" if item == "triple_mushroom" else "")
            text = _text(font, f"B  {name}", "black" if dark else "white")
            box = text.get_rect().inflate(20, 12)
            box.bottomright = (w - 8, h - 8)
            pygame.draw.rect(panel, ITEM_COLORS[item], box, border_radius=8)
            pygame.draw.rect(panel, "black", box, 2, border_radius=8)
            panel.blit(text, text.get_rect(center=box.center))


class EngineSound:
    """Engine sounds of all drones, mixed into one stream that we synthesize a few frames ahead.

    Each drone buzzes with a pitch and volume that rise with its thrust, so stunned drones with
    their motors off fall quiet. Drones are slightly detuned against each other.
    """

    def __init__(self, n_drones: int, volume: float, chunk: float = 0.06):
        """Open the audio output. Raises pygame.error without an audio device."""
        pygame.mixer.quit()
        pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
        self.rate, _, self.channels = pygame.mixer.get_init()
        self.channel = pygame.mixer.Channel(0)
        self.n = round(chunk * self.rate)
        self.volume = volume
        self.detune = 1 + 0.035 * (np.arange(n_drones) - (n_drones - 1) / 2)
        self.phase = np.zeros(n_drones)
        self.freq = np.full(n_drones, 120.0)
        self.amp = np.zeros(n_drones)
        self.rng = np.random.default_rng()

    def _chunk(self, freq: np.ndarray, amp: np.ndarray) -> pygame.mixer.Sound:
        # Ramp pitch and volume from the last chunk, which avoids clicks
        ramp = np.linspace(0, 1, self.n, endpoint=False)[:, None]
        f = self.freq + (freq - self.freq) * ramp
        a = self.amp + (amp - self.amp) * ramp
        phase = self.phase + np.cumsum(2 * np.pi * f / self.rate, axis=0)
        self.phase = phase[-1] % (2 * np.pi)
        self.freq, self.amp = freq, amp
        # A buzz of the first harmonics, which sounds like small propellers
        wave = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.33 * np.sin(3 * phase)
        wave += 0.25 * np.sin(4 * phase) + 0.15 * self.rng.standard_normal(phase.shape)
        mix = (a * wave).sum(axis=1) * self.volume / np.sqrt(len(self.freq))
        samples = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
        if self.channels > 1:
            samples = np.repeat(samples[:, None], self.channels, axis=1)
        return pygame.mixer.Sound(buffer=samples.tobytes())

    def update(self, thrust: np.ndarray, active: np.ndarray):
        """Keep the next chunk queued for drones with thrust from 0 to 1, silent if not active."""
        thrust = np.clip(thrust, 0.0, 1.0)
        freq = (110.0 + 230.0 * thrust) * self.detune
        amp = np.where(active, 0.2 + 0.8 * thrust, 0.0)
        if not self.channel.get_busy():
            self.channel.play(self._chunk(freq, amp))
        if self.channel.get_queue() is None:
            self.channel.queue(self._chunk(freq, amp))

    def stop(self):
        """Stop the sound."""
        self.channel.stop()


class ItemSounds:
    """Sounds of items, synthesized once, which play on top of the engine sounds.

    Lightning thunders, squids splat, mushrooms and rockets whoosh, shells fly off with a pop, blue
    shells whine like a siren, hits thud and item boxes chime.
    """

    def __init__(self, volume: float):
        """Create the sounds for the open mixer of EngineSound."""
        self.rate, _, self.channels = pygame.mixer.get_init()
        pygame.mixer.set_num_channels(16)
        pygame.mixer.set_reserved(1)  # Channel 0 streams the engines
        self.rng = np.random.default_rng(7)
        loud = {"pickup": 0.35, "hit": 0.8}
        self.sounds = {
            name: self._sound(wave, volume * loud.get(name, 1.0))
            for name, wave in (
                ("lightning", self._thunder()),
                ("squid", self._splat()),
                ("mushroom", self._whoosh(0.35, 220.0, 900.0)),
                ("rocket", self._roar()),
                ("green_shell", self._pop(320.0)),
                ("red_shell", self._pop(420.0)),
                ("blue_shell", self._siren()),
                ("hit", self._thud()),
                ("pickup", self._chime()),
            )
        }

    def play(self, name: str):
        """Play a sound, e.g., an item's name, if there is one."""
        if name in self.sounds:
            self.sounds[name].play()

    def _t(self, duration: float) -> np.ndarray:
        return np.arange(round(duration * self.rate)) / self.rate

    def _lowpass(self, x: np.ndarray, cutoff: float) -> np.ndarray:
        import scipy.signal

        b, a = scipy.signal.butter(2, cutoff / (self.rate / 2))
        return scipy.signal.lfilter(b, a, x)

    def _bandpass(self, x: np.ndarray, low: float, high: float) -> np.ndarray:
        import scipy.signal

        b, a = scipy.signal.butter(2, [low / (self.rate / 2), high / (self.rate / 2)], "band")
        return scipy.signal.lfilter(b, a, x)

    def _chirp(self, t: np.ndarray, f0: float, f1: float) -> np.ndarray:
        """A sine whose pitch slides from f0 to f1, exponentially."""
        f = f0 * (f1 / f0) ** (t / t[-1])
        return np.sin(2 * np.pi * np.cumsum(f) / self.rate)

    def _thunder(self) -> np.ndarray:
        """A sharp crack, then a rolling rumble."""
        t = self._t(2.2)
        noise = self.rng.standard_normal(t.size)
        crack = self._bandpass(noise, 800.0, 6000.0) * np.exp(-t / 0.05)
        rumble = self._lowpass(noise, 180.0)
        rolls = sum(np.exp(-(((t - c) / w) ** 2)) for c, w in ((0.15, 0.2), (0.6, 0.3), (1.2, 0.4)))
        rumble *= rolls * np.exp(-t / 1.2) * np.clip(t / 0.03, 0, 1)
        return 0.8 * crack / np.abs(crack).max() + rumble / np.abs(rumble).max()

    def _splat(self) -> np.ndarray:
        """A wet splat with a sinking blop and a few bubbles."""
        t = self._t(0.6)
        noise = self.rng.standard_normal(t.size)
        splat = self._bandpass(noise, 300.0, 2500.0) * np.exp(-t / 0.07)
        blop = self._chirp(t, 520.0, 110.0) * np.exp(-t / 0.15)
        bubbles = sum(
            self._chirp(t, f, 2.2 * f) * np.exp(-(((t - c) / 0.025) ** 2))
            for c, f in ((0.22, 600.0), (0.31, 800.0), (0.38, 700.0))
        )
        return splat / np.abs(splat).max() + 0.9 * blop + 0.5 * bubbles

    def _whoosh(self, duration: float, f0: float, f1: float) -> np.ndarray:
        """A rising whoosh, like speeding up."""
        t = self._t(duration)
        env = np.sin(np.pi * t / t[-1]) ** 2
        noise = self._bandpass(self.rng.standard_normal(t.size), 500.0, 4000.0)
        return env * (0.7 * self._chirp(t, f0, f1) + 0.6 * noise / np.abs(noise).max())

    def _roar(self) -> np.ndarray:
        """A rocket ignites and roars off."""
        t = self._t(1.3)
        noise = self._lowpass(self.rng.standard_normal(t.size), 900.0)
        env = np.clip(t / 0.08, 0, 1) * np.exp(-t / 0.6)
        return env * (noise / np.abs(noise).max() + 0.5 * self._chirp(t, 90.0, 240.0))

    def _pop(self, f: float) -> np.ndarray:
        """A shell flies off: a short pop and whoosh."""
        t = self._t(0.35)
        noise = self._bandpass(self.rng.standard_normal(t.size), 400.0, 3000.0)
        return self._chirp(t, f, 1.8 * f) * np.exp(-t / 0.08) + 0.4 * noise / np.abs(
            noise
        ).max() * np.exp(-t / 0.12)

    def _siren(self) -> np.ndarray:
        """The whine of a blue shell, wobbling up and down."""
        t = self._t(1.4)
        f = 760.0 + 260.0 * np.sin(2 * np.pi * 5.0 * t)
        env = np.clip(t / 0.1, 0, 1) * np.clip((t[-1] - t) / 0.3, 0, 1)
        return env * np.sin(2 * np.pi * np.cumsum(f) / self.rate)

    def _thud(self) -> np.ndarray:
        """Something hit a drone."""
        t = self._t(0.4)
        noise = self._lowpass(self.rng.standard_normal(t.size), 1200.0)
        return self._chirp(t, 110.0, 45.0) * np.exp(-t / 0.12) + 0.5 * noise / np.abs(
            noise
        ).max() * np.exp(-t / 0.03)

    def _chime(self) -> np.ndarray:
        """An item box gives an item."""
        t = self._t(0.3)
        return sum(np.sin(2 * np.pi * f * t) * np.exp(-t / 0.1) for f in (1320.0, 1980.0)) / 2

    def _sound(self, wave: np.ndarray, volume: float) -> pygame.mixer.Sound:
        wave = wave / max(np.abs(wave).max(), 1e-9) * volume
        fade = np.clip(np.arange(wave.size)[::-1] / (0.01 * self.rate), 0, 1)  # No click at the end
        samples = (np.clip(wave * fade, -1, 1) * 32767).astype(np.int16)
        if self.channels > 1:
            samples = np.repeat(samples[:, None], self.channels, axis=1)
        return pygame.mixer.Sound(buffer=np.ascontiguousarray(samples).tobytes())


def _add_item_geoms(scene: mujoco.MjvScene, geoms: list):
    """Add geoms from Items.geoms to a scene."""
    for geom in geoms:
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        if geom[0] == "connector":
            _, width, a, b, rgba, emission = geom
            capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
            mujoco.mjv_initGeom(g, capsule, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
            mujoco.mjv_connector(g, capsule, width, a, b)
        else:
            geom_type, size, pos, mat, rgba, emission = geom
            mujoco.mjv_initGeom(g, geom_type, size, pos, mat, rgba)
        g.emission = emission
        scene.ngeom += 1


def _set_lights(model: mujoco.MjModel, light: dict):
    """Set the headlight and the first light of the model."""
    model.vis.headlight.ambient[:] = light["head_ambient"]
    model.vis.headlight.diffuse[:] = light["head_diffuse"]
    model.vis.headlight.specular[:] = light["head_specular"]
    if model.nlight:
        model.light_dir[0] = np.array(light["dir"]) / np.linalg.norm(light["dir"])
        model.light_diffuse[0] = light["diffuse"]
        model.light_ambient[0] = light["ambient"]
        model.light_specular[0] = light["specular"]


def _dodge_look(model: mujoco.MjModel, dark: bool = False, theme: dict | None = None) -> np.ndarray:
    """Apply the DODGE or dark look and return the gate arrow color, see DODGE_FLOOR.

    The dark look takes its floor, sky and lights from a theme of THEMES, by default "dark".
    """
    theme = theme or THEMES["dark"]
    fill = DARK_FLOOR_FILL if dark else DODGE_FLOOR["fill"]
    sky = theme["sky"] if dark else DODGE_SKY
    if dark and theme["floor"] is not None:
        _recolor_floor(model, theme["floor"])
    import scipy.ndimage

    # Floor: one tile with a soft + in its center. The dark look keeps crazyflow's floor
    if not dark:
        tex = model.texture("groundplane").id
        h, w, nc = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
        tile = DODGE_FLOOR["tile"]
        x = np.abs((np.arange(w) + 0.5) / w - 0.5)[None, :] * tile  # m from the tile center
        y = np.abs((np.arange(h) + 0.5) / h - 0.5)[:, None] * tile
        arm, half = DODGE_FLOOR["arm"], DODGE_FLOOR["stroke"] / 2
        plus = ((x <= arm) & (y <= half)) | ((y <= arm) & (x <= half))
        sigma = (DODGE_FLOOR["blur"] * h / tile, DODGE_FLOOR["blur"] * w / tile)
        plus = scipy.ndimage.gaussian_filter(plus.astype(np.float32), sigma, mode="wrap")[..., None]
        rgb = (1 - plus) * np.array(fill) + plus * np.array(DODGE_FLOOR["mark"])
        data = model.tex_data[model.tex_adr[tex] : model.tex_adr[tex] + h * w * nc].reshape(h, w, nc)
        data[..., :3] = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
        floor = model.material("groundplane").id
        model.mat_texrepeat[floor] = [1 / tile, 1 / tile]  # With texuniform, repeats per m
        model.mat_texuniform[floor] = True
        model.mat_reflectance[floor], model.mat_specular[floor], model.mat_shininess[floor] = 0, 0.05, 0.1
    # Sky: from the horizon color up to the top color, with the theme's clouds, stars and suns
    _paint_sky(model, sky)
    if dark and theme.get("hide_floor"):  # Group 3 is hidden by default, collisions stay
        model.geom_group[model.geom("floor").id] = 3
    light = dict(DODGE_LIGHT)
    if dark:
        light["head_ambient"] = theme["head_ambient"]
        light["diffuse"] = tuple(theme["sun"] * c for c in DODGE_LIGHT["diffuse"])
        light["specular"] = tuple(theme["sun"] * c for c in DODGE_LIGHT["specular"])
    _set_lights(model, light)
    model.vis.rgba.fog[:] = [*sky["horizon"], 1.0]  # The floor fades into the horizon
    fog = theme.get("fog", DODGE_FOG) if dark else DODGE_FOG
    model.vis.map.fogstart = fog[0] / model.stat.extent
    model.vis.map.fogend = fog[1] / model.stat.extent
    return np.array(STUDIO_GATE_ARROW, dtype=np.float32)


def _style_model(
    model: mujoco.MjModel,
    drone_colors: list[tuple[int, int, int]],
    gate_sequence: np.ndarray,
    gate_directions: np.ndarray,
):
    """Color the propellers and prop guards in the player colors and make the gate exits white.

    Drones enter a gate through its green side and leave through its white side, on which the
    white marks of the green side are gray. That is the front
    for gates passed forward, and the back for gates passed in reverse, e.g., the second gate of a
    split-S. This only changes the rendering. It must run before creating renderers, which upload
    the textures once.

    Args:
        model: The MuJoCo model.
        drone_colors: The RGB color of each drone.
        gate_sequence: The gate ID of each entry in the gate order.
        gate_directions: The passing direction of each entry in the gate order, 1 or -1.
    """
    for geom in range(model.ngeom):
        if model.geom_group[geom] == 3:  # Collision geoms are not rendered
            continue
        body = model.body(model.geom_bodyid[geom]).name
        is_mesh = model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        mesh = model.mesh(model.geom_dataid[geom]).name if is_mesh else ""
        if body.startswith("prop") or (body.startswith("drone:") and mesh.startswith("prop-guard")):
            rank = int(body.rsplit(":", 1)[1])
            model.geom_matid[geom] = -1
            model.geom_rgba[geom] = [*(np.array(drone_colors[rank]) / 255), 1.0]
    # The front and back of a gate share one material per side, and all gates have the same
    # textures. So entries use the materials of gate 0, and exits those of gate 1, which we make
    # white with gray marks
    n_gates = sum(model.body(i).name.startswith("gate:") for i in range(model.nbody))
    if n_gates < 2:
        return
    gate_sequence, gate_directions = np.asarray(gate_sequence), np.asarray(gate_directions)
    for side in ("top", "bottom", "left", "right"):
        tex = model.texture(f"gate_texture_{side}:1").id
        h, w, nc = model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex]
        data = model.tex_data[model.tex_adr[tex] : model.tex_adr[tex] + h * w * nc]
        data = data.reshape(h, w, nc)
        gray = data[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        # Whiteness from the green background (brightness 139) to the white marks (240) blends
        # white into gray, which keeps the smooth edges of the marks
        t = np.clip((gray - 139.0) / (240.0 - 139.0), 0.0, 1.0)[..., None]
        marks = np.broadcast_to(np.array(GATE_BACK_MARKS, dtype=np.float32), (h, w, 3)).copy()
        if side in ("top", "bottom"):  # The TUM logo in the middle is TUM blue
            logo = slice(int(0.38 * w), int(0.62 * w))  # The checkers are further out
            marks[:, logo] = np.array(TUM_BLUE, dtype=np.float32)
        rgb = (1 - t) * 255.0 + t * marks
        data[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        colored = model.material(f"gate_mat_{side}:0").id
        grey = model.material(f"gate_mat_{side}:1").id
        for gate in range(n_gates):
            # Gates passed in both directions take the direction they are passed in most often
            reverse = gate_directions[gate_sequence == gate].sum() < 0
            front, back = (grey, colored) if reverse else (colored, grey)
            model.geom_matid[model.geom(f"front_{side}:{gate}").id] = front
            model.geom_matid[model.geom(f"back_{side}:{gate}").id] = back


def _arrow_polygon(origin: np.ndarray, direction: np.ndarray, size: float) -> list:
    """Return the corners of an arrow at `origin` whose tip points along the unit `direction`."""
    right = np.array([-direction[1], direction[0]])
    # Corners as (right, back) in units of size, with the tip at the front
    shape = [(0.0, -1.0), (0.6, 0.55), (0.0, 0.2), (-0.6, 0.55)]
    return [tuple(origin + size * (a * right - b * direction)) for a, b in shape]


def _pick_highlights(
    times: np.ndarray,
    places: np.ndarray,
    n_passed: np.ndarray,
    speeds: np.ndarray,
    finish_times: np.ndarray,
    crashes: list[tuple[float, int, np.ndarray, float]],
    names: list[str],
    n_gates: int,
    clip_len: float,
    n_overtakes: int,
    n_gate_passes: int,
    n_crashes: int,
    n_streaks: int = 0,
    n_clean: int = 0,
    breaks: list[tuple[float, int]] | None = None,
) -> list[tuple[float, float, int, str]]:
    """Pick the best moments of a race: overtakes, gate streaks, fast gate passes, crashes and the win.

    Places are compared once per second, so drones that swap places back and forth within a second
    do not count as overtakes. Overtakes for better places rank higher, streaks with more gates in
    less time rank higher, and gate passes and crashes at higher speed rank higher. Each player has
    at most one streak. Clips do not overlap.

    Args:
        times: The race time of each recorded frame with shape (T,).
        places: The place of each drone in each recorded frame with shape (T, n_drones).
        n_passed: The number of gates each drone passed in each recorded frame (T, n_drones).
        speeds: The speed of each drone in each recorded frame with shape (T, n_drones).
        finish_times: The finish time of each drone, NaN if it did not finish.
        crashes: The crashes as (race time, drone, position, speed).
        names: The name of each player.
        n_gates: The number of gates of one lap.
        clip_len: The length of a clip in s of race time.
        n_overtakes: The most overtakes to show.
        n_gate_passes: The most gate passes to show.
        n_crashes: The most crashes to show.
        n_streaks: The most streaks, i.e., many gates within STREAK_TIME, to show.
        n_clean: The most clean runs to show, i.e., at least CLEAN_MIN_GATES gates in a row without
            a break at a mean speed of at least CLEAN_MIN_SPEED.
        breaks: The times that end clean runs as (race time, drone), e.g., crashes and resets. By
            default the crashes.

    Returns:
        The clips as (start time, end time, drone to follow, caption), in the order to show them.
    """
    if finish_times[~np.isnan(finish_times)].size:
        winner = int(np.nanargmin(finish_times))
        end = float(finish_times[winner])
        final = (max(end - clip_len, times[0]), end, winner, f"{names[winner]} wins in {end:.2f} s!")
    else:
        leader = int(np.argmin(places[-1]))
        final = (max(times[-1] - clip_len, times[0]), times[-1], leader, f"{names[leader]} leads")
    samples = np.unique(np.searchsorted(times, np.arange(times[0], times[-1], 1.0)))
    overtakes = []
    for a, b in zip(samples[:-1], samples[1:]):
        for drone in np.flatnonzero(places[b] < places[a]):
            if finish_times[drone] <= times[b]:  # Finished drones only move up by others crashing
                continue
            place = int(places[b, drone])
            passed = np.flatnonzero(places[a] == place)
            caption = f"{names[drone]} takes {_ordinal(place)}"
            caption += f" from {names[passed[0]]}" if passed.size else ""
            overtakes.append((place, float(times[b]) - 0.6 * clip_len, int(drone), caption))
    streaks = []
    for drone in range(n_passed.shape[1]):
        steps = np.diff(n_passed[:, drone])
        pass_times = np.repeat(times[1:], np.maximum(steps, 0))  # Gates passed in one frame repeat
        best = None
        for i, t_first in enumerate(pass_times):
            j = int(np.searchsorted(pass_times, t_first + STREAK_TIME, side="right")) - 1
            count, duration = j - i + 1, float(pass_times[j] - t_first)
            if count >= MIN_STREAK and (best is None or (-count, duration) < best[:2]):
                best = (-count, duration, float(t_first))
        if best is not None:
            count, duration, t_first = -best[0], best[1], best[2]
            caption = f"{names[drone]}: {count} gates in {duration:.1f} s"
            start = t_first - (clip_len - duration) / 2  # Center the streak in its clip
            streaks.append(((-count, duration), start, drone, caption))
    cleans = []
    breaks = [(t, d) for t, d, *_ in crashes] if breaks is None else breaks
    for drone in range(n_passed.shape[1]):
        end = finish_times[drone] if not np.isnan(finish_times[drone]) else times[-1]
        bounds = [times[0], *sorted(t for t, d in breaks if d == drone and t < end), end]
        for t_a, t_b in zip(bounds[:-1], bounds[1:]):
            a = int(np.searchsorted(times, t_a, side="right"))  # First frame after the break
            b = int(np.searchsorted(times, t_b, side="left")) - 1  # Last frame before the next one
            if b <= a:
                continue
            count = int(n_passed[b, drone] - n_passed[a, drone])
            speed = float(np.mean(speeds[a : b + 1, drone]))
            if count >= CLEAN_MIN_GATES and speed >= CLEAN_MIN_SPEED:
                # The clip ends shortly after the last gate of the run, before the crash that ends it
                last = a + int(np.argmax(n_passed[a : b + 1, drone] == n_passed[b, drone]))
                caption = f"{names[drone]}: {count} gates without a crash at {speed:.1f} m/s"
                start = min(float(times[last]) - 0.75 * clip_len, float(times[b]) - clip_len)
                cleans.append(((-count, -speed), start, drone, caption))
    passes = []
    for k, drone in zip(*np.nonzero(n_passed[1:] > n_passed[:-1])):
        speed = float(speeds[k, drone])  # Just before the pass, while the drone still races
        gate = (int(n_passed[k + 1, drone]) - 1) % n_gates + 1
        caption = f"{names[drone]} through gate {gate} at {speed:.1f} m/s"
        passes.append((-speed, float(times[k + 1]) - 0.6 * clip_len, int(drone), caption))
    wrecks = [
        (-v, t - 0.6 * clip_len, d, f"{names[d]} crashes at {v:.1f} m/s") for t, d, _, v in crashes
    ]
    clips = []
    # Best places first, then earliest. Longest clean runs, longest and quickest streaks, fastest
    # gate passes and crashes first. Moments are (score, clip start, drone, caption)
    categories = (
        (sorted(overtakes), n_overtakes),
        (sorted(cleans), n_clean),
        (sorted(streaks), n_streaks),
        (sorted(passes), n_gate_passes),
        (sorted(wrecks), n_crashes),
    )
    for moments, n in categories:
        n_added = 0
        for _, start, drone, caption in moments:
            if n_added == n:
                break
            start = max(start, times[0])
            end = min(start + clip_len, times[-1])
            if all(end <= c[0] or start >= c[1] for c in clips + [final]):
                clips.append((start, end, drone, caption))
                n_added += 1
    return sorted(clips) + [final]


def _trail_segments(
    times: np.ndarray,
    positions: np.ndarray,
    k: int,
    trail_time: float,
    breaks: list[tuple[float, float, int]],
    max_segments: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the trail segments of every drone over the last `trail_time` s up to frame k.

    Trails skip disabled drones below the floor, respawns and the given time ranges of a drone.

    Args:
        times: The race time of each recorded frame with shape (T,).
        positions: The position of each drone in each recorded frame with shape (T, n_drones, 3).
        k: The recorded frame of the current time.
        trail_time: The length of the trails in s.
        breaks: Time ranges without trail as (start time, end time, drone).
        max_segments: The most segments per trail.

    Returns:
        The start and end points of the segments, their drones, and their colors, whose opacity
        falls with the age of the segment.
    """
    first = int(np.searchsorted(times, times[k] - trail_time))
    idx = np.arange(first, k + 1)[::-1][:: max(1, (k + 1 - first) // max_segments)][::-1]
    if idx.size < 2:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=int), np.zeros((0, 4))
    a, b = idx[:-1], idx[1:]
    p0, p1 = positions[a].astype(np.float64), positions[b].astype(np.float64)
    length = np.linalg.norm(p1 - p0, axis=-1)
    valid = (np.minimum(p0[..., 2], p1[..., 2]) > -0.5) & (length <= 1.0) & (length > 1e-4)
    for t_start, t_end, drone in breaks:
        if t_end >= times[a[0]] and t_start <= times[b[-1]]:
            valid[:, drone] &= ~((times[b] >= t_start) & (times[a] <= t_end))
    alpha = 0.9 * (1 - (times[k] - times[b]) / trail_time)
    seg, drones = np.nonzero(valid)
    rgb = np.array(PLAYER_COLORS, dtype=np.float32)[drones % len(PLAYER_COLORS)] / 255
    rgba = np.concatenate([rgb, alpha[seg, None].astype(np.float32)], axis=-1)
    return p0[seg, drones], p1[seg, drones], drones, rgba


def _add_trails(
    scene: mujoco.MjvScene,
    segments: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    width: float,
    skip: int = -1,
    lines: bool = False,
    max_range: float | None = None,
):
    """Add trail segments from `_trail_segments` to a scene in the colors of their drones.

    Args:
        scene: The scene to add the segments to. Its camera must be set to cull segments.
        segments: The segments from `_trail_segments`.
        width: The radius of the trail in m, or the width of lines in pixels.
        skip: A drone without trail, e.g., the one whose FPV camera we render.
        lines: Draw the trail as lines, which is cheaper than tubes.
        max_range: Skip segments behind the camera and farther away than this many m.
    """
    p0, p1, drones, rgba = segments
    keep = drones != skip
    if max_range is not None and len(drones):
        camera = scene.camera[0]
        rel = (p0 + p1) / 2 - np.asarray(camera.pos)
        keep &= rel @ np.asarray(camera.forward) > -0.5
        keep &= np.einsum("ij,ij->i", rel, rel) < max_range**2
    shape = mujoco.mjtGeom.mjGEOM_LINE if lines else mujoco.mjtGeom.mjGEOM_CAPSULE
    zeros3, zeros9 = np.zeros(3), np.zeros(9)
    for i in np.flatnonzero(keep):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, shape, zeros3, zeros3, zeros9, rgba[i])
        mujoco.mjv_connector(geom, shape, width, p0[i], p1[i])
        scene.ngeom += 1


# Layers of an explosion's fireball as (radius in m, rgb, opacity), from the smoke to the hot core
FIREBALL = (
    (0.55, (0.3, 0.28, 0.26), 0.35),
    (0.42, (0.85, 0.15, 0.03), 0.6),
    (0.3, (1.0, 0.5, 0.05), 0.75),
    (0.16, (1.0, 0.95, 0.6), 0.95),
)
N_DEBRIS = 16


def _explosion_geoms(
    crashes: list[tuple[float, int, np.ndarray, float]], t: float, low_res: bool = False
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Return the geoms of every crash that happened less than EXPLOSION_TIME s before time t.

    The fireball grows fast and fades out, while debris flies outwards and falls. The low
    resolution explosion consists of a few cubes, which is cheap enough to draw in every view
    during the race.

    Args:
        crashes: The crashes as (race time, drone, position, speed).
        t: The race time.
        low_res: Draw the explosion with few cubes instead of many spheres.

    Returns:
        The geoms as (type, size, position, rgba).
    """
    geoms = []
    layers = (FIREBALL[2], FIREBALL[3]) if low_res else FIREBALL
    n_debris = 3 if low_res else N_DEBRIS
    shape = mujoco.mjtGeom.mjGEOM_BOX if low_res else mujoco.mjtGeom.mjGEOM_SPHERE
    for i, (t_crash, _, pos, speed) in enumerate(crashes):
        age = t - t_crash
        if not 0.0 <= age <= EXPLOSION_TIME:
            continue
        f = age / EXPLOSION_TIME
        grow = 1 - (1 - f) ** 3  # Fast at first, then slower
        for j, (radius, rgb, opacity) in enumerate(layers):
            fade = (1 - f) ** (1 + j)  # The hot core fades first
            size = radius * (0.2 + 0.8 * grow) * (0.75 if low_res else 1.0)
            geoms.append((shape, np.full(3, size), pos, (*rgb, opacity * fade)))
        rng = np.random.default_rng(i)  # The same debris in every frame
        directions = rng.normal(size=(n_debris, 3)) + np.array([0.0, 0.0, 0.8])
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        debris_speed = rng.uniform(1.5, 3.0, size=(n_debris, 1)) * (1 + 0.2 * min(speed, 5.0))
        debris = pos + directions * debris_speed * age + np.array([0.0, 0.0, -4.9 * age**2])
        debris[:, 2] = np.maximum(debris[:, 2], 0.02)
        glow = (1.0, 0.6 * (1 - f) + 0.2, 0.1 * (1 - f) + 0.15, 1 - f**2)  # Sparks cool down
        size = np.full(3, 0.05 if low_res else 0.025)
        geoms += [(shape, size, p, glow) for p in debris]
    return [
        (g, size, np.asarray(p, dtype=np.float64), np.array(rgba, dtype=np.float32))
        for g, size, p, rgba in geoms
    ]


def _add_geoms(scene: mujoco.MjvScene, geoms: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]):
    """Add geoms as (type, size, position, rgba) to a scene."""
    eye = np.eye(3).flatten()
    for geom_type, size, pos, rgba in geoms:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], geom_type, size, pos, eye, rgba)
        scene.ngeom += 1


def _play_highlights(
    sim: Sim,
    clips: list[tuple[float, float, int, str]],
    times: np.ndarray,
    frames: dict[str, np.ndarray],
    positions: np.ndarray,
    crashes: list[tuple[float, int, np.ndarray, float]],
    jumps: list[tuple[float, int]],
    font: pygame.font.Font,
    title_font: pygame.font.Font,
    render_scale: float = 1.0,
    fog: bool = True,
    lamps: bool = False,
    colors: list | None = None,
) -> bool:
    """Replay the clips over the whole window, following their drone from behind.

    The clips play at HIGHLIGHT_SPEED with the recent trajectory of each drone as a fading trail.

    Args:
        sim: The simulation whose MuJoCo data we overwrite with the recorded frames.
        clips: The clips from `_pick_highlights`.
        times: The race time of each recorded frame with shape (T,).
        frames: The recorded "qpos", "mocap_pos" and "mocap_quat" of the MuJoCo data.
        positions: The position of each drone in each recorded frame with shape (T, n_drones, 3).
        crashes: The crashes as (race time, drone, position, speed), which explode.
        jumps: The respawns and resets as (race time, drone), which break the trails.
        font: The font of the captions.
        title_font: The font of the title.
        render_scale: The resolution of the 3D view relative to the window.
        fog: Whether to draw the fog.
        lamps: Whether the drones carry lamps and RGB LEDs, as at night.
        colors: The color of each drone for its LED.

    Returns:
        False if the players closed the window, True otherwise. Escape skips the highlights.
    """
    screen = pygame.display.get_surface()
    size = screen.get_size()
    render_size = tuple(max(round(n * render_scale), 1) for n in size)
    sim.mj_model.vis.global_.offwidth, sim.mj_model.vis.global_.offheight = render_size
    renderer = mujoco.Renderer(sim.mj_model, height=render_size[1], width=render_size[0])
    drone_ids = [sim.mj_model.body(f"drone:{i}").id for i in range(sim.n_drones)]
    mocap_ids = [sim.mj_model.body_mocapid[i] for i in drone_ids]
    breaks = [(t, t, drone) for t, drone in jumps]
    breaks += [(t, t + EXPLOSION_TIME, drone) for t, drone, _, _ in crashes]
    title = title_font.render("HIGHLIGHTS", True, PLACE_COLORS[1], "black")
    clock = pygame.time.Clock()
    pygame.event.clear()  # Button presses of the race do not skip the highlights
    try:
        for start, end, drone, caption in clips:
            text = font.render(caption, True, "white", "black")
            t0, camera = time.perf_counter(), None
            while (t := start + HIGHLIGHT_SPEED * (time.perf_counter() - t0)) <= end:
                k = max(int(np.searchsorted(times, t, side="right")) - 1, 0)
                for name in ("qpos", "mocap_pos", "mocap_quat"):
                    getattr(sim.mj_data, name)[:] = frames[name][k]
                for t_crash, crashed, _, _ in crashes:  # Exploding drones are gone for a while
                    if t_crash <= t <= t_crash + EXPLOSION_TIME and mocap_ids[crashed] >= 0:
                        sim.mj_data.mocap_pos[mocap_ids[crashed], 2] = -10.0
                mujoco.mj_kinematics(sim.mj_model, sim.mj_data)
                mujoco.mj_comPos(sim.mj_model, sim.mj_data)
                mujoco.mj_camlight(sim.mj_model, sim.mj_data)
                pos = sim.mj_data.xpos[drone_ids[drone]].copy()
                if pos[2] > -0.5 or camera is None:  # Disabled drones are moved below the floor
                    quat = R.from_matrix(sim.mj_data.xmat[drone_ids[drone]].reshape(3, 3)).as_quat()
                    camera = _chase_camera(pos, quat, distance=2.0, elevation=-20.0)
                renderer.update_scene(sim.mj_data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = int(fog)
                segments = _trail_segments(
                    times, positions, k, TRAIL_TIME, breaks, TRAIL_SEGMENTS["highlights"]
                )
                _add_trails(renderer.scene, segments, TRAIL_WIDTH["highlights"])
                _add_geoms(renderer.scene, _explosion_geoms(crashes, t))
                if lamps:  # The drones in view light their lamps and LEDs, the followed one first
                    drone_pos = sim.mj_data.xpos[drone_ids]
                    xmat = sim.mj_data.xmat[drone_ids].reshape(-1, 3, 3)
                    drone_quat = R.from_matrix(xmat).as_quat()
                    shown = np.flatnonzero(drone_pos[:, 2] > -0.5)  # Gone drones are below the floor
                    lamp_pos, lamp_dir = _lamp_poses(drone_pos, drone_quat)
                    dist = np.sum((drone_pos - drone_pos[drone]) ** 2, axis=-1)
                    near = sorted((int(d) for d in shown), key=lambda d: (d != drone, dist[d]))
                    _add_lamps(renderer.scene, lamp_pos, lamp_dir, near)
                    leds = _led_geoms(drone_pos, drone_quat, colors, shown)
                    _add_item_geoms(renderer.scene, [geom for _, geom in leds])
                view = pygame.image.frombuffer(renderer.render(), render_size, "RGB")
                screen.blit(pygame.transform.scale(view, size) if render_size != size else view, (0, 0))
                screen.blit(title, (16, 16))
                screen.blit(text, ((size[0] - text.get_width()) // 2, size[1] - 70))
                pygame.display.flip()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return False
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        return True
                clock.tick(60)
    finally:
        renderer.close()
    return True


def _ask_names(
    names: list[str],
    n_pads: int,
    joystick_ranks: dict[int, int],
    font: pygame.font.Font,
    title_font: pygame.font.Font,
) -> bool:
    """Let the players name themselves before the race and change `names` in place.

    Someone types a name on the keyboard, then the player it belongs to presses any button on
    their gamepad. A button press without a typed name highlights the player's row, so players see
    which one they are. Enter with an empty name starts the race.

    Args:
        names: The name of each player, with the gamepad players first.
        n_pads: The number of gamepad players.
        joystick_ranks: The player of each joystick instance id.
        font: The font of the rows.
        title_font: The font of the title.

    Returns:
        False if the players closed the window or pressed Escape, True to start the race.
    """
    screen = pygame.display.get_surface()
    width, height = screen.get_size()
    text, highlight_until = "", {}
    pygame.key.start_text_input()
    pygame.event.clear()  # Button presses so far do not name anyone
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and not text.strip():
                    pygame.key.stop_text_input()
                    pygame.event.clear()
                    return True
                if event.key == pygame.K_BACKSPACE:
                    text = text[:-1]
            elif event.type == pygame.TEXTINPUT:
                text = (text + event.text)[:MAX_NAME_LENGTH]
            elif event.type == pygame.JOYBUTTONDOWN:
                rank = joystick_ranks.get(event.instance_id)
                if rank is None:
                    continue
                if text.strip():
                    names[rank], text = text.strip(), ""
                highlight_until[rank] = time.perf_counter() + 1.5

        screen.fill("black")
        y = 30
        title = title_font.render("Who is who?", True, PLACE_COLORS[1])
        screen.blit(title, ((width - title.get_width()) // 2, y))
        y += title.get_height() + 20
        for line in (
            "Type your name, then press any button on your gamepad",
            "Press a button without a name to see which player you are",
            "Press Enter to start the race",
        ):
            hint = font.render(line, True, (180, 180, 180))
            screen.blit(hint, ((width - hint.get_width()) // 2, y))
            y += hint.get_height() + 6
        y += 20
        cursor = "_" if int(time.perf_counter() * 2) % 2 else " "
        entry = title_font.render(f"Name: {text}{cursor}", True, "white", (40, 40, 40))
        screen.blit(entry, ((width - entry.get_width()) // 2, y))
        y += entry.get_height() + 30
        row_height = max(min((height - y - 10) // max(len(names), 1), 60), 30)
        now = time.perf_counter()
        for rank, name in enumerate(names):
            color = PLAYER_COLORS[rank % len(PLAYER_COLORS)]
            kind = f"Gamepad {rank + 1}" if rank < n_pads else "Bot"
            row = font.render(f"{kind}:   {name}", True, "white")
            x = (width - 420) // 2
            if highlight_until.get(rank, 0.0) > now:
                screen.fill((90, 90, 30), (x - 50, y - 6, 520, row_height - 4))
            pygame.draw.circle(screen, color, (x - 25, y + row.get_height() // 2), 12)
            screen.blit(row, (x, y))
            y += row_height
        pygame.display.flip()
        clock.tick(30)


def _update_leaderboard(path: Path, race: dict) -> dict:
    """Add a race to the leaderboard file and return the leaderboard.

    Args:
        path: The leaderboard file, which we create if it does not exist yet.
        race: The race with its "date", "seed", "laps", "complete" flag and "results" as a list of
            {"name", "time"} from first to last place, with time None for players who did not
            finish.
    """
    try:
        board = json.loads(path.read_text())
    except (OSError, ValueError):
        board = {"races": []}
    board["races"].append(race)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(board, indent=1))
    tmp.replace(path)
    return board


def _leaderboard_lines(board: dict, race: dict, n: int) -> list[tuple[str, tuple]]:
    """Return the fastest players and the most wins of all races as colored lines.

    Each player is listed once, with their best time. Best times from the given race, i.e., new
    personal bests, are gold. Only races that ended by themselves count as wins.
    """
    best = {}  # Name -> (best time, whether it is from the given race)
    for race_ in board["races"]:
        for r in race_["results"]:
            if r["time"] is not None and (r["name"] not in best or r["time"] < best[r["name"]][0]):
                best[r["name"]] = (r["time"], race_ is race)
    lines = []
    for i, (name, (t, new)) in enumerate(sorted(best.items(), key=lambda b: b[1][0])[:n]):
        lines.append((f"{i + 1}.   {name}   {t:.2f} s", PLACE_COLORS[1] if new else "white"))
    wins = {}
    for race_ in board["races"]:
        first = race_["results"][0] if race_["results"] else None
        if race_.get("complete") and first and first["time"] is not None:
            wins[first["name"]] = wins.get(first["name"], 0) + 1
    if wins:
        ranked = sorted(wins.items(), key=lambda w: -w[1])
        text = "   ".join(f"{name} {count}" for name, count in ranked[:6])
        lines.append(("", "white"))
        lines.append((f"Wins:   {text}", (180, 180, 180)))
    return lines


def _show_results(
    lines: list[tuple[str, tuple]],
    font: pygame.font.Font,
    duration: float,
    title: str = "Results",
) -> bool:
    """Show the final results for `duration` seconds or until Escape.

    Returns:
        False if the players closed the window, True otherwise.
    """
    screen = pygame.display.get_surface()
    screen.fill("black")
    title = font.render(title, True, "white")
    y = max((screen.get_height() - (len(lines) + 1) * 60) // 2, 0)
    screen.blit(title, ((screen.get_width() - title.get_width()) // 2, y))
    for i, (line, color) in enumerate(lines):
        text = font.render(line, True, color)
        screen.blit(text, ((screen.get_width() - text.get_width()) // 2, y + 60 * (i + 1)))
    pygame.display.flip()
    t_end = time.perf_counter() + duration
    while time.perf_counter() < t_end:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        time.sleep(0.02)
    return True


def _project(camera: mujoco.MjvGLCamera, points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Project world points into pixel coordinates of a rendered view.

    Args:
        camera: The OpenGL camera of the rendered scene.
        points: The world points with shape (n, 3).
        size: The width and height of the view in pixels.

    Returns:
        The pixel coordinates with shape (n, 2), with the origin at the top left of the view.
    """
    forward, up = np.asarray(camera.forward), np.asarray(camera.up)
    right = np.cross(forward, up)
    rel = points - np.asarray(camera.pos)
    depth = rel @ forward
    x = rel @ right * camera.frustum_near / depth
    y = rel @ up * camera.frustum_near / depth
    half_height = (camera.frustum_top - camera.frustum_bottom) / 2
    # Free cameras leave the frustum width to the renderer, which keeps the pixels square
    half_width = camera.frustum_width or half_height * size[0] / size[1]
    u = (x - camera.frustum_center) / half_width
    v = (y - (camera.frustum_top + camera.frustum_bottom) / 2) / half_height
    return np.stack([(u + 1) / 2 * size[0], (1 - v) / 2 * size[1]], axis=-1)


def main(
    config: str = "multi_gamepad.toml",
    controller: str | None = None,
    control_mode: str | None = None,
    fullscreen: bool = True,
    bots: int = 0,
    claude_link: str | None = None,
    ask_names: bool = False,
    player_names: str | tuple | list | None = None,
    render_scale: float = 0.5,
    look: str = "dark",
    theme: str = "random",
    items: bool | None = None,
    sound: bool = True,
    volume: float = 0.12,
    pipeline: bool = True,
):
    """Run one race in real time and render the FPV camera of every drone.

    Args:
        config: The path to the configuration file. Assumes the file is in `config/`.
        controller: The controller file in `lsy_drone_racing/control/` for all players. If None,
            the controllers in the config are used.
        control_mode: The control mode of all drones, "state" or "attitude". Has to match the
            controllers. If None, the control mode in the config is used.
        fullscreen: Open the race in fullscreen. Otherwise, the race opens in a resizable window.
        bots: The number of bots that race against the players. Bots race after the gamepad
            players and need the attitude control mode, as they fly with the state controller.
        claude_link: A directory through which Claude pilots the bots during the race. The race
            writes its standings to state.json about every second. Claude writes command.json
            with the bots' "throttle", e.g., 1.5 for 50% faster, and a message "say" to show.
        ask_names: Let the players type their names before the race.
        pipeline: Let the GPU draw the views while the CPU runs the next physics steps, and show
            them one frame later. This hides the GPU time and raises the frame rate, but the 3D
            views lag one frame (~20ms) behind the text on top of them.
        sound: Play engine sounds of the drones.
        volume: The volume of the engine sounds from 0 to 1. They are a quiet hum by default.
        items: Place item boxes with items like in Mario Kart between the gates, see ITEMS. None
            uses `items` of the config's [env], which is on if missing.
        look: The look of the scene, "dark" for crazyflow's dark blue floor under a dark sky,
            "dodge" for the same with a light floor and sky, "studio" for a light checker floor
            and white sky, or "default" for crazyflow's dark blue floor.
        theme: The theme of the dark look, see THEMES, or "random" for a random one each race.
        render_scale: The resolution of the 3D views relative to the window, e.g., 0.5 for half
            the width and height, which we scale up. Text stays at the window resolution.
        player_names: The names of the gamepad players in gamepad order, e.g., "Alex,Hendrik".
            If None, the players have the names of the config's controllers. Players without a
            name are P1, P2, ....
    """
    config = load_config(Path(__file__).parents[1] / "config" / config)
    pygame.init()
    n_pads = pygame.joystick.get_count()
    n_players = n_pads + bots
    assert n_players > 0, "No gamepad found. Connect one gamepad per player or add bots"
    n_slots = len(config.env.track.drones)
    assert n_players <= n_slots, (
        f"Found {n_pads} gamepads and {bots} bots, but the config only has {n_slots} start positions"
    )
    config.controller = config.controller[:n_pads]
    config.env.kwargs = config.env.kwargs[:n_players]
    config.env.track.drones = config.env.track.drones[:n_players]
    freqs = {kwargs["freq"] for kwargs in config.env.kwargs}
    assert len(freqs) == 1, f"All controllers must run at the same frequency, got {freqs}"
    config.env.freq = freqs.pop()
    n_gates, n_passes = len(config.env.track.gates), len(config.env.track.gate_order)
    assert n_passes % n_gates == 0, "Each lap must pass through all gates once"
    control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
    files = [controller] * n_pads if controller else [c["file"] for c in config.controller]
    controller_classes = [load_controller(control_path / file) for file in files]

    # gymnasium.make would not forward max_episode_steps to the env, so we create it directly
    env = MultiDroneRaceEnv(
        freq=config.env.freq,
        sim_config=config.sim,
        track=config.env.track,
        sensor_range=config.env.kwargs[0]["sensor_range"],
        control_mode=control_mode or config.env.kwargs[0]["control_mode"],
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=config.env.seed,
        max_episode_steps=config.env.max_episode_steps,
    )
    env = JaxToNumpy(env)
    n_drones = env.unwrapped.sim.n_drones
    assert len(controller_classes) == n_pads, "Each gamepad player needs exactly one controller"
    assert n_drones == n_players, "Each player needs exactly one drone"
    if player_names is None:
        given = [str(c.get("name", "")) for c in config.controller]
    elif isinstance(player_names, str):
        given = player_names.split(",")
    else:
        given = [str(n) for n in player_names]
    given += [""] * (n_pads - len(given))
    names = [n.strip()[:MAX_NAME_LENGTH] or f"P{i + 1}" for i, n in enumerate(given[:n_pads])]
    names += ["CLAUDE" if bots == 1 else f"CLAUDE {i + 1}" for i in range(bots)]

    if fullscreen:  # Size (0, 0) is the size of the desktop. pygame.SCALED would draw with
        # OpenGL, whose context MuJoCo's renderer takes over, which leaves the window black
        pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
    pygame.display.set_caption("Drone race")
    font = pygame.font.Font(None, 40)
    place_font = pygame.font.Font(None, 72)
    rows = math.ceil(math.sqrt(n_drones))  # Prefer stacking wide panels over narrow columns
    cols = math.ceil(n_drones / rows)
    sim = env.unwrapped.sim
    import OpenGL.GL  # After the env, which picks MuJoCo's OpenGL platform
    renderer = None  # Created for the current window size in the loop
    gate_body_ids = [sim.mj_model.body(f"gate:{i}").id for i in range(n_gates)]
    highlight_size = np.array([0.005, *np.asarray(env.unwrapped.data.gate_size) / 2])
    highlight_rgba = np.array([1.0, 0.5, 0.0, 0.4], dtype=np.float32)
    if theme == "random":
        theme = str(np.random.choice(list(THEMES)))
    assert theme in THEMES, f"Unknown theme {theme}, use random or one of {list(THEMES)}"
    if look == "dark":
        logger.info(f"Theme: {theme}")
    lamps = look == "dark" and THEMES[theme].get("lamps", False)
    # Fog also covers the sky, which hides its clouds, stars and suns. Only the fog theme has fog
    use_fog = look != "dark" or "fog" in THEMES[theme]
    gate_arrow_rgba = _apply_look(sim.mj_model, look, theme)  # Arrow to the gate after the next
    marker_font = pygame.font.Font(None, 28)
    marker_size = np.array([0.15, 0.0, 0.0])  # Radius of the drone markers in the overhead view
    drone_colors = [PLAYER_COLORS[rank % len(PLAYER_COLORS)] for rank in range(n_drones)]

    obs, info = env.reset()
    _style_model(
        sim.mj_model, drone_colors, obs["gate_sequence"][0], obs["gate_sequence_direction"][0]
    )
    layout_seed = None  # Seed of the random track, if any
    layout = config.env.get("random_layout")
    if layout is not None and layout.get("enabled", False):
        seed = config.env.seed if config.env.seed >= 0 else int(np.random.randint(2**31))
        layout_seed = seed
        logger.info(f"Random track layout with seed {seed}")
        center = np.asarray(obs["pos"])[:, :2].mean(axis=0)
        gate_sequence = np.asarray(obs["gate_sequence"][0])
        new_gates_pos, new_gates_quat, new_obstacles_pos = _random_layout(
            config.env.track.gates, config.env.track.obstacles, gate_sequence, center, layout, seed
        )
        data = env.unwrapped.data
        gates_pos = data.gates_pos.at[0].set(new_gates_pos)
        gates_quat = data.gates_quat.at[0].set(new_gates_quat)
        obstacles_pos = data.obstacles_pos.at[0].set(new_obstacles_pos)
        data = data.replace(
            gates_pos=gates_pos,
            gates_quat=gates_quat,
            obstacles_pos=obstacles_pos,
            nominal_gates_pos=gates_pos,
            nominal_gates_quat=gates_quat,
            nominal_obstacles_pos=obstacles_pos,
        )
        # Turn all drones towards the first gate
        to_gate = new_gates_pos[gate_sequence[0], :2] - center
        quat = R.from_euler("z", math.atan2(to_gate[1], to_gate[0])).as_quat()
        quat = np.tile(quat, (n_drones, 1)).astype(np.float32)
        pos = np.asarray(obs["pos"], dtype=np.float32)
        env.unwrapped.data, obs = _respawn(data, np.ones(n_drones, dtype=bool), pos, quat)
        obs = {k: np.asarray(v[0]) for k, v in obs.items()}
    # The overhead view of finished players shows all gates, obstacles and start positions
    track_points = np.concatenate(
        [
            np.asarray(env.unwrapped.data.gates_pos[0]),
            np.asarray(env.unwrapped.data.obstacles_pos[0]),
            np.asarray(obs["pos"]),
        ]
    )
    # Pose of the A button reset: the true gate poses and the start poses
    gates_pos = np.asarray(env.unwrapped.data.gates_pos[0])
    gates_quat = np.asarray(env.unwrapped.data.gates_quat[0])
    start_pos, start_quat = np.array(obs["pos"]), np.array(obs["quat"])
    # Moving gates circle in their plane around their position
    move_amplitude = np.array(
        [g.get("move_amplitude", [0.0, 0.0, 0.0]) for g in config.env.track.gates], dtype=float
    )
    move_period = np.array([g.get("move_period", 6.0) for g in config.env.track.gates], dtype=float)
    moving_gates = np.flatnonzero(np.any(move_amplitude != 0, axis=-1))
    gate_rot = R.from_quat(gates_quat)
    # Red and blue shells fly through the gates of the race in their order and direction
    pass_gates = np.asarray(obs["gate_sequence"][0])[:n_passes].astype(int)
    pass_through = np.asarray(obs["gate_sequence_direction"][0])[:n_passes, None] * (
        gate_rot[pass_gates].apply([1.0, 0.0, 0.0])
    )
    # Player n uses the n-th gamepad. Buttons that are not buttons on a gamepad never match
    joystick_ranks = {
        pygame.joystick.Joystick(rank).get_instance_id(): rank for rank in range(n_pads)
    }
    pads = [pygame.joystick.Joystick(rank) for rank in range(n_pads)]
    buttons = []
    for rank in range(n_pads):
        layout = load_layout(rank)
        buttons.append({k: (i if kind == "b" else -1) for k, (kind, i, _) in layout.items()})
    third_person = np.zeros(n_drones, dtype=bool)
    controllers = [
        cls(obs, info | {"rank": rank}, config) for rank, cls in enumerate(controller_classes)
    ]
    controllers += [RaceBot(obs, info | {"rank": rank}, config) for rank in range(n_pads, n_drones)]
    # Players switch to state control with X. The env stays in attitude control, so we run the
    # simulation's state controller for these players and send its attitude commands to the env
    can_switch = (control_mode or config.env.kwargs[0]["control_mode"]) == "attitude"
    state_mode = np.zeros(n_drones, dtype=bool)
    assert can_switch or bots == 0, "Bots need the attitude control mode"
    state_mode[n_pads:] = True  # Bots send state commands
    if can_switch:
        state_cls = load_controller(control_path / "state_input_multi.py")
        state_ctrls = [state_cls(obs, info | {"rank": rank}, config) for rank in range(n_pads)]
        state_ctrls += controllers[n_pads:]
        mellinger_params = load_fn_params(state2attitude, sim.drone, xp=np)
        rate_cls = load_controller(control_path / "rate_input.py")
        rate_ctrls = [rate_cls(obs, info | {"rank": rank}, config) for rank in range(n_pads)]
    rate_mode = np.zeros(n_drones, dtype=bool)  # Players in rate control, like FPV acro mode
    state_cmds = np.zeros((n_drones, 16), dtype=np.float32)
    pos_err_i = np.zeros((n_drones, 3))  # Integral error of each player's state controller
    # Items. Stunned drones get the lowest thrust, and slowed state controllers a lower top speed
    thrust_min = float(np.asarray(env.action_space.low).reshape(-1, 4)[0, 3])
    base_max_speed = {}
    if can_switch:
        base_max_speed = {
            rank: ctrl.max_speed for rank, ctrl in enumerate(state_ctrls) if hasattr(ctrl, "max_speed")
        }
    lap = np.asarray(obs["gate_sequence"][0])[:n_gates]
    if items is None:
        items = bool(config.env.get("items", True))
    logger.info(f"Items {'on' if items else 'off'}")
    box_pos = _item_box_positions(gates_pos, lap) if items else np.zeros((0, 3))
    race_items = Items(n_drones, box_pos, np.random.default_rng(), names)
    item_t = 0.0  # Race time of the last item update
    thrust_max = float(np.asarray(env.action_space.high).reshape(-1, 4)[0, 3])
    engines = sfx = None
    if sound:
        try:
            engines = EngineSound(n_drones, volume)
            sfx = ItemSounds(min(1.0, 3.5 * volume))  # Items sound over the engines
        except pygame.error as e:  # No audio device
            logger.warning(f"No sounds: {e}")

    def use_item(rank: int, t: float, places: np.ndarray, racing: np.ndarray):
        """Use a player's item. A mushroom speeds up the drone and its state setpoint, a rocket
        flies the drone through the next ROCKET_GATES gates with the race bot."""
        pos, quat = np.asarray(obs["pos"]), np.asarray(obs["quat"])
        n_passed = np.asarray(obs["n_gates_passed"])
        item = race_items.use(rank, t, pos, quat, places, racing, n_passed)
        if sfx is not None and item is not None:
            # A red shell without anyone ahead flies off like a green shell, with the same sound
            sfx.play(item)
        if item == "rocket" and can_switch:
            reset_controllers(rank)
            bot = RaceBot(obs, info | {"rank": rank}, config)
            bot.max_speed, bot.min_speed, bot.max_acc = ROCKET_SPEED
            bot.lead = 1.2  # m, the setpoint may run further ahead at this speed
            # Slow down in sharp corners and line up longer before gates, or the drone overshoots
            bot.max_turn_dv, bot.pre = 1.5, 1.5
            gates = min(int(obs["n_gates_passed"][rank]) + ROCKET_GATES, n_passes)
            rockets[rank] = {
                "bot": bot, "gates": gates, "start": t, "until": t + ROCKET_TIME, "crashes": 0
            }
            logger.info(f"{names[rank]} rides a rocket")
            rocket_breaks.append((t, rank))
            return
        if item not in ("mushroom", "rocket"):  # Without state control, a rocket is a mushroom
            return
        dash = MUSHROOM_SPEED * _heading(quat[rank])
        dvel = np.zeros((n_drones, 3), dtype=np.float32)
        dvel[rank] = dash
        env.unwrapped.data = _add_velocity(env.unwrapped.data, dvel)
        obs["vel"] = obs["vel"] + dvel
        if can_switch and state_mode[rank] and hasattr(state_ctrls[rank], "_vel_des"):
            state_ctrls[rank]._vel_des = state_ctrls[rank]._vel_des + dash

    rockets = {}  # Players on a rocket: their autopilot, gates to reach and end time
    rocket_breaks = []  # (race time, drone) of rocket starts and ends, which end clean runs

    def reset_controllers(rank: int):
        """Make the controllers of a player start from the drone's state, e.g., after a respawn.

        A rocket keeps going after a crash: its autopilot plans again from the respawn.
        """
        if rank in rockets:
            rockets[rank]["bot"].reset()
        controllers[rank].reset()
        if can_switch:
            state_ctrls[rank].reset()
            if rank < n_pads:
                rate_ctrls[rank].reset()
        pos_err_i[rank] = 0.0

    for rank in range(n_drones):  # The controllers start from the drones' attitudes
        reset_controllers(rank)

    def reset_to_gates(mask: np.ndarray, obs: dict) -> dict:
        """Put the drones in mask at rest 0.5m in front of the last gate they passed."""
        pos = np.array(obs["pos"], dtype=np.float32)
        quat = np.array(obs["quat"], dtype=np.float32)
        for rank in np.flatnonzero(mask):
            pos[rank], quat[rank] = _gate_reset_pose(
                int(obs["n_gates_passed"][rank]),
                obs["gate_sequence"][rank],
                obs["gate_sequence_direction"][rank],
                gates_pos,
                gates_quat,
                start_pos[rank],
                start_quat[rank],
            )
            reset_controllers(rank)
        env.unwrapped.data, obs = _respawn(env.unwrapped.data, mask, pos, quat)
        return {k: np.asarray(v[0]) for k, v in obs.items()}

    reset_steps = np.full(n_drones, -1)  # Step at which a player's A reset happens, -1 for none
    reset_delay_steps = round(RESET_DELAY * config.env.freq)
    # Recorded frames for the highlights at the end of the race
    record = {"time": [], "places": [], "pos": [], "n_passed": [], "speed": []}
    record |= {"qpos": [], "mocap_pos": [], "mocap_quat": []}
    crashes = []  # (race time, drone, position, speed) of every crash for the highlights
    jumps = []  # (race time, drone) of every respawn and reset, which break the trails
    aborted = False  # Players ended the race early, so we skip the highlights
    actions = np.zeros(env.action_space.shape, dtype=np.float32)
    finish_times = np.full(n_drones, np.nan)
    order = np.arange(n_drones)  # Drones from first to last place
    # Compile the respawn before the race starts. Respawning no drone leaves the data unchanged
    no_drones = np.zeros(n_drones, dtype=bool)
    pos, quat = np.asarray(obs["pos"], np.float32), np.asarray(obs["quat"], np.float32)
    jax.block_until_ready(_respawn(env.unwrapped.data, no_drones, pos, quat))
    no_bump = np.zeros((n_drones, 3), dtype=np.float32)
    jax.block_until_ready(_add_velocity(env.unwrapped.data, no_bump))
    jax.block_until_ready(_set_gates_pos(env.unwrapped.data, gates_pos.astype(np.float32)))
    if ask_names:
        if not _ask_names(names, n_pads, joystick_ranks, font, place_font):
            env.close()
            pygame.quit()
            return
    logger.info(f"Players: {names}")
    link = Path(claude_link) if claude_link else None
    if link is not None:
        link.mkdir(parents=True, exist_ok=True)
        (link / "command.json").unlink(missing_ok=True)  # Commands of an earlier race
    command_mtime, next_state_write = 0.0, 0.0
    message, message_until = None, 0.0
    step, running = 0, True
    perf_keys = ("physics", "views", "effects", "render", "blit", "show")
    perf, perf_frames, perf_steps = dict.fromkeys(perf_keys, 0.0), 0, 0
    next_perf_log = time.perf_counter() + PERF_LOG_PERIOD
    t_start = time.perf_counter()
    while running:
        # Run the physics steps that are due by the wall clock, then draw one frame. Drawing all
        # views takes longer than one step on slow GPUs, which would otherwise slow down the race
        t_next = t_start + (step + 1) / config.env.freq
        if (wait := t_next - time.perf_counter()) > 0:
            time.sleep(wait)
        n_steps = int((time.perf_counter() - t_start) * config.env.freq) - step
        if n_steps > MAX_STEPS_PER_FRAME:  # Too far behind, e.g. while JAX compiles the first step
            t_start += (n_steps - MAX_STEPS_PER_FRAME) / config.env.freq
        t_physics = time.perf_counter()
        for _ in range(min(max(n_steps, 1), MAX_STEPS_PER_FRAME)):
            perf_steps += 1
            disabled = np.asarray(env.unwrapped.data.disabled_drones)[0]
            infos = [info | {"rank": rank} for rank in range(n_drones)]
            t_step = step / config.env.freq
            rocketing = np.zeros(n_drones, dtype=bool)
            rocketing[list(rockets)] = True
            slowed = race_items.slowed(t_step) & ~rocketing
            for rank, base in base_max_speed.items():
                state_ctrls[rank].max_speed = min(base, SLOW_SPEED) if slowed[rank] else base
            for rank in np.flatnonzero(~disabled):
                if rocketing[rank] or state_mode[rank]:
                    ctrl = rockets[rank]["bot"] if rocketing[rank] else state_ctrls[rank]
                    state_cmds[rank] = ctrl.compute_control(obs, infos[rank])
                    actions[rank], pos_err_i[rank] = state2attitude(
                        obs["pos"][rank],
                        obs["quat"][rank],
                        obs["vel"][rank],
                        state_cmds[rank],
                        pos_err_i[rank],
                        ctrl_freq=config.env.freq,
                        **mellinger_params,
                    )
                elif rate_mode[rank]:
                    actions[rank] = rate_ctrls[rank].compute_control(obs, infos[rank])
                else:
                    actions[rank] = controllers[rank].compute_control(obs, infos[rank])
            stunned = race_items.stunned(t_step, np.asarray(obs["pos"])) & ~disabled & ~rocketing
            if stunned.any():  # Motors off: level, with the lowest thrust
                actions[stunned, :2] = 0.0
                actions[stunned, 3] = thrust_min
                pos_err_i[stunned] = 0.0
            prev_pos, prev_vel, prev_quat = obs["pos"], obs["vel"], obs["quat"]
            if moving_gates.size:
                phase = 2 * np.pi * (step / config.env.freq) / move_period[moving_gates]
                local = move_amplitude[moving_gates] * np.stack(
                    [np.zeros_like(phase), np.sin(phase), np.cos(phase)], axis=-1
                )
                moved = gates_pos.copy()
                moved[moving_gates] += gate_rot[moving_gates].apply(local)
                env.unwrapped.data = _set_gates_pos(env.unwrapped.data, moved.astype(np.float32))
            obs, reward, terminated, truncated, info = env.step(actions)
            step += 1
            finish_times[(obs["n_gates_passed"] == n_passes) & np.isnan(finish_times)] = (
                step / config.env.freq
            )
            # Drones that came too close bounce apart
            bumpable = ~np.asarray(env.unwrapped.data.disabled_drones)[0] & np.isnan(finish_times)
            dvel = _bump_velocities(obs["pos"], obs["vel"], bumpable, BUMP_RADIUS, BUMP_SPEED)
            dvel = dvel + race_items.slow_dvel(t_step, obs["vel"] + dvel, bumpable & ~rocketing)
            if dvel.any():
                env.unwrapped.data = _add_velocity(env.unwrapped.data, dvel)
                obs["vel"] = obs["vel"] + dvel
            for rank in np.flatnonzero(~disabled & ~rocketing):
                if state_mode[rank]:
                    state_ctrls[rank].step_callback(
                        state_cmds[rank], obs, reward, terminated, truncated, infos[rank]
                    )
                elif rate_mode[rank]:
                    rate_ctrls[rank].step_callback(
                        actions[rank], obs, reward, terminated, truncated, infos[rank]
                    )
                else:
                    controllers[rank].step_callback(
                        actions[rank], obs, reward, terminated, truncated, infos[rank]
                    )

            # The env disables crashed drones, so we put them back 0.5m against their flight
            # direction
            data = env.unwrapped.data
            crashed = np.asarray(data.disabled_drones)[0] & np.isnan(finish_times)
            if crashed.any():
                idx = np.flatnonzero(crashed)
                for rank in idx:
                    speed = float(np.linalg.norm(prev_vel[rank]))
                    t_crash = step / config.env.freq
                    crashes.append((t_crash, int(rank), prev_pos[rank].copy(), speed))
                    if rank in rockets:
                        logger.info(f"{names[rank]} crashed on a rocket at {speed:.1f} m/s")
                    jumps.append((t_crash, int(rank)))
                vel = prev_vel[idx]
                back = -0.5 * vel / (np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-6)
                limit_low = np.asarray(data.pos_limit_low)
                limit_high = np.asarray(data.pos_limit_high)
                pos = np.array(prev_pos, dtype=np.float32)
                pos[idx] = np.clip(prev_pos[idx] + back, limit_low + 0.1, limit_high - 0.1)
                # Crashed drones fall a bit, but not below 0.25m unless they were already lower
                z = pos[idx, 2]
                pos[idx, 2] = np.maximum(z - CRASH_DROP, np.minimum(z, 0.25))
                yaw = R.from_quat(prev_quat[idx]).as_euler("xyz")[:, 2]
                quat = np.array(prev_quat, dtype=np.float32)
                quat[idx] = R.from_euler("z", yaw[:, None]).as_quat()
                env.unwrapped.data, obs = _respawn(data, crashed, pos, quat)
                obs = {k: np.asarray(v[0]) for k, v in obs.items()}
                race_items.clear(idx)
                for rank in idx:
                    reset_controllers(rank)  # Setpoints would steer back to the crash
                # Drones on a rocket go back to their last gate instead, where the autopilot has a
                # clear path, and their rocket goes on. In place, they could crash again and again
                on_rocket = crashed & np.isin(np.arange(n_drones), list(rockets))
                if on_rocket.any():
                    obs = reset_to_gates(on_rocket, obs)
                    for rank in np.flatnonzero(on_rocket):
                        rockets[rank]["crashes"] += 1
                        if rockets[rank]["crashes"] >= ROCKET_CRASHES:
                            logger.info(f"{names[rank]}'s rocket ended after {ROCKET_CRASHES} crashes")
                            del rockets[rank]  # reset_to_gates already reset their controllers
                            rocket_breaks.append((step / config.env.freq, int(rank)))
            reset_steps[~np.isnan(finish_times)] = -1
            due = (reset_steps >= 0) & (reset_steps <= step)
            if due.any():
                jumps.extend((step / config.env.freq, int(rank)) for rank in np.flatnonzero(due))
                obs = reset_to_gates(due, obs)
                race_items.clear(np.flatnonzero(due))
                reset_steps[due] = -1
            if truncated or not np.isnan(finish_times).any():
                break

        perf["physics"] += time.perf_counter() - t_physics
        # Sync the MuJoCo data with the sim like Sim.render(), which only renders a single camera.
        # mj_forward would raise on drones touching the floor, as drones are static mocap bodies
        env.unwrapped.data, sim.mjx_data = env.unwrapped._render_sync(
            env.unwrapped.data, sim.mjx_data
        )
        sim.mj_data.qpos[:] = np.asarray(sim.mjx_data.qpos)[0]
        sim.mj_data.mocap_pos[:] = np.asarray(sim.mjx_data.mocap_pos)[0]
        sim.mj_data.mocap_quat[:] = np.asarray(sim.mjx_data.mocap_quat)[0]
        mujoco.mj_kinematics(sim.mj_model, sim.mj_data)
        mujoco.mj_comPos(sim.mj_model, sim.mj_data)
        mujoco.mj_camlight(sim.mj_model, sim.mj_data)

        # Rank finished drones by finish time, the others by gates passed and distance to the gate
        # they have to pass next
        n_passed = np.asarray(obs["n_gates_passed"], dtype=np.int64)
        next_gate_dist = np.zeros(n_drones)
        for rank in np.flatnonzero(n_passed < n_passes):
            gate_body_id = gate_body_ids[obs["gate_sequence"][rank][n_passed[rank]]]
            next_gate_dist[rank] = np.linalg.norm(obs["pos"][rank] - sim.mj_data.xpos[gate_body_id])
        order = np.lexsort((next_gate_dist, -n_passed, np.nan_to_num(finish_times, nan=np.inf)))
        places = np.empty(n_drones, dtype=int)
        places[order] = np.arange(1, n_drones + 1)
        # Items: pick up, move shells, hit drones. Bots use their items after 2s
        t_race = step / config.env.freq
        for rank in list(rockets):  # Rockets end after their gates, at the finish or after a while
            rocket = rockets[rank]
            done = n_passed[rank] >= rocket["gates"] or t_race > rocket["until"]
            if done or not np.isnan(finish_times[rank]):
                logger.info(
                    f"{names[rank]}'s rocket ended after {t_race - rocket['start']:.1f} s at gate "
                    f"{n_passed[rank]} of {rocket['gates']}"
                )
                del rockets[rank]
                rocket_breaks.append((t_race, rank))
                reset_controllers(rank)  # The player takes over from where the rocket ended
        rocketing = np.zeros(n_drones, dtype=bool)
        rocketing[list(rockets)] = True
        # Drones on a rocket cannot be hit and do not pick up items
        racing_now = np.isnan(finish_times) & ~np.asarray(env.unwrapped.data.disabled_drones)[0]
        racing_now &= ~rocketing
        for rank in np.flatnonzero(~np.isnan(finish_times)):
            race_items.finish(rank)
        centers = np.asarray(env.unwrapped.data.gates_pos)[0][pass_gates]
        route = np.stack(
            [centers - SHELL_GATE_OFFSET * pass_through, centers + SHELL_GATE_OFFSET * pass_through],
            axis=1,
        )
        for kind, target, owner in race_items.update(
            t_race, t_race - item_t, np.asarray(obs["pos"]), places, racing_now, n_passed, route
        ):
            if kind == "pickup":
                logger.info(f"{names[target]} got a {race_items.held[target]}")
            else:
                logger.info(f"{names[owner]} hit {names[target]} with a {kind}")
            if sfx is not None:
                sfx.play("pickup" if kind == "pickup" else "hit")
        item_t = t_race
        for rank in range(n_pads, n_drones):
            if race_items.held[rank] is not None and t_race - race_items.held_since[rank] > 2.0:
                use_item(rank, t_race, places, racing_now)
        if engines is not None:
            thrust = (actions[:, 3] - thrust_min) / (thrust_max - thrust_min)
            engines.update(thrust, racing_now | rocketing)
        item_geoms, item_auras = race_items.geoms(t_race, np.asarray(obs["pos"]))
        flame = np.array([1.0, 0.45, 0.0, 0.45], dtype=np.float32)
        for rank in rockets:  # A glowing ball of fire around drones on a rocket
            sphere = mujoco.mjtGeom.mjGEOM_SPHERE
            geom = (sphere, np.array([0.28, 0, 0]), obs["pos"][rank], np.eye(3).flatten(), flame, 0.8)
            item_auras.append((rank, geom))
        if lamps:  # At night, an RGB LED on top of each drone glows in its player's color
            shown = np.isnan(finish_times) & ~np.asarray(env.unwrapped.data.disabled_drones)[0]
            led_quat = np.asarray(obs["quat"])
            item_auras += _led_geoms(obs["pos"], led_quat, drone_colors, np.flatnonzero(shown))
        record["time"].append(step / config.env.freq)
        record["places"].append(places.copy())
        record["pos"].append(np.array(obs["pos"], dtype=np.float32))
        record["n_passed"].append(np.array(obs["n_gates_passed"]))
        record["speed"].append(np.linalg.norm(obs["vel"], axis=-1))
        record["qpos"].append(sim.mj_data.qpos.copy())
        record["mocap_pos"].append(sim.mj_data.mocap_pos.copy())
        record["mocap_quat"].append(sim.mj_data.mocap_quat.copy())
        recent_times = np.array(record["time"][-400:])
        recent_pos = np.array(record["pos"][-400:])
        live_breaks = [(t, t, drone) for t, drone in jumps[-50:]]
        trails = _trail_segments(
            recent_times, recent_pos, len(recent_times) - 1, TRAIL_TIME, live_breaks,
            TRAIL_SEGMENTS["race"],
        )
        explosions = _explosion_geoms(
            crashes[-20:] + race_items.blasts, step / config.env.freq, low_res=True
        )
        statuses = []
        for rank in range(n_drones):
            if not np.isnan(finish_times[rank]):
                statuses.append(f"finished in {finish_times[rank]:.2f} s")
            else:
                lap, gate = n_passed[rank] // n_gates + 1, n_passed[rank] % n_gates + 1
                status = f"lap {lap}/{n_passes // n_gates}  gate {gate}/{n_gates}"
                status += "  STATE" if state_mode[rank] and rank < n_pads else ""
                status += "  RATE" if rate_mode[rank] else ""
                statuses.append(status + ("  ROCKET" if rank in rockets else ""))
        # The env truncates the race after max_episode_steps steps
        seconds_left = math.ceil(max(config.env.max_episode_steps - step, 0) / config.env.freq)
        time_text = f"{seconds_left // 60}:{seconds_left % 60:02d}"
        time_color = "red" if seconds_left <= 30 else "white"
        if link is not None and time.perf_counter() >= next_state_write:
            next_state_write = time.perf_counter() + 1.0
            n_crashes = np.bincount([c[1] for c in crashes], minlength=n_drones)
            speeds = np.linalg.norm(obs["vel"], axis=-1)
            state = {
                "race_time": round(step / config.env.freq, 1),
                "seconds_left": seconds_left,
                "gates_per_lap": n_gates,
                "gates_to_finish": n_passes,
                "standings": [
                    {
                        "name": names[rank],
                        "gates_passed": int(n_passed[rank]),
                        "finish_time": None
                        if np.isnan(finish_times[rank])
                        else round(float(finish_times[rank]), 2),
                        "crashes": int(n_crashes[rank]),
                        "speed": round(float(speeds[rank]), 1),
                    }
                    for rank in order
                ],
                "bot_throttle": [round(c.throttle, 2) for c in controllers[n_pads:]],
            }
            tmp = link / "state.json.tmp"
            tmp.write_text(json.dumps(state))
            tmp.replace(link / "state.json")
            command_file = link / "command.json"
            if command_file.exists() and command_file.stat().st_mtime != command_mtime:
                command_mtime = command_file.stat().st_mtime
                try:
                    command = json.loads(command_file.read_text())
                    if "throttle" in command:
                        for bot in controllers[n_pads:]:
                            bot.set_throttle(float(command["throttle"]))
                    if command.get("say"):
                        message = font.render(
                            f"CLAUDE: {command['say']}", True, CLAUDE_COLOR, "black"
                        )
                        message_until = time.perf_counter() + MESSAGE_TIME
                    logger.info(f"CLAUDE command: {command}")
                except (ValueError, TypeError) as e:  # Half written or malformed commands
                    logger.warning(f"Ignoring CLAUDE command: {e}")
        show_message = message is not None and time.perf_counter() < message_until

        screen = pygame.display.get_surface()  # Follows the window size
        panel_size = (max(screen.get_width() // cols, 1), max(screen.get_height() // rows, 1))
        render_size = tuple(max(round(n * render_scale), 1) for n in panel_size)
        # All views go into one offscreen buffer in the grid layout, which we read back once. The
        # GPU runs at its lowest clock during the race, and one readback instead of one per view
        # halves the time of the views
        grid_size = (render_size[0] * cols, render_size[1] * rows)
        if renderer is None or (renderer.width, renderer.height) != grid_size:
            if renderer is not None:
                renderer.close()
            sim.mj_model.vis.global_.offwidth, sim.mj_model.vis.global_.offheight = grid_size
            renderer = mujoco.Renderer(sim.mj_model, height=grid_size[1], width=grid_size[0])
            grid_frame = np.empty((grid_size[1], grid_size[0], 3), dtype=np.uint8)
            pending = False  # Whether the buffer holds views of the last frame to show
            overhead = _overhead_camera(
                track_points, 1.0, sim.mj_model.vis.global_.fovy, panel_size[0] / panel_size[1]
            )
        racing = np.flatnonzero(np.isnan(finish_times))
        t_views = time.perf_counter()
        if renderer._gl_context:
            renderer._gl_context.make_current()

        def show_grid():
            """Read all views from the buffer and scale them onto the screen."""
            t_render = time.perf_counter()
            full = mujoco.MjrRect(0, 0, grid_size[0], grid_size[1])
            mujoco.mjr_readPixels(grid_frame, None, full, renderer._mjr_context)
            grid_image = np.ascontiguousarray(grid_frame[::-1])  # Must outlive the view below
            perf["render"] += time.perf_counter() - t_render
            # Converting the small grid to the screen's format before scaling it up is 3x faster
            # than converting the scaled grid
            t_blit = time.perf_counter()
            view = pygame.image.frombuffer(grid_image, grid_size, "RGB").convert(screen)
            grid = screen.subsurface((0, 0, cols * panel_size[0], rows * panel_size[1]))
            pygame.transform.scale(view, grid.get_size(), grid)
            perf["blit"] += time.perf_counter() - t_blit

        if pending:  # The GPU drew these views during the physics steps, so they are ready
            show_grid()
        marker_pixels = {}  # Screen positions of the racing drones in the overhead views
        if lamps:  # At night, each racing drone lights the way ahead
            lamp_pos, lamp_dir = _lamp_poses(obs["pos"], np.asarray(obs["quat"]))
            crashed_now = np.asarray(env.unwrapped.data.disabled_drones)[0]
            lit = [int(d) for d in racing if not crashed_now[d]]
        for rank in range(n_drones):
            if not np.isnan(finish_times[rank]):
                camera = overhead  # Finished players watch the others from above the track
            elif third_person[rank]:
                camera = _chase_camera(obs["pos"][rank], obs["quat"][rank])
            else:
                camera = f"fpv_cam:{rank}"
            renderer.update_scene(sim.mj_data, camera=camera)
            # Shadows and reflections of 7 views cost more than they add during the race
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            # The fog would hide the track from the overhead view, which is far above it
            fog = use_fog and camera is not overhead
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = int(fog)
            t_effects = time.perf_counter()
            if lamps:  # Own lamp first, then the closest ones
                dist = np.sum((lamp_pos - lamp_pos[rank]) ** 2, axis=-1)
                near = sorted(lit, key=lambda d: (d != rank, dist[d]))
                _add_lamps(renderer.scene, lamp_pos, lamp_dir, near)
            _add_geoms(renderer.scene, explosions)
            _add_item_geoms(renderer.scene, item_geoms)
            own_fpv = np.isnan(finish_times[rank]) and not third_person[rank]
            _add_item_geoms(
                renderer.scene, [g for d, g in item_auras if not (own_fpv and d == rank)]
            )
            if not np.isnan(finish_times[rank]):
                _add_trails(renderer.scene, trails, TRAIL_WIDTH["overhead"], lines=True)
            else:  # A drone's own trail is behind its FPV camera
                skip = -1 if third_person[rank] else rank
                _add_trails(
                    renderer.scene, trails, TRAIL_WIDTH["race"], skip, True, TRAIL_RANGE
                )
            perf["effects"] += time.perf_counter() - t_effects
            if not np.isnan(finish_times[rank]):
                # The drones are only a few pixels wide from above, so we mark them
                for other in racing:
                    mujoco.mjv_initGeom(
                        renderer.scene.geoms[renderer.scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        marker_size,
                        obs["pos"][other],
                        np.eye(3).flatten(),
                        np.array([*drone_colors[other], 255], dtype=np.float32) / 255,
                    )
                    renderer.scene.ngeom += 1
            else:
                # Fill the next gate's opening in this player's view only
                gate_body_id = gate_body_ids[obs["gate_sequence"][rank][n_passed[rank]]]
                mujoco.mjv_initGeom(
                    renderer.scene.geoms[renderer.scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_BOX,
                    highlight_size,
                    sim.mj_data.xpos[gate_body_id],
                    sim.mj_data.xmat[gate_body_id],
                    highlight_rgba,
                )
                renderer.scene.ngeom += 1
                sequence = obs["gate_sequence"][rank]
                if n_passed[rank] + 1 < len(sequence):
                    center = sim.mj_data.xpos[gate_body_id]
                    after = sim.mj_data.xpos[gate_body_ids[sequence[n_passed[rank] + 1]]]
                    to_next = after - center
                    if np.linalg.norm(to_next) > 1e-6:
                        half = 0.3 * to_next / np.linalg.norm(to_next)
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(
                            geom,
                            mujoco.mjtGeom.mjGEOM_ARROW,
                            np.zeros(3),
                            np.zeros(3),
                            np.zeros(9),
                            gate_arrow_rgba,
                        )
                        mujoco.mjv_connector(
                            geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.05, center - half, center + half
                        )
                        geom.emission = 0.6
                        renderer.scene.ngeom += 1
            t_render = time.perf_counter()
            # OpenGL counts rows from the bottom
            viewport = mujoco.MjrRect(
                (rank % cols) * render_size[0],
                (rows - 1 - rank // cols) * render_size[1],
                render_size[0],
                render_size[1],
            )
            mujoco.mjr_render(viewport, renderer.scene, renderer._mjr_context)
            perf["render"] += time.perf_counter() - t_render
            if not np.isnan(finish_times[rank]) and racing.size:
                marker_pixels[rank] = _project(
                    renderer.scene.camera[0], obs["pos"][racing], panel_size
                )
        if pipeline and pending:
            OpenGL.GL.glFlush()  # Start drawing now, we read the views in the next frame
        else:  # Without pipeline, and in the first frame of the pipeline, we wait for the views
            show_grid()
        pending = pipeline
        for rank in range(n_drones):  # Text and markers at the full resolution of the screen
            panel_pos = ((rank % cols) * panel_size[0], (rank // cols) * panel_size[1])
            panel = screen.subsurface((*panel_pos, *panel_size))
            if np.isnan(finish_times[rank]):  # Small arrow to the next gate at the bottom
                gate_body_id = gate_body_ids[obs["gate_sequence"][rank][n_passed[rank]]]
                origin = np.array([panel_size[0] / 2, panel_size[1] - 40.0])
                direction = _arrow_direction(
                    obs["pos"][rank], obs["quat"][rank], sim.mj_data.xpos[gate_body_id]
                )
                corners = _arrow_polygon(origin, direction, 22.0)
                pygame.draw.polygon(panel, ARROW_COLOR, corners)
                pygame.draw.polygon(panel, "black", corners, 2)
            if rank in marker_pixels:
                for other, (u, v) in zip(racing, marker_pixels[rank]):
                    text = _text(marker_font, names[other], drone_colors[other], "black")
                    panel.blit(text, (int(u) + 8, int(v) - text.get_height() // 2))
            label = _text(font, f"{names[rank]}  {statuses[rank]}", "white", "black")
            panel.blit(label, (8, 8))
            if show_message:
                x = max((panel_size[0] - message.get_width()) // 2, 0)
                panel.blit(message, (x, label.get_height() + 16))
            place_color = PLACE_COLORS.get(places[rank], "white")
            place = _text(place_font, _ordinal(places[rank]), place_color, "black")
            # Narrow views have no room for the place next to the label, so it goes to the bottom
            if label.get_width() + place.get_width() + 24 <= panel_size[0]:
                place_y = 8
            else:
                place_y = panel_size[1] - place.get_height() - 8
            panel.blit(place, (panel_size[0] - place.get_width() - 8, place_y))
            time_label = _text(font, time_text, time_color, "black")
            panel.blit(time_label, (8, panel_size[1] - time_label.get_height() - 8))
            if np.isnan(finish_times[rank]):
                race_items.draw(panel, rank, t_race, font, place_font)
            if reset_steps[rank] >= 0:
                seconds = max(reset_steps[rank] - step, 0) / config.env.freq
                text = f"HOLD A TO RESET {seconds:.1f}"
                countdown = _text(place_font, text, ARROW_COLOR, "black")
                panel.blit(
                    countdown,
                    (
                        (panel_size[0] - countdown.get_width()) // 2,
                        (panel_size[1] - countdown.get_height()) // 2,
                    ),
                )
        for cell in range(n_drones, rows * cols):  # Clear the grid cells without a player
            cell_pos = ((cell % cols) * panel_size[0], (cell // cols) * panel_size[1])
            screen.fill("black", (*cell_pos, *panel_size))

        t_show = time.perf_counter()
        perf["views"] += t_show - t_views
        pygame.display.flip()
        perf["show"] += time.perf_counter() - t_show
        perf_frames += 1
        if time.perf_counter() >= next_perf_log:
            ms = {k: f"{1000 * v / perf_frames:.1f}" for k, v in perf.items()}
            logger.info(
                f"{perf_frames / PERF_LOG_PERIOD:.0f} fps, {perf_steps / perf_frames:.2f} steps per "
                f"frame, ms per frame: {ms}"
            )
            perf = dict.fromkeys(perf, 0.0)
            perf_frames, perf_steps = 0, 0
            next_perf_log = time.perf_counter() + PERF_LOG_PERIOD

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running, aborted = False, True
            elif event.type == pygame.JOYBUTTONDOWN:
                rank = joystick_ranks.get(event.instance_id)
                if rank is None or not np.isnan(finish_times[rank]):
                    continue
                if event.button == buttons[rank]["y"]:
                    third_person[rank] = not third_person[rank]
                elif event.button == buttons[rank]["x"] and can_switch:
                    # Attitude, then state, then rate control, then attitude again
                    if state_mode[rank]:
                        state_mode[rank], rate_mode[rank] = False, True
                    elif rate_mode[rank]:
                        rate_mode[rank] = False
                    else:
                        state_mode[rank] = True
                    reset_controllers(rank)
                elif event.button == buttons[rank]["b"]:
                    use_item(rank, t_race, places, racing_now)
        # Players hold A to reset, which happens after RESET_DELAY. Letting go cancels it. We read
        # the button state, which holds even if a press event got lost
        for rank in range(n_pads):
            a = buttons[rank]["a"]
            held = a >= 0 and bool(pads[rank].get_button(a)) and np.isnan(finish_times[rank])
            if held and reset_steps[rank] < 0:
                reset_steps[rank] = step + reset_delay_steps
            elif not held and reset_steps[rank] >= 0:
                reset_steps[rank] = -1
        running &= not truncated and np.isnan(finish_times).any()

    if engines is not None:
        engines.stop()
    for ctrl in controllers:
        ctrl.episode_callback()
    lines = [
        f"{i + 1}. {names[rank]}: "
        + ("DNF" if np.isnan(finish_times[rank]) else f"{finish_times[rank]:.2f} s")
        for i, rank in enumerate(order)
    ]
    logger.info("Race results:\n" + "\n".join(lines))
    renderer.close()
    show_leaderboard = False  # After the highlights and results, unless players skip them
    if not aborted and len(record["time"]) > 1:
        times = np.array(record["time"])
        frames = {k: np.array(record[k]) for k in ("qpos", "mocap_pos", "mocap_quat")}
        clips = _pick_highlights(
            times,
            np.array(record["places"]),
            np.array(record["n_passed"]),
            np.array(record["speed"]),
            finish_times,
            crashes,
            names,
            n_gates,
            HIGHLIGHT_CLIP,
            N_OVERTAKE_CLIPS,
            N_GATE_CLIPS,
            N_CRASH_CLIPS,
            N_STREAK_CLIPS,
            N_CLEAN_CLIPS,
            jumps + rocket_breaks,
        )
        positions = np.array(record["pos"])
        if _play_highlights(
            sim,
            clips,
            times,
            frames,
            positions,
            crashes,
            jumps,
            font,
            place_font,
            render_scale,
            use_fog,
            lamps,
            drone_colors,
        ):
            results = []
            for i, rank in enumerate(order):
                if np.isnan(finish_times[rank]):
                    lap, gate = n_passed[rank] // n_gates + 1, n_passed[rank] % n_gates + 1
                    progress = f"lap {lap}  gate {gate}"
                else:
                    progress = f"{finish_times[rank]:.2f} s"
                line = f"{_ordinal(i + 1)}   {names[rank]}   {progress}"
                results.append((line, PLACE_COLORS.get(i + 1, "white")))
            if _show_results(results, place_font, RESULTS_TIME):
                show_leaderboard = True
    if not np.isnan(finish_times).all():  # Races without finishers do not change the leaderboard
        race = {
            "date": datetime.now().isoformat(timespec="minutes"),
            "seed": layout_seed,
            "laps": n_passes // n_gates,
            "complete": not aborted,
            "results": [
                {
                    "name": names[rank],
                    "time": None if np.isnan(finish_times[rank]) else round(float(finish_times[rank]), 2),
                }
                for rank in order
            ],
        }
        board = _update_leaderboard(LEADERBOARD_FILE, race)
        board_lines = _leaderboard_lines(board, race, LEADERBOARD_SIZE)
        logger.info("All-time leaderboard:\n" + "\n".join(line for line, _ in board_lines))
        if show_leaderboard:
            _show_results(board_lines, font, LEADERBOARD_TIME, "All-time leaderboard")
    env.close()
    pygame.quit()


if __name__ == "__main__":
    logging.basicConfig()
    logger.setLevel(logging.INFO)
    fire.Fire(main, serialize=lambda _: None)
