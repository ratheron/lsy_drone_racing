"""Attitude commands from a gamepad, the keyboard, or both together.

Gamepad: the triggers or the left stick up and down change the thrust, the left stick sideways
yaws, and the right stick rolls and pitches. Keyboard: W and S change the thrust, A and D yaw, and
the arrow keys roll and pitch. In attitude mode, the feel follows
`lsy_drone_racing.control.attitude_input` at 50 Hz, but does not change with the control frequency.
For the rate and state modes, see `lsy_drone_racing.game.modes`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pygame
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.game.modes import YAW_RATE, RateMode, StateMode

if TYPE_CHECKING:
    from crazyflow.sim.data import Drone

TILT = 0.57  # rad of roll and pitch at full stick in attitude mode
TILT_TIME = 0.19  # s, time constant with which roll and pitch follow the stick
DEADZONE = 0.1
AXIS_MAX = 32767  # SDL reports the axes of gamepads as 16 bit integers


class Pilot:
    """Turns a player's sticks and keys into attitude commands [roll, pitch, yaw, thrust]."""

    def __init__(
        self,
        rank: int,
        gamepads: dict[int, pygame._sdl2.controller.Controller],
        gamepad: int | None,
        keyboard: bool,
        control_mode: str,
        hover_thrust: float,
        total_thrust_max: float,
        drone: Drone,
    ):
        """Create the pilot of the drone with index rank. Call reset before the first command.

        Args:
            rank: The index of the player's drone.
            gamepads: The open gamepads by instance id, which may change while the pilot flies.
            gamepad: The instance id of the player's gamepad, or None.
            keyboard: Whether the player flies with the keyboard.
            control_mode: The control mode, see CONTROL_MODES.
            hover_thrust: The collective thrust in N that carries the drone.
            total_thrust_max: The highest collective thrust in N.
            drone: The drone model of the race, for the state mode.
        """
        self.rank = rank
        self.gamepads, self.gamepad, self.keyboard = gamepads, gamepad, keyboard
        self.hover_thrust = hover_thrust
        self.lift = total_thrust_max / 8  # N of thrust at full stick on top of the hover thrust
        self.mode = None  # None in attitude mode, which the pilot flies itself
        if control_mode == "Rate":
            self.mode = RateMode(rank, hover_thrust, total_thrust_max)
        elif control_mode == "State":
            self.mode = StateMode(rank, drone)
        else:
            assert control_mode == "Attitude", f"Unknown control mode {control_mode}"

    def reset(self, obs: dict[str, np.ndarray]):
        """Start over from the drone's pose, e.g., after a reset or respawn."""
        yaw = R.from_quat(obs["quat"][self.rank]).as_euler("xyz")[2]
        self.roll, self.pitch, self.yaw = 0.0, 0.0, float(yaw)
        if self.mode is not None:
            self.mode.reset(obs)

    def command(self, obs: dict[str, np.ndarray], dt: float) -> np.ndarray:
        """Return the next attitude command.

        Args:
            obs: The observation of all drones.
            dt: The time in s since the last command.
        """
        keys = pygame.key.get_pressed()
        roll = (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * self.keyboard
        pitch = (keys[pygame.K_UP] - keys[pygame.K_DOWN]) * self.keyboard
        yaw = (keys[pygame.K_a] - keys[pygame.K_d]) * self.keyboard
        lift = (keys[pygame.K_w] - keys[pygame.K_s]) * self.keyboard
        gamepad = self.gamepads.get(self.gamepad)
        if gamepad is not None:
            roll += _axis(gamepad, pygame.CONTROLLER_AXIS_RIGHTX)
            pitch -= _axis(gamepad, pygame.CONTROLLER_AXIS_RIGHTY)
            yaw -= _axis(gamepad, pygame.CONTROLLER_AXIS_LEFTX)
            lift += _axis(gamepad, pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
            lift -= _axis(gamepad, pygame.CONTROLLER_AXIS_TRIGGERLEFT)
            lift -= _axis(gamepad, pygame.CONTROLLER_AXIS_LEFTY)
        sticks = np.clip([roll, pitch, yaw, lift], -1.0, 1.0)
        if self.mode is not None:
            return self.mode.command(sticks, obs, dt)
        roll, pitch, yaw, lift = sticks
        follow = 1 - math.exp(-dt / TILT_TIME)
        self.roll += (TILT * roll - self.roll) * follow
        self.pitch += (TILT * pitch - self.pitch) * follow
        # The env takes yaws in [-pi, pi), so we wrap them for turns beyond
        self.yaw = (self.yaw + yaw * YAW_RATE * dt + math.pi) % (2 * math.pi) - math.pi
        # Like attitude_input, less thrust when tilted
        up = R.from_quat(obs["quat"][self.rank]).as_matrix()[2, 2]
        thrust = self.hover_thrust * up + self.lift * lift
        return np.array([self.roll, self.pitch, self.yaw, thrust], dtype=np.float32)


def _axis(gamepad: pygame._sdl2.controller.Controller, axis: int) -> float:
    """Read a gamepad axis in [-1, 1], or [0, 1] for triggers, without small deflections."""
    value = gamepad.get_axis(axis) / AXIS_MAX
    return 0.0 if abs(value) < DEADZONE else value


def reset_held(gamepad: pygame._sdl2.controller.Controller | None, keyboard: bool) -> bool:
    """Return whether the player holds A on their gamepad or R on the keyboard to reset."""
    if keyboard and pygame.key.get_pressed()[pygame.K_r]:
        return True
    return gamepad is not None and bool(gamepad.get_button(pygame.CONTROLLER_BUTTON_A))
