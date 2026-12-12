"""Attitude commands from a gamepad, the keyboard, or both together.

Gamepad: the triggers or the left stick up and down change the thrust, the left stick sideways
yaws, and the right stick rolls and pitches. Keyboard: W and S change the thrust, A and D yaw, and
the arrow keys roll and pitch. The feel follows `lsy_drone_racing.control.attitude_input` at 50 Hz,
but does not change with the control frequency.
"""

from __future__ import annotations

import math

import numpy as np
import pygame
from scipy.spatial.transform import Rotation as R

TILT = 0.57  # rad of roll and pitch at full stick
TILT_TIME = 0.19  # s, time constant with which roll and pitch follow the stick
YAW_RATE = math.pi  # rad/s at full stick
DEADZONE = 0.1
AXIS_MAX = 32767  # SDL reports the axes of gamepads as 16 bit integers


class Pilot:
    """Turns the sticks and keys into attitude commands [roll, pitch, yaw, collective thrust]."""

    def __init__(self, freq: int, hover_thrust: float, total_thrust_max: float):
        """Create the pilot.

        Args:
            freq: The frequency in Hz at which the pilot gives commands.
            hover_thrust: The collective thrust in N that carries the drone.
            total_thrust_max: The highest collective thrust in N.
        """
        self.freq = freq
        self.hover_thrust = hover_thrust
        self.lift = total_thrust_max / 8  # N of thrust at full stick on top of the hover thrust
        self.reset(0.0)

    def reset(self, yaw: float):
        """Level the commanded attitude and point it in the drone's heading, e.g., after a reset."""
        self.roll, self.pitch, self.yaw = 0.0, 0.0, yaw

    def command(
        self, gamepad: pygame._sdl2.controller.Controller | None, quat: np.ndarray, keyboard: bool
    ) -> np.ndarray:
        """Return the next attitude command.

        Args:
            gamepad: The player's gamepad, or None.
            quat: The orientation of the drone as scalar-last quaternion.
            keyboard: Whether the player flies with the keyboard.
        """
        keys = pygame.key.get_pressed()
        roll = (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * keyboard
        pitch = (keys[pygame.K_UP] - keys[pygame.K_DOWN]) * keyboard
        yaw = (keys[pygame.K_a] - keys[pygame.K_d]) * keyboard
        lift = (keys[pygame.K_w] - keys[pygame.K_s]) * keyboard
        if gamepad is not None:
            roll += _axis(gamepad, pygame.CONTROLLER_AXIS_RIGHTX)
            pitch -= _axis(gamepad, pygame.CONTROLLER_AXIS_RIGHTY)
            yaw -= _axis(gamepad, pygame.CONTROLLER_AXIS_LEFTX)
            lift += _axis(gamepad, pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
            lift -= _axis(gamepad, pygame.CONTROLLER_AXIS_TRIGGERLEFT)
            lift -= _axis(gamepad, pygame.CONTROLLER_AXIS_LEFTY)
        roll, pitch, yaw, lift = np.clip([roll, pitch, yaw, lift], -1.0, 1.0)
        follow = 1 - math.exp(-1 / (self.freq * TILT_TIME))
        self.roll += (TILT * roll - self.roll) * follow
        self.pitch += (TILT * pitch - self.pitch) * follow
        # The env takes yaws in [-pi, pi), so we wrap them for turns beyond
        self.yaw = (self.yaw + yaw * YAW_RATE / self.freq + math.pi) % (2 * math.pi) - math.pi
        up = R.from_quat(quat).as_matrix()[2, 2]  # Like attitude_input, less thrust when tilted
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
