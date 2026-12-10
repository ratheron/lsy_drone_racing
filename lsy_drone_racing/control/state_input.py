"""This module implements a gamepad controller on state level.

The right stick moves the position setpoint horizontally relative to where the drone looks, the
left stick yaws, and the right and left triggers raise and lower the setpoint. The drone's state
controller then tracks the setpoint. To run it, use the gamepad environment and the "state" control
mode. The axis layout is the one of an XBOX controller.
"""

from __future__ import annotations  # Python 3.10 type hints

from typing import TYPE_CHECKING

import numpy as np
import pygame
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from numpy.typing import NDArray


class StateController(Controller):
    """Gamepad controller that moves a position and yaw setpoint."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the gamepad and the setpoint.

        Args:
            obs: The initial observation of the environment's state. See the environment's
                observation space for details.
            info: Additional environment information from the reset.
            config: The configuration of the environment.
        """
        super().__init__(obs, info, config)
        self.freq = config.env.freq
        self.max_speed = 3.0  # Horizontal setpoint speed in m/s
        self.max_vz = 1.5  # Vertical setpoint speed in m/s
        self.max_yaw_rate = np.pi  # rad/s

        pygame.init()
        pygame.joystick.init()
        self._joystick = pygame.joystick.Joystick(info.get("rank", 0))
        self._joystick.init()
        print("Controller:", self._joystick.get_name())
        self._pos_des = None  # Set from the next observation
        self._yaw_des = 0.0

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Move the setpoint according to the gamepad input.

        Args:
            obs: The current observation of the environment. See the environment's observation space
                for details.
            info: Optional additional information as a dictionary.

        Returns:
            The drone state command [x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz].
        """
        if self._pos_des is None:
            self._pos_des = obs["pos"].copy()
            self._yaw_des = R.from_quat(obs["quat"]).as_euler("xyz")[2]
        pygame.event.pump()
        yaw_stick = self._apply_deadzone(self._joystick.get_axis(0))
        lt = self._apply_deadzone(self._joystick.get_axis(2))
        right = self._apply_deadzone(self._joystick.get_axis(3))
        forward = -self._apply_deadzone(self._joystick.get_axis(4))
        rt = self._apply_deadzone(self._joystick.get_axis(5))

        self._yaw_des -= yaw_stick * self.max_yaw_rate / self.freq
        yaw_rot = R.from_euler("z", self._yaw_des)
        vel = yaw_rot.apply([forward * self.max_speed, -right * self.max_speed, 0.0])
        vel[2] = self.max_vz * ((rt + 1) / 2 - (lt + 1) / 2)  # Triggers rest at -1
        self._pos_des += vel / self.freq
        return np.concatenate(
            [self._pos_des, vel, np.zeros(3), yaw_rot.as_quat(), np.zeros(3)], dtype=np.float32
        )

    def reset(self):
        """Move the setpoint to the drone's next observed pose, e.g., after it was respawned."""
        self._pos_des = None

    def _apply_deadzone(self, value: float, deadzone: float = 0.1) -> float:
        return 0.0 if abs(value) < deadzone else value
