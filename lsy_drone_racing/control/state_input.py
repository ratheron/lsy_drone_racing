"""This module implements a gamepad controller on state level.

The right stick moves the position setpoint horizontally relative to where the drone looks, the
left stick yaws, and the right and left triggers or the left stick up and down raise and lower the
setpoint. The drone's state controller then tracks the setpoint. To run it, use the gamepad
environment and the "state" control mode. Inputs are named after an XBOX controller, see `gamepad`.
"""

from __future__ import annotations  # Python 3.10 type hints

from typing import TYPE_CHECKING

import numpy as np
import pygame
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.gamepad import Gamepad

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
        # The sticks command the velocity of the setpoint, which the drone follows
        self.max_speed = 1.5  # Horizontal setpoint speed in m/s
        self.max_vz = 1.0  # Vertical setpoint speed in m/s
        self.max_yaw_rate = np.pi / 4  # rad/s
        # The setpoint speeds up and slows down gradually instead of jumping to the stick speed
        self.max_acc = 1.5  # Horizontal setpoint acceleration in m/s^2
        self.max_az = 2.0  # Vertical setpoint acceleration in m/s^2
        self.expo = 0.5  # Share of the cubic stick curve, for finer control near the center

        self._gamepad = Gamepad(info.get("rank", 0))
        self._joystick = self._gamepad.joystick
        print("Controller:", self._joystick.get_name())
        self._pos_des = None  # Set from the next observation
        self._vel_des = np.zeros(3)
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
            self._vel_des = np.zeros(3)
            self._yaw_des = R.from_quat(obs["quat"]).as_euler("xyz")[2]
        pygame.event.pump()
        yaw_stick = self._apply_deadzone(self._gamepad.read("leftx"))
        stick_l_y = self._apply_deadzone(self._gamepad.read("lefty"))
        lt = self._apply_deadzone(self._gamepad.read("lefttrigger"))
        right = self._apply_deadzone(self._gamepad.read("rightx"))
        forward = -self._apply_deadzone(self._gamepad.read("righty"))
        rt = self._apply_deadzone(self._gamepad.read("righttrigger"))

        self._yaw_des -= self._expo(yaw_stick) * self.max_yaw_rate / self.freq
        yaw_rot = R.from_euler("z", self._yaw_des)
        forward, right = self._expo(forward), self._expo(right)
        vel_target = yaw_rot.apply([forward * self.max_speed, -right * self.max_speed, 0.0])
        # Triggers rest at -1. Together with the left stick, they move at most at max_vz
        vz = np.clip((rt + 1) / 2 - (lt + 1) / 2 - stick_l_y, -1.0, 1.0)
        vel_target[2] = self.max_vz * self._expo(vz)
        # Ramp the setpoint velocity towards the stick velocity with limited acceleration
        dvel = vel_target - self._vel_des
        dvel_xy_max = self.max_acc / self.freq
        dvel_xy = np.linalg.norm(dvel[:2])
        if dvel_xy > dvel_xy_max:
            dvel[:2] *= dvel_xy_max / dvel_xy
        dvel[2] = np.clip(dvel[2], -self.max_az / self.freq, self.max_az / self.freq)
        self._vel_des = self._vel_des + dvel
        acc = dvel * self.freq
        self._pos_des += self._vel_des / self.freq
        return np.concatenate(
            [self._pos_des, self._vel_des, acc, yaw_rot.as_quat(), np.zeros(3)], dtype=np.float32
        )

    def reset(self):
        """Move the setpoint to the drone's next observed pose, e.g., after it was respawned."""
        self._pos_des = None

    def _expo(self, value: float) -> float:
        """Soften small stick deflections while keeping full deflection at full speed."""
        return self.expo * value**3 + (1 - self.expo) * value

    def _apply_deadzone(self, value: float, deadzone: float = 0.1) -> float:
        return 0.0 if abs(value) < deadzone else value
