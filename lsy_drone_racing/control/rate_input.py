"""This module implements a gamepad controller on body rate level, like the acro mode of FPV drones.

The right stick sets the roll and pitch rates and the left stick the yaw rate. The drone keeps its
attitude when the sticks are centered, it does not level itself. The left stick up and the right
trigger give more thrust, the left stick down and the left trigger less. Centered, the thrust
carries the drone's weight, but it does not make up for tilts.

The environment takes attitude commands, so we integrate the rates into the attitude we command.
The env limits roll and pitch to +-90 degrees, so the drone cannot flip.
"""

from __future__ import annotations  # Python 3.10 type hints

from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.gamepad import Gamepad

if TYPE_CHECKING:
    from numpy.typing import NDArray


class RateController(Controller):
    """Fly a drone with body rates from a gamepad."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the rate controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset. Its rank selects the gamepad,
                and the drone in observations of several drones.
            config: The configuration of the environment.
        """
        super().__init__(obs, info, config)
        self.freq = config.env.freq
        drone_params = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self.hover_thrust = drone_params["mass"] * 9.81
        self.total_thrust_min = drone_params["thrust_min"] * 4
        self.total_thrust_max = drone_params["thrust_max"] * 4
        self.max_rate = np.array([4.0, 4.0, 2.5])  # rad/s of roll, pitch and yaw at full stick
        self.expo = 0.5  # Share of the cubic stick curve, for finer control near the center
        self.max_tilt = 1.45  # rad of roll and pitch, below the env's limit of pi / 2
        # rad that the commanded attitude may run ahead of the drone. More would wind up while the
        # drone cannot follow, e.g., with its motors off
        self.max_lead = 0.6
        self.rank = info.get("rank", 0)
        self._gamepad = Gamepad(self.rank)
        self._att = R.from_quat(self._quat(obs))  # The commanded attitude
        self._sync = True  # Take over the drone's attitude at the next control step

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Integrate the stick rates into the attitude command.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The orientation and collective thrust [r_des, p_des, y_des, t_des] as a numpy array.
        """
        att = R.from_quat(self._quat(obs))
        if self._sync:  # The drone was moved, e.g., respawned, so we start from its attitude
            self._att = att
            self._sync = False
        read = self._gamepad.read
        sticks = np.array([read("rightx"), -read("righty"), -read("leftx")])
        rates = self.max_rate * self._expo(self._apply_deadzone(sticks))
        # Body rates turn the attitude in the body frame
        self._att = self._att * R.from_rotvec(rates / self.freq)
        # Keep the command close to the drone, so it does not wind up
        lead = (att.inv() * self._att).as_rotvec()
        angle = float(np.linalg.norm(lead))
        if angle > self.max_lead:
            self._att = att * R.from_rotvec(lead * self.max_lead / angle)
        euler = self._att.as_euler("xyz")
        if np.any(np.abs(euler[:2]) > self.max_tilt):
            euler[:2] = np.clip(euler[:2], -self.max_tilt, self.max_tilt)
            self._att = R.from_euler("xyz", euler)

        triggers = (read("righttrigger") + 1) / 2 - (read("lefttrigger") + 1) / 2
        lift = float(np.clip(triggers - self._apply_deadzone(np.array([read("lefty")]))[0], -1, 1))
        lift = float(self._expo(np.array([lift]))[0])
        if lift >= 0:
            thrust = self.hover_thrust + lift * (self.total_thrust_max - self.hover_thrust)
        else:
            thrust = self.hover_thrust + lift * (self.hover_thrust - self.total_thrust_min)
        return np.array([*euler, thrust], dtype=np.float32)

    def reset(self):
        """Take over the drone's attitude at the next control step, e.g., after it was moved."""
        self._sync = True

    def _quat(self, obs: dict[str, NDArray[np.floating]]) -> NDArray[np.floating]:
        """Return the drone's orientation, also from observations of several drones."""
        quat = np.asarray(obs["quat"])
        return quat[self.rank] if quat.ndim == 2 else quat

    def _expo(self, value: NDArray) -> NDArray:
        """Soften the stick curve near the center."""
        return self.expo * value**3 + (1 - self.expo) * value

    def _apply_deadzone(self, value: NDArray, deadzone: float = 0.1) -> NDArray:
        """Ignore small stick deflections, and scale the rest to start at 0."""
        return np.sign(value) * np.clip((np.abs(value) - deadzone) / (1 - deadzone), 0.0, 1.0)
