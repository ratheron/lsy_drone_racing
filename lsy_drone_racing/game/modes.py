"""Rate and state control modes, which turn a pilot's sticks into attitude commands.

In rate mode, like the acro mode of FPV drones, the sticks set how fast the drone rotates, and it
keeps its attitude when they are centered. In state mode, the sticks set the velocity of a
setpoint, which the Mellinger controller of crazyflow follows, so the drone holds its position when
they are centered. The setpoint moves at most MAX_SPEED horizontally and MAX_CLIMB vertically.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.control.core import load_fn_params
from crazyflow.control.mellinger.control import state2attitude
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from crazyflow.sim.data import Drone
    from numpy.typing import NDArray

YAW_RATE = math.pi  # rad/s at full stick
RATE = 4.0  # rad/s of roll and pitch at full stick
EXPO = 0.5  # Share of the cubic stick curve, for finer rates near the center
# rad of roll and pitch, which keeps the drone from flipping. The env takes at most pi/2, where roll
# and yaw would lose their meaning, so we stay below
MAX_TILT = 1.45
MAX_SPEED = 1.5  # m/s horizontally
MAX_CLIMB = 1.0  # m/s vertically
# m/s^2 with which the setpoint speeds up and slows down, horizontally and vertically
MAX_ACC, MAX_CLIMB_ACC = 1.5, 2.0


class RateMode:
    """Integrates the stick rates into the commanded attitude."""

    def __init__(self, rank: int, hover_thrust: float, total_thrust_max: float):
        """Create the mode for the drone with index rank. Call reset before the first command.

        Args:
            rank: The index of the pilot's drone.
            hover_thrust: The collective thrust in N that carries the drone.
            total_thrust_max: The highest collective thrust in N.
        """
        self.rank = rank
        self.hover_thrust = hover_thrust
        self.lift = total_thrust_max - hover_thrust  # N on top of the hover thrust at full stick

    def reset(self, obs: dict[str, NDArray]):
        """Command the drone's current attitude, e.g., after a reset."""
        self.attitude = R.from_quat(obs["quat"][self.rank])

    def command(self, sticks: NDArray, obs: dict[str, NDArray], dt: float) -> NDArray:
        """Return the next attitude command [roll, pitch, yaw, thrust].

        Args:
            sticks: The sticks [roll, pitch, yaw, lift], each in [-1, 1].
            obs: The observation of all drones.
            dt: The time in s since the last command.
        """
        curve = EXPO * sticks[:3] ** 3 + (1 - EXPO) * sticks[:3]
        rates = np.array([RATE, RATE, YAW_RATE]) * curve
        self.attitude = self.attitude * R.from_rotvec(rates * dt)  # Rates of the body axes
        euler = self.attitude.as_euler("xyz")
        euler[:2] = np.clip(euler[:2], -MAX_TILT, MAX_TILT)
        self.attitude = R.from_euler("xyz", euler)
        # Like the acro mode of FPV drones, the thrust does not make up for tilts
        thrust = self.hover_thrust + self.lift * sticks[3]
        return np.array([*euler, thrust], dtype=np.float32)


class StateMode:
    """Moves a setpoint with the sticks, which the Mellinger controller of crazyflow follows."""

    def __init__(self, rank: int, drone: Drone):
        """Create the mode for the drone with index rank. Call reset before the first command.

        Args:
            rank: The index of the pilot's drone.
            drone: The drone model of the race, for the Mellinger controller.
        """
        self.rank = rank
        self.mellinger = load_fn_params(state2attitude, drone, xp=np)

    def reset(self, obs: dict[str, NDArray]):
        """Put the setpoint at rest at the drone's position and heading, e.g., after a reset."""
        self.pos = np.array(obs["pos"][self.rank], dtype=np.float64)
        self.vel = np.zeros(3)
        self.yaw = float(R.from_quat(obs["quat"][self.rank]).as_euler("xyz")[2])
        self.pos_err_i = np.zeros(3)  # Integral error of the Mellinger controller

    def command(self, sticks: NDArray, obs: dict[str, NDArray], dt: float) -> NDArray:
        """Move the setpoint and return the attitude command [roll, pitch, yaw, thrust] to it.

        Args:
            sticks: The sticks [roll, pitch, yaw, lift], each in [-1, 1]. Roll moves sideways and
                pitch forward, relative to the heading.
            obs: The observation of all drones.
            dt: The time in s since the last command.
        """
        self.yaw += YAW_RATE * sticks[2] * dt
        # Diagonals are no faster than straight ahead
        target = np.array([sticks[1], -sticks[0], 0.0]) / max(1.0, np.hypot(*sticks[:2]))
        target = R.from_euler("z", self.yaw).apply(target * MAX_SPEED)
        target[2] = sticks[3] * MAX_CLIMB
        dvel = target - self.vel
        dvel[:2] *= min(1.0, MAX_ACC * dt / max(np.linalg.norm(dvel[:2]), 1e-9))
        dvel[2] = np.clip(dvel[2], -MAX_CLIMB_ACC * dt, MAX_CLIMB_ACC * dt)
        self.vel += dvel
        self.pos += self.vel * dt
        if self.pos[2] < 0.0:  # The floor stops the drone, so the setpoint stops there too
            self.pos[2], self.vel[2] = 0.0, 0.0
        quat = R.from_euler("z", self.yaw).as_quat()
        state = np.concatenate([self.pos, self.vel, dvel / dt, quat, np.zeros(3)])
        pos, quat = np.asarray(obs["pos"][self.rank]), np.asarray(obs["quat"][self.rank])
        vel = np.asarray(obs["vel"][self.rank])
        action, self.pos_err_i = state2attitude(
            pos, quat, vel, state, self.pos_err_i, ctrl_freq=1 / dt, **self.mellinger
        )
        return action
