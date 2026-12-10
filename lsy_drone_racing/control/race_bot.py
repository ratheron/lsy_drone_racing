"""A bot that races any track on its own, e.g., against human players in a split-screen race.

The bot plans a path through all gates in race order from its observation. The path runs straight
through each gate along the gate's normal, with straight parts before and after the gate. Between
gates, the path goes around obstacles and other gates. A setpoint moves along the path and slows
down for sharp corners. The bot sends the setpoint as state command for a state controller, e.g.,
the Mellinger controller of the simulation.
"""

from __future__ import annotations  # Python 3.10 type hints

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from numpy.typing import NDArray


class RaceBot(Controller):
    """Racing bot for one drone of a multi-drone race that outputs state commands."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the bot of the drone with index `info["rank"]`.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The configuration of the environment.
        """
        super().__init__(obs, info, config)
        self.rank = info["rank"]
        self.freq = config.env.freq
        # Speeds and acceleration at throttle 1, which finishes 3 laps of a random track in ~145 s
        self.base_speed = 1.3  # m/s on straight parts of the path
        self.base_min_speed = 0.35  # m/s in the sharpest corners
        self.base_acc = 1.2  # m/s^2 of the setpoint along the path
        self.set_throttle(1.0)
        self.max_yaw_rate = 3.0  # rad/s
        # m/s that the velocity may change in a corner of the path. Fast bots need a limit, as the
        # drone overshoots sharp corners at high speed
        self.max_turn_dv = math.inf
        self.lead = 0.8  # m that the setpoint may run ahead of the drone
        self.pre, self.post = 1.0, 0.8  # m of straight flight before and after each gate
        self.gate_radius = 0.85  # m around a gate's center that the path avoids, incl. its frame
        self.gate_clearance = 0.7  # m above a gate's center that the path avoids
        self.obstacle_radius = 0.45  # m around an obstacle that the path avoids
        self.obstacle_clearance = 0.25  # m above an obstacle's top that the path avoids
        self._path = None  # Planned from the next observation

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Move the setpoint along the path and return it as state command.

        Args:
            obs: The current observation of all drones.
            info: Optional additional information as a dictionary.

        Returns:
            The state command [x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz].
        """
        pos = np.asarray(obs["pos"][self.rank], dtype=np.float64)
        n_passed = int(obs["n_gates_passed"][self.rank])
        n_passes = len(obs["gate_sequence"][self.rank])
        if self._path is None:
            self._plan(obs, pos, n_passed)
        elif n_passed < n_passes and n_passed in self._s_post:
            # The setpoint went well past the next gate, so the drone missed it
            if self._s > self._s_post[n_passed] + 1.0:
                self._plan(obs, pos, n_passed)

        points, s_points, corner_speeds = self._path, self._s_points, self._corner_speeds
        j = min(int(np.searchsorted(s_points, self._s, side="right")) - 1, len(points) - 2)
        # Slow down in time for the next corners
        speed = self.max_speed
        for k in range(j + 1, min(j + 4, len(points))):
            distance = max(s_points[k] - self._s, 0.0)
            corner_speed = max(self.min_speed, self.max_speed * corner_speeds[k])
            # Turning by an angle changes the velocity by 2 v sin(angle / 2)
            if self._corner_sin[k] > 1e-6:
                corner_speed = min(corner_speed, self.max_turn_dv / (2 * self._corner_sin[k]))
            speed = min(speed, math.sqrt(corner_speed**2 + 2 * self.max_acc * distance))
        dv = self.max_acc / self.freq
        speed = np.clip(speed, self._speed - dv, self._speed + dv)
        # Wait for the drone if it falls behind the setpoint
        lag = np.linalg.norm(self._setpoint(self._s)[0] - pos)
        speed *= np.clip((self.lead - lag) / 0.4, 0.0, 1.0)
        self._speed = float(speed)
        self._s = min(self._s + self._speed / self.freq, s_points[-1])
        setpoint, tangent = self._setpoint(self._s)
        vel = tangent * self._speed if self._s < s_points[-1] else np.zeros(3)

        if np.linalg.norm(tangent[:2]) > 0.2:  # Face along the path, except when flying vertically
            yaw_err = math.atan2(tangent[1], tangent[0]) - self._yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
            max_step = self.max_yaw_rate / self.freq
            self._yaw += float(np.clip(yaw_err, -max_step, max_step))
        quat = R.from_euler("z", self._yaw).as_quat()
        return np.concatenate([setpoint, vel, np.zeros(3), quat, np.zeros(3)], dtype=np.float32)

    def reset(self):
        """Plan a new path from the drone's next observed position, e.g., after a respawn."""
        self._path = None

    def set_throttle(self, throttle: float):
        """Scale the speeds and acceleration of the bot, e.g., 2 for twice as fast."""
        self.throttle = float(np.clip(throttle, 0.3, 2.5))
        self.max_speed = self.base_speed * self.throttle
        self.min_speed = self.base_min_speed * self.throttle
        self.max_acc = self.base_acc * self.throttle

    def _setpoint(self, s: float) -> tuple[NDArray, NDArray]:
        """Return the point and unit tangent of the path at arc length s."""
        points, s_points = self._path, self._s_points
        j = min(int(np.searchsorted(s_points, s, side="right")) - 1, len(points) - 2)
        j = max(j, 0)
        length = s_points[j + 1] - s_points[j]
        tangent = (points[j + 1] - points[j]) / max(length, 1e-9)
        return points[j] + tangent * (s - s_points[j]), tangent

    def _plan(self, obs: dict[str, NDArray[np.floating]], pos: NDArray, n_passed: int):
        """Plan the path from the drone's position through all remaining gates."""
        seq = np.asarray(obs["gate_sequence"][self.rank])
        dirs = np.asarray(obs["gate_sequence_direction"][self.rank])
        gates_pos = np.asarray(obs["gates_pos"][self.rank], dtype=np.float64)
        gates_quat = np.asarray(obs["gates_quat"][self.rank], dtype=np.float64)
        obstacles_pos = np.asarray(obs["obstacles_pos"][self.rank], dtype=np.float64)
        points, s_post_index = [pos.copy()], {}
        prev_gate, prev_through = None, None
        for i in range(n_passed, len(seq)):
            gate = int(seq[i])
            center = gates_pos[gate]
            through = dirs[i] * R.from_quat(gates_quat[gate]).apply([1.0, 0.0, 0.0])
            through[2] = 0.0
            through /= max(np.linalg.norm(through), 1e-9)
            pre, post = center - self.pre * through, center + self.post * through
            if prev_gate is not None and np.dot(pre - gates_pos[prev_gate], prev_through) < 0:
                # The next gate lies behind the last one, so we fly around the last one's side
                side = np.array([-prev_through[1], prev_through[0], 0.0])
                side *= np.sign(np.dot(pre - gates_pos[prev_gate], side)) or 1.0
                around = gates_pos[prev_gate] + self.post * prev_through
                around += (self.gate_radius + 0.5) * side
                around[2] = points[-1][2]
                points.append(around)
            # Columns to fly around as (xy center, radius, top). The gates at both ends of this
            # part of the path are no obstacles, as the path leaves and enters them straight
            columns = [
                (o[:2], self.obstacle_radius, o[2] + self.obstacle_clearance) for o in obstacles_pos
            ]
            columns += [
                (g[:2], self.gate_radius, g[2] + self.gate_clearance)
                for k, g in enumerate(gates_pos)
                if k != gate and k != prev_gate and np.linalg.norm(g[:2] - center[:2]) > 0.1
            ]
            points += self._detours(points[-1], pre, columns)
            points += [pre, center, post]
            s_post_index[i] = len(points) - 1
            prev_gate, prev_through = gate, through
        if len(points) < 2:
            points.append(pos.copy())
        self._path = np.array(points)
        lengths = np.linalg.norm(np.diff(self._path, axis=0), axis=-1)
        self._s_points = np.concatenate([[0.0], np.cumsum(lengths)])
        self._s_post = {i: float(self._s_points[k]) for i, k in s_post_index.items()}
        # The setpoint may only pass a corner as fast as its turn allows. We store the share of the
        # maximum speed, so that the throttle can change during the race
        self._corner_speeds = np.ones(len(points))
        self._corner_speeds[-1] = 0.0
        self._corner_sin = np.zeros(len(points))  # sin(angle / 2) of the turn at each point
        for k in range(1, len(points) - 1):
            a, b = points[k] - points[k - 1], points[k + 1] - points[k]
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            cos = np.dot(a, b) / norm if norm > 1e-9 else 1.0
            # cos(angle / 2)^2 = (1 + cos(angle)) / 2 is 1 straight ahead and 0 when turning back
            self._corner_speeds[k] = (1 + cos) / 2
            self._corner_sin[k] = math.sqrt(max((1 - cos) / 2, 0.0))
        self._s, self._speed = 0.0, 0.0
        yaw = R.from_quat(np.asarray(obs["quat"][self.rank], dtype=np.float64)).as_euler("xyz")[2]
        self._yaw = float(yaw)

    def _detours(self, start: NDArray, end: NDArray, columns: list, depth: int = 0) -> list:
        """Return waypoints between start and end that go around the columns they would hit."""
        if depth > 3:
            return []
        hits = []
        delta = end[:2] - start[:2]
        for center, radius, top in columns:
            denom = max(float(np.dot(delta, delta)), 1e-9)
            t = float(np.clip(np.dot(center - start[:2], delta) / denom, 0.0, 1.0))
            closest = start + t * (end - start)
            distance = np.linalg.norm(closest[:2] - center)
            if 0.0 < t < 1.0 and distance < radius and closest[2] < top:
                hits.append((distance - radius, t, closest, center, radius))
        if not hits:
            return []
        _, t, closest, center, radius = min(hits, key=lambda h: h[0])  # Deepest hit first
        away = closest[:2] - center
        if np.linalg.norm(away) < 1e-6:
            away = np.array([-delta[1], delta[0]])
        away /= np.linalg.norm(away)
        waypoint = closest.copy()
        waypoint[:2] = center + away * (radius + 0.3)
        return (
            self._detours(start, waypoint, columns, depth + 1)
            + [waypoint]
            + self._detours(waypoint, end, columns, depth + 1)
        )
