"""Bots that race the track on their own, e.g., against human players.

A bot plans a path through all gates in race order. The path runs straight through each gate along
its normal, with straight parts before and after the gate, and goes around obstacles and other
gates in between. A setpoint moves along the path and slows down for sharp corners. The Mellinger
controller of crazyflow turns the setpoint into the attitude commands that the race takes.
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

# Speed factors of the difficulties. At 1, bots fly about 1.3 m/s on straight parts of the path. On
# the figure 8, Easy takes about 73s for 3 laps, Hard 50s. Faster bots crash at 25 and 50 Hz control
DIFFICULTIES = {"Easy": 1.0, "Medium": 1.4, "Hard": 1.75}


class Bot:
    """A bot that flies one drone of the race."""

    def __init__(self, rank: int, speed: float, drone: Drone):
        """Create the bot of the drone with index rank. Call reset before the first command.

        Args:
            rank: The index of the bot's drone.
            speed: The speed factor, see DIFFICULTIES.
            drone: The drone model of the race, for the Mellinger controller.
        """
        self.rank = rank
        self.max_speed = 1.3 * speed  # m/s on straight parts of the path
        self.min_speed = 0.35 * speed  # m/s in the sharpest corners
        self.max_acc = 1.2 * speed  # m/s^2 of the setpoint along the path
        self.max_yaw_rate = 3.0  # rad/s
        self.lead = 0.8  # m that the setpoint may run ahead of the drone
        self.pre, self.post = 1.0, 0.8  # m of straight flight before and after each gate
        self.gate_radius = 0.85  # m around a gate's center that the path avoids, incl. its frame
        self.gate_clearance = 0.7  # m above a gate's center that the path avoids
        self.obstacle_radius = 0.45  # m around an obstacle that the path avoids
        self.obstacle_clearance = 0.25  # m above an obstacle's top that the path avoids
        self.mellinger = load_fn_params(state2attitude, drone, xp=np)

    def reset(self, obs: dict[str, NDArray]):
        """Plan a new path from the drone's position, e.g., after it respawned."""
        self._plan(obs)
        self._pos_err_i = np.zeros(3)  # Integral error of the Mellinger controller

    def command(self, obs: dict[str, NDArray], dt: float) -> NDArray:
        """Move the setpoint along the path and return the attitude command that follows it.

        Args:
            obs: The observation of all drones.
            dt: The time in s since the last command.

        Returns:
            The attitude command [roll, pitch, yaw, collective thrust].
        """
        state = self._state_command(obs, dt)
        pos, quat = np.asarray(obs["pos"][self.rank]), np.asarray(obs["quat"][self.rank])
        vel = np.asarray(obs["vel"][self.rank])
        action, self._pos_err_i = state2attitude(
            pos, quat, vel, state, self._pos_err_i, ctrl_freq=1 / dt, **self.mellinger
        )
        return action

    def _state_command(self, obs: dict[str, NDArray], dt: float) -> NDArray:
        """Return the setpoint as state command [pos, vel, acc, quat, ang_vel]."""
        pos = np.asarray(obs["pos"][self.rank], dtype=np.float64)
        n_passed = int(obs["n_gates_passed"][self.rank])
        n_passes = len(obs["gate_sequence"][self.rank])
        if n_passed < n_passes and n_passed in self._s_post:
            # The setpoint went well past the next gate, so the drone missed it
            if self._s > self._s_post[n_passed] + 1.0:
                self._plan(obs)

        points, s_points, corner_speeds = self._path, self._s_points, self._corner_speeds
        j = min(int(np.searchsorted(s_points, self._s, side="right")) - 1, len(points) - 2)
        speed = self.max_speed  # Slow down in time for the next corners
        for k in range(j + 1, min(j + 4, len(points))):
            distance = max(s_points[k] - self._s, 0.0)
            corner_speed = max(self.min_speed, self.max_speed * corner_speeds[k])
            speed = min(speed, math.sqrt(corner_speed**2 + 2 * self.max_acc * distance))
        dv = self.max_acc * dt
        speed = np.clip(speed, self._speed - dv, self._speed + dv)
        lag = np.linalg.norm(self._setpoint(self._s)[0] - pos)
        speed *= np.clip((self.lead - lag) / 0.4, 0.0, 1.0)  # Wait for the drone if it falls behind
        self._speed = float(speed)
        self._s = min(self._s + self._speed * dt, s_points[-1])
        setpoint, tangent = self._setpoint(self._s)
        vel = tangent * self._speed if self._s < s_points[-1] else np.zeros(3)
        if np.linalg.norm(tangent[:2]) > 0.2:  # Face along the path, except when flying vertically
            yaw_err = math.atan2(tangent[1], tangent[0]) - self._yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
            max_step = self.max_yaw_rate * dt
            self._yaw += float(np.clip(yaw_err, -max_step, max_step))
        quat = R.from_euler("z", self._yaw).as_quat()
        return np.concatenate([setpoint, vel, np.zeros(3), quat, np.zeros(3)])

    def _setpoint(self, s: float) -> tuple[NDArray, NDArray]:
        """Return the point and unit tangent of the path at arc length s."""
        points, s_points = self._path, self._s_points
        j = max(min(int(np.searchsorted(s_points, s, side="right")) - 1, len(points) - 2), 0)
        length = s_points[j + 1] - s_points[j]
        tangent = (points[j + 1] - points[j]) / max(length, 1e-9)
        return points[j] + tangent * (s - s_points[j]), tangent

    def _plan(self, obs: dict[str, NDArray]):
        """Plan the path from the drone's position through all remaining gates."""
        pos = np.asarray(obs["pos"][self.rank], dtype=np.float64)
        n_passed = int(obs["n_gates_passed"][self.rank])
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
        # The setpoint may only pass a corner as fast as its turn allows, as share of the top speed
        self._corner_speeds = np.ones(len(points))
        self._corner_speeds[-1] = 0.0
        for k in range(1, len(points) - 1):
            a, b = points[k] - points[k - 1], points[k + 1] - points[k]
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            cos = np.dot(a, b) / norm if norm > 1e-9 else 1.0
            # cos(angle / 2)^2 = (1 + cos(angle)) / 2 is 1 straight ahead and 0 when turning back
            self._corner_speeds[k] = (1 + cos) / 2
        self._s, self._speed = 0.0, 0.0
        quat = np.asarray(obs["quat"][self.rank], dtype=np.float64)
        self._yaw = float(R.from_quat(quat).as_euler("xyz")[2])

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
