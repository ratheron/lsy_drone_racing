"""Race env of the game, in which crashed drones respawn instead of dropping out of the race."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import ConfigDict
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.envs import race_core
from lsy_drone_racing.envs.multi_drone_race import MultiDroneRaceEnv
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from jax import Array

    from lsy_drone_racing.envs.race_core import EnvData

TRACKS_DIR = Path(__file__).parent / "tracks"
START_POSITIONS = 16  # Of every track, so that races with fewer drones can drop the last ones
RESPAWN_DISTANCE = 0.5  # m behind the crash, or before the gate for resets to the last gate
NO_LIMIT = 2**31 - 1  # Steps of races without time limit, the most that the env can count


def load_track(name: str) -> ConfigDict:
    """Load a track from `TRACKS_DIR` by its file name without suffix, e.g., "figure8"."""
    track = load_config(TRACKS_DIR / f"{name}.toml")
    n = len(track.drones)
    assert n == START_POSITIONS, f"Track {name} has {n} start positions, not {START_POSITIONS}"
    return track


class GameEnv(MultiDroneRaceEnv):
    """Race of drones that fly with attitude commands and do not collide with each other.

    A drone that crashes respawns at rest RESPAWN_DISTANCE behind the point where it crashed,
    against its flight direction. Drones that finish stay disabled. Observations are those of
    `MultiDroneRaceEnv`, and the env keeps the finish time of each drone.
    """

    def __init__(
        self,
        track: ConfigDict,
        n_drones: int,
        control_freq: int,
        sim_freq: int,
        time_limit: float | None = None,
    ):
        """Create the race.

        Args:
            track: The track, e.g., from `TRACKS_DIR`. Drones start at its first start positions.
            n_drones: The number of drones.
            control_freq: The frequency in Hz at which the env steps and takes commands.
            sim_freq: The frequency in Hz of the physics simulation, a multiple of control_freq.
            time_limit: The time in s after which the race ends, or None for races without limit.
        """
        assert n_drones <= len(track.drones), f"The track has {len(track.drones)} start positions"
        track = track.copy_and_resolve_references()
        track.drones = track.drones[:n_drones]
        sim_config = ConfigDict(
            {
                "dynamics": "first_principles",
                "drone": "cf21B_500",
                "freq": sim_freq,
                "attitude_freq": 500,
                "drone_collisions": False,
                # Only for env.render(). The game renders its own views
                "camera": -1,
                "cam_config": [
                    {"distance": 12.0, "azimuth": 180.0, "elevation": -45.0, "lookat": [0, 0, 0]}
                ],
            }
        )
        super().__init__(
            freq=control_freq,
            sim_config=sim_config,
            track=track,
            control_mode="attitude",
            max_episode_steps=NO_LIMIT if time_limit is None else round(time_limit * control_freq),
        )
        self.start_pos = np.array([d["pos"] for d in track.drones], dtype=np.float32)
        rpy = [d["rpy"] for d in track.drones]
        self.start_quat = R.from_euler("xyz", rpy).as_quat().astype(np.float32)
        self.finish_times = np.full(n_drones, np.nan)  # s, NaN until the drone finished
        self.respawned = np.zeros(n_drones, dtype=bool)  # Drones that respawned in the last step

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the race. See `MultiDroneRaceEnv.reset`."""
        obs, info = super().reset(seed=seed, options=options)
        self.finish_times[:] = np.nan
        self.respawned = np.zeros_like(self.respawned)
        return obs, info

    def step(self, action: Array) -> tuple[dict, Array, bool, bool, dict]:
        """Step all drones, respawn the crashed ones and note the finish times.

        Args:
            action: The attitude command [roll, pitch, yaw, collective thrust] of each drone.

        Returns:
            Observation, reward, terminated once all drones finished, truncated after the time
            limit, and info.
        """
        # The env moves crashed drones below the floor, so we respawn from the state before the step
        prev = self.data.sim_data.states
        _, reward, _, truncated, info = super().step(action)
        self.data, obs, crashed = _respawn_crashed(self.data, prev.pos, prev.vel, prev.quat)
        obs = {k: v[0] for k, v in obs.items()}
        self.respawned = np.asarray(crashed[0])
        finished = np.asarray(obs["n_gates_passed"]) == self.data.gate_sequence.shape[0]
        new = finished & np.isnan(self.finish_times)
        self.finish_times[new] = int(self.data.steps[0]) / self.settings.freq
        return obs, reward, bool(finished.all()), truncated, info

    def sync_render(self):
        """Update the MuJoCo data of the sim, which renderers draw, to the current state."""
        self.data, self.sim.mjx_data = self._render_sync(self.data, self.sim.mjx_data)
        self.sim.mj_data.qpos[:] = np.asarray(self.sim.mjx_data.qpos)[0]
        self.sim.mj_data.mocap_pos[:] = np.asarray(self.sim.mjx_data.mocap_pos)[0]
        self.sim.mj_data.mocap_quat[:] = np.asarray(self.sim.mjx_data.mocap_quat)[0]
        # mj_forward would raise on drones that touch the floor, as drones are static mocap bodies
        mujoco.mj_kinematics(self.sim.mj_model, self.sim.mj_data)
        mujoco.mj_comPos(self.sim.mj_model, self.sim.mj_data)
        mujoco.mj_camlight(self.sim.mj_model, self.sim.mj_data)

    def reset_to_gates(self, mask: np.ndarray) -> dict:
        """Put drones at rest RESPAWN_DISTANCE before the last gate they passed, facing through it.

        Drones that have not passed a gate yet go back to their start pose.

        Args:
            mask: Which drones to reset, with shape (n_drones,).

        Returns:
            The observation after the reset.
        """
        n_passed = np.asarray(self.data.n_gates_passed[0])
        sequence = np.asarray(self.data.gate_sequence)
        directions = np.asarray(self.data.gate_sequence_direction)
        gates_pos = np.asarray(self.data.gates_pos[0])
        gates_quat = np.asarray(self.data.gates_quat[0])
        pos, quat = self.start_pos.copy(), self.start_quat.copy()
        for rank in np.flatnonzero(mask & (n_passed > 0)):
            gate, direction = sequence[n_passed[rank] - 1], directions[n_passed[rank] - 1]
            through = direction * R.from_quat(gates_quat[gate]).apply([1.0, 0.0, 0.0])
            pos[rank] = gates_pos[gate] - RESPAWN_DISTANCE * through
            quat[rank] = R.from_euler("z", math.atan2(through[1], through[0])).as_quat()
        self.data = _place_drones(self.data, mask[None], pos[None], quat[None])
        return {k: v[0] for k, v in _obs(self.data).items()}


@jax.jit
def _place_drones(data: EnvData, mask: Array, pos: Array, quat: Array) -> EnvData:
    """Put the drones in mask at rest at pos with orientation quat, and enable them again.

    Args:
        data: The env data.
        mask: Which drones to place, with shape (n_worlds, n_drones).
        pos: The new positions with shape (n_worlds, n_drones, 3).
        quat: The new orientations as scalar-last quaternions with shape (n_worlds, n_drones, 4).
    """
    m = mask[..., None]
    states = data.sim_data.states
    states = states.replace(
        pos=jp.where(m, pos, states.pos),
        quat=jp.where(m, quat, states.quat),
        vel=jp.where(m, 0.0, states.vel),
        ang_vel=jp.where(m, 0.0, states.ang_vel),
    )
    core = data.sim_data.core.replace(mjx_synced=False)  # Renderers have to sync the new poses
    return data.replace(
        sim_data=data.sim_data.replace(states=states, core=core),
        disabled_drones=data.disabled_drones & ~mask,
        last_drone_pos=jp.where(m, pos, data.last_drone_pos),  # No gate passes on the way
    )


@jax.jit
def _respawn_crashed(
    data: EnvData, prev_pos: Array, prev_vel: Array, prev_quat: Array
) -> tuple[EnvData, dict[str, Array], Array]:
    """Respawn crashed drones at rest behind the point where they crashed, with the same heading.

    Args:
        data: The env data after the step in which the drones crashed.
        prev_pos: The drone positions before that step.
        prev_vel: The drone velocities before that step.
        prev_quat: The drone orientations before that step.

    Returns:
        The env data, the observation, and which drones crashed.
    """
    crashed = data.disabled_drones & (data.n_gates_passed < data.gate_sequence.shape[0])
    x, y, z, w = jp.moveaxis(prev_quat, -1, 0)
    yaw = jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
    zeros = jp.zeros_like(yaw)
    heading = jp.stack([jp.cos(yaw), jp.sin(yaw), zeros], axis=-1)
    speed = jp.linalg.norm(prev_vel, axis=-1, keepdims=True)
    # Drones that crash at rest, e.g., right after a respawn, move back against their heading
    direction = jp.where(speed > 0.1, prev_vel / jp.maximum(speed, 1e-6), heading)
    pos = prev_pos - RESPAWN_DISTANCE * direction
    pos = jp.clip(pos, data.pos_limit_low + 0.1, data.pos_limit_high - 0.1)
    quat = jp.stack([zeros, zeros, jp.sin(yaw / 2), jp.cos(yaw / 2)], axis=-1)
    data = _place_drones(data, crashed, pos, quat)
    return data, race_core.obs(data), crashed


_obs = jax.jit(race_core.obs)
