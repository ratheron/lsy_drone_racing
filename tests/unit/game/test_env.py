import numpy as np
import pytest
from crazyflow.dynamics import load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.game.env import RESPAWN_DISTANCE, TRACKS_DIR, GameEnv
from lsy_drone_racing.game.settings import CONTROL_FREQS, SIM_FREQS
from lsy_drone_racing.utils import load_config


def make_env(n_drones: int = 1, control_freq: int = 50, sim_freq: int = 500) -> GameEnv:
    track = load_config(TRACKS_DIR / "figure8.toml")
    env = GameEnv(track, n_drones, control_freq, sim_freq, time_limit=60.0)
    env.reset()
    return env


def hover(n_drones: int) -> np.ndarray:
    thrust = load_params("first_principles", "cf21B_500")["mass"] * 9.81
    return np.tile([0.0, 0.0, 0.0, thrust], (n_drones, 1)).astype(np.float32)


def set_state(env: GameEnv, pos: list, vel: list, quat: list | None = None):
    states = env.data.sim_data.states
    states = states.replace(
        pos=states.pos.at[0].set(np.array(pos)),
        vel=states.vel.at[0].set(np.array(vel)),
        quat=states.quat if quat is None else states.quat.at[0].set(np.array(quat)),
    )
    sim_data = env.data.sim_data.replace(states=states)
    env.data = env.data.replace(sim_data=sim_data, last_drone_pos=states.pos)


@pytest.mark.unit
def test_crashed_drone_respawns_behind_crash():
    env = make_env()
    top = float(env.data.pos_limit_high[2])
    pos = [0.0, 0.0, top - 0.02]
    set_state(env, [pos], [[0.0, 0.0, 3.0]])  # Flies through the ceiling of the arena
    obs, _, terminated, _, _ = env.step(hover(1))
    assert not np.asarray(env.data.disabled_drones).any()
    assert env.respawned[0]
    assert not terminated
    assert np.allclose(obs["pos"][0], np.array(pos) - [0.0, 0.0, RESPAWN_DISTANCE], atol=1e-5)
    assert np.allclose(obs["vel"][0], 0.0)
    env.close()


@pytest.mark.unit
def test_drone_crashing_at_rest_respawns_behind_its_heading():
    env = make_env()
    set_state(env, [[-4.0, 0.0, 1.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 1.0]])  # In a pole
    obs, *_ = env.step(hover(1))
    assert not np.asarray(env.data.disabled_drones).any()
    assert np.allclose(obs["pos"][0], [-4.0 - RESPAWN_DISTANCE, 0.0, 1.0], atol=1e-5)
    env.close()


@pytest.mark.unit
def test_finished_drone_stays_disabled_with_finish_time():
    env = make_env()
    n_passes = env.data.gate_sequence.shape[0]
    env.data = env.data.replace(n_gates_passed=env.data.n_gates_passed.at[...].set(n_passes))
    _, _, terminated, _, _ = env.step(hover(1))
    assert np.asarray(env.data.disabled_drones).all()
    assert terminated
    assert env.finish_times[0] == pytest.approx(1 / 50)
    env.close()


@pytest.mark.unit
def test_reset_to_gates():
    """Drones go back before their last gate, or to their start before passing a gate.

    The last gate of the first drone is the upper gate of the split-S, passed in reverse.
    """
    env = make_env(n_drones=2)
    env.data = env.data.replace(n_gates_passed=env.data.n_gates_passed.at[0].set([3, 0]))
    set_state(env, [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    obs = env.reset_to_gates(np.array([True, True]))
    assert np.allclose(obs["pos"][0], [5.5 + RESPAWN_DISTANCE, 0.0, 2.46], atol=1e-5)
    assert np.allclose(R.from_quat(obs["quat"][0]).apply([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0])
    assert np.allclose(obs["pos"][1], env.start_pos[1], atol=1e-5)
    assert np.allclose(obs["vel"], 0.0)
    env.close()


@pytest.mark.unit
def test_frequencies_fly_alike():
    """Every combination of the frequencies in the settings flies a drone like the defaults."""
    heights = {}
    for control_freq in CONTROL_FREQS:
        for sim_freq in SIM_FREQS:
            env = make_env(control_freq=control_freq, sim_freq=sim_freq)
            set_state(env, [[0.0, 0.0, 2.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 1.0]])
            for _ in range(control_freq):  # 1s
                obs, *_ = env.step(hover(1))
            up = R.from_quat(np.asarray(obs["quat"][0])).apply([0.0, 0.0, 1.0])
            assert up[2] > np.cos(0.05), f"Tilted at {control_freq} Hz control, {sim_freq} Hz sim"
            heights[(control_freq, sim_freq)] = float(obs["pos"][0][2])
            env.close()
    assert all(abs(z - heights[(50, 500)]) < 0.05 for z in heights.values()), heights
