import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.game.env import TRACKS_DIR, GameEnv
from lsy_drone_racing.game.modes import MAX_SPEED, MAX_TILT, RATE, YAW_RATE, RateMode, StateMode
from lsy_drone_racing.utils import load_config


@pytest.mark.unit
def test_rate_mode_turns_at_stick_rate_and_holds_when_centered():
    mode = RateMode(0, hover_thrust=0.4, total_thrust_max=0.8)
    obs = {"quat": R.from_euler("z", 0.5).as_quat()[None]}
    mode.reset(obs)
    for _ in range(10):  # 0.1 s
        action = mode.command(np.array([1.0, 0.0, 0.0, 0.0]), obs, 0.01)
    assert np.allclose(action, [0.1 * RATE, 0.0, 0.5, 0.4], atol=1e-5)
    for _ in range(100):
        assert np.allclose(mode.command(np.zeros(4), obs, 0.01), action)
    mode.reset(obs)
    for _ in range(10):
        action = mode.command(np.array([0.0, 0.0, -1.0, 1.0]), obs, 0.01)
    assert np.allclose(action, [0.0, 0.0, 0.5 - 0.1 * YAW_RATE, 0.8], atol=1e-5)


@pytest.mark.unit
def test_rate_mode_does_not_flip():
    """Roll and pitch stop below the env's limit of pi / 2."""
    mode = RateMode(0, hover_thrust=0.4, total_thrust_max=0.8)
    obs = {"quat": np.array([[0.0, 0.0, 0.0, 1.0]])}
    mode.reset(obs)
    for _ in range(100):  # 1 s turns 4 rad
        action = mode.command(np.array([1.0, -1.0, 0.0, 0.0]), obs, 0.01)
        assert np.all(np.abs(action[:2]) <= MAX_TILT + 1e-6)
    assert action[0] == pytest.approx(MAX_TILT)
    assert MAX_TILT < np.pi / 2


@pytest.mark.unit
def test_state_mode_holds_position_and_flies_at_max_speed():
    freq = 50
    env = GameEnv(load_config(TRACKS_DIR / "figure8.toml"), 1, freq, 500)
    obs, _ = env.reset()
    mode = StateMode(0, env.sim.drone)
    mode.reset(obs)

    def fly(sticks: list[float], seconds: float) -> list[dict]:
        nonlocal obs
        trace = []
        for _ in range(round(seconds * freq)):
            obs, *_ = env.step(mode.command(np.array(sticks), obs, 1 / freq)[None])
            assert not env.respawned.any()
            trace.append(obs)
        return trace

    fly([0.0, 0.0, 0.0, -1.0], 1.0)  # Down on the floor does not hold up the takeoff
    assert fly([0.0, 0.0, 0.0, 1.0], 1.0)[-1]["pos"][0, 2] > 0.5
    fly([0.0, 0.0, 0.0, 0.0], 1.5)
    positions = np.array([o["pos"][0] for o in fly([0.0, 0.0, 0.0, 0.0], 2.0)])
    assert np.linalg.norm(positions - positions[0], axis=-1).max() < 0.03
    speed = np.linalg.norm(fly([0.0, 1.0, 0.0, 0.0], 3.0)[-1]["vel"][0, :2])
    assert speed == pytest.approx(MAX_SPEED, abs=0.1)
    env.close()
