import numpy as np
import pytest

from lsy_drone_racing.game.bots import DIFFICULTIES, Bot
from lsy_drone_racing.game.env import TRACKS_DIR, GameEnv
from lsy_drone_racing.utils import load_config


@pytest.mark.unit
def test_bots_finish_without_crashes():
    """A bot of each difficulty finishes the figure 8 without a crash, the faster the harder."""
    freq = 50
    env = GameEnv(load_config(TRACKS_DIR / "figure8.toml"), len(DIFFICULTIES), freq, 500)
    obs, _ = env.reset()
    bots = [Bot(i, speed, env.sim.drone) for i, speed in enumerate(DIFFICULTIES.values())]
    for bot in bots:
        bot.reset(obs)
    for _ in range(120 * freq):
        obs, _, terminated, _, _ = env.step(np.array([bot.command(obs, 1 / freq) for bot in bots]))
        assert not env.respawned.any()
        if terminated:
            break
    assert np.all(np.diff(env.finish_times) < 0), env.finish_times  # NaN if a bot did not finish
    env.close()
