from pathlib import Path

import numpy as np
import pytest

from lsy_drone_racing.game.records import (
    Run,
    add_finish,
    best_times,
    ghost_path,
    load_run,
    save_run,
)


def make_run() -> Run:
    times = np.array([0.0, 0.5, 1.0])
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    quat[2] = [0.0, 0.0, 0.0, -1.0]  # The same orientation as the identity
    return Run(times, pos, quat, gate_times=np.array([0.4, 1.0]))


@pytest.mark.unit
def test_run_pose_interpolates():
    pos, quat = make_run().pose(0.75)
    assert np.allclose(pos, [1.5, 0.0, 0.0])
    assert np.allclose(np.abs(quat), [0.0, 0.0, 0.0, 1.0])  # The short way to -identity


@pytest.mark.unit
def test_run_pose_ends_at_the_finish():
    run = make_run()
    assert run.time == 1.0
    assert run.pose(1.01) is None


@pytest.mark.unit
def test_run_round_trip(tmp_path: Path):
    run = make_run()
    path = ghost_path(tmp_path, "figure8", "Ana")
    assert load_run(path) is None
    save_run(run, path)
    loaded = load_run(path)
    assert all(np.array_equal(a, b) for a, b in zip(vars(run).values(), vars(loaded).values()))


@pytest.mark.unit
def test_ghost_path_is_a_valid_file_name(tmp_path: Path):
    assert ghost_path(tmp_path, "figure8", "Ana/Bo:?").name == "figure8-Ana_Bo__.npz"


@pytest.mark.unit
def test_best_times_per_player(tmp_path: Path):
    path = tmp_path / "leaderboard.json"
    assert best_times(path, "figure8") == []
    for player, time in (("Ana", 30.0), ("Bo", 25.0), ("Ana", 20.0), ("Ana", 40.0)):
        add_finish(path, "figure8", player, time)
    add_finish(path, "other", "Cy", 10.0)
    assert best_times(path, "figure8") == [("Ana", 20.0), ("Bo", 25.0)]
