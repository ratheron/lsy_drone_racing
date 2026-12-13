from pathlib import Path

import numpy as np
import pytest

from lsy_drone_racing.game import env
from lsy_drone_racing.game.env import START_POSITIONS, TRACKS_DIR, load_track

MIN_SPACING = 0.5  # m between start positions
CLEARANCE = 0.3  # m between start positions and the gates or obstacles, a drone and some margin


@pytest.mark.unit
@pytest.mark.parametrize("track", sorted(path.stem for path in TRACKS_DIR.glob("*.toml")))
def test_start_positions(track: str):
    """Each track has its start positions in the arena, apart and clear of gates and obstacles."""
    config = load_track(track)
    pos = np.array([drone["pos"] for drone in config.drones])
    assert len(pos) == START_POSITIONS
    limits = config.safety_limits
    assert np.all(pos > limits.pos_limit_low) and np.all(pos < limits.pos_limit_high)
    spacing = np.linalg.norm(pos[:, None] - pos[None], axis=-1)[np.triu_indices(len(pos), 1)]
    assert spacing.min() >= MIN_SPACING
    half_width = 0.36 * config.get("gate_scale", 1.0)  # m of the outer frame
    for gate in config.gates:
        assert gate["rpy"][:2] == [0.0, 0.0], "The check below holds for upright gates"
        # From above, a gate and its stand are a line across the gate center
        along = np.array([-np.sin(gate["rpy"][2]), np.cos(gate["rpy"][2])])
        rel = pos[:, :2] - np.array(gate["pos"][:2])
        closest = np.clip(rel @ along, -half_width, half_width)[:, None] * along
        assert np.linalg.norm(rel - closest, axis=-1).min() > CLEARANCE
    obstacles = np.array([obstacle["pos"] for obstacle in config.obstacles])
    assert np.linalg.norm(pos[:, None, :2] - obstacles[None, :, :2], axis=-1).min() > CLEARANCE


@pytest.mark.unit
def test_track_with_other_number_of_start_positions_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lines = (TRACKS_DIR / "figure8.toml").read_text().splitlines(keepends=True)
    start = lines.index("[[drones]]\n")  # Drop the first start position
    (tmp_path / "short.toml").write_text("".join(lines[:start] + lines[start + 5 :]))
    monkeypatch.setattr(env, "TRACKS_DIR", tmp_path)
    with pytest.raises(AssertionError, match="15 start positions"):
        load_track("short")
