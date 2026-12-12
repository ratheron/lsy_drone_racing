"""Records of the time trial: the finishes on the leaderboard, and the best runs as ghosts."""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path


@dataclasses.dataclass
class Run:
    """A run through a track, recorded at the control frequency from the start on."""

    times: np.ndarray  # s since the start, shape (T,)
    pos: np.ndarray  # Drone positions, shape (T, 3)
    quat: np.ndarray  # Drone orientations as scalar-last quaternions, shape (T, 4)
    gate_times: np.ndarray  # s since the start at which the drone passed each gate of the race

    @property
    def time(self) -> float:
        """The race time in s, i.e., when the drone passed the last gate."""
        return float(self.gate_times[-1])

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the position and orientation at time t, or None after the finish."""
        if t > self.time:
            return None
        i = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1))
        a = float(np.clip((t - self.times[i - 1]) / (self.times[i] - self.times[i - 1]), 0, 1))
        pos = (1 - a) * self.pos[i - 1] + a * self.pos[i]
        q0, q1 = self.quat[i - 1], self.quat[i]
        q1 = q1 if q0 @ q1 >= 0 else -q1  # The shorter way between both orientations
        quat = (1 - a) * q0 + a * q1
        return pos, quat / np.linalg.norm(quat)


def ghost_path(folder: Path, track: str, player: str) -> Path:
    """Return the file of a player's best run on a track, in the ghosts folder of a data folder."""
    name = re.sub(r"[^A-Za-z0-9_-]", "_", player)  # Names may contain characters that files may not
    return folder / "ghosts" / f"{track}-{name}.npz"


def load_run(path: Path) -> Run | None:
    """Load a run, or return None if there is no file."""
    if not path.exists():
        return None
    with np.load(path) as data:
        return Run(data["times"], data["pos"], data["quat"], data["gate_times"])


def save_run(run: Run, path: Path):
    """Save a run, e.g., a new best run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dataclasses.asdict(run))


def add_finish(path: Path, track: str, player: str, time: float):
    """Add a finish of a player on a track to the leaderboard file, which keeps every finish."""
    board = json.loads(path.read_text()) if path.exists() else {}
    date = datetime.now().isoformat(timespec="seconds")
    board.setdefault(track, []).append({"name": player, "time": time, "date": date})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # Replacing the file at once keeps it whole if the game stops
    tmp.write_text(json.dumps(board, indent=1))
    tmp.replace(path)


def best_times(path: Path, track: str) -> list[tuple[str, float]]:
    """Return the best time of each player on a track from the leaderboard file, fastest first."""
    board = json.loads(path.read_text()) if path.exists() else {}
    best = {}
    for finish in board.get(track, []):
        best[finish["name"]] = min(finish["time"], best.get(finish["name"], np.inf))
    return sorted(best.items(), key=lambda item: item[1])
