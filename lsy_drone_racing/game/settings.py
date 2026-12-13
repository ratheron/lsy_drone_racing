"""Settings of the game, which it keeps in a JSON file in the game's data folder."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

# Hz. The sim has to run a whole number of steps per control step, which these lists ensure
CONTROL_FREQS = [25, 50, 100]
SIM_FREQS = [100, 200, 500, 1000]
assert all(sim % control == 0 for sim in SIM_FREQS for control in CONTROL_FREQS)
FRAMERATES = [30, 60, 90, 120, 144, 240]
PARTICLES = ["Off", "Low", "High"]
VOLUMES = list(range(0, 101, 10))  # Percent
# Share of the drone's tilt at full stick by which the FPV camera tilts up. At 1, the camera looks
# level when the drone flies forward at full stick
CAMERA_TILTS = {"Forward": 0.0, "Medium": 0.5, "Max": 1.0}
# What the sticks set: the tilt, the rotation rate like the acro mode of FPV drones, or the velocity
CONTROL_MODES = ["Attitude", "Rate", "State"]
MAX_NAME_LENGTH = 16


@dataclasses.dataclass
class Settings:
    """Gameplay, video and audio settings of the game."""

    player_name: str = ""  # The game asks for it at the first start
    control_freq: int = 50  # Hz at which the race reads the gamepads and steps the drones
    sim_freq: int = 500  # Hz of the physics simulation
    camera_tilt: str = "Forward"  # See CAMERA_TILTS
    control_mode: str = "Attitude"  # See CONTROL_MODES
    fullscreen: bool = False
    resolution: tuple[int, int] = (1280, 720)  # Pixels of the window or the fullscreen mode
    framerate: int = 60
    particles: str = "High"
    master_volume: int = 100  # Percent, scales the other volumes
    drone_volume: int = 100
    music_volume: int = 100
    effects_volume: int = 100


def data_dir() -> Path:
    """Return the folder of the settings and records, in %APPDATA% or ~/.config."""
    if os.name == "nt":
        return Path(os.environ["APPDATA"]) / "DroneRacing"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "DroneRacing"


def settings_path() -> Path:
    """Return the settings file."""
    return data_dir() / "settings.json"


def load_settings(path: Path) -> Settings:
    """Load the settings from a file, or return the defaults if there is no file yet."""
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text())
    if "resolution" in data:  # Files of older versions miss newer settings
        data["resolution"] = tuple(data["resolution"])  # JSON has no tuples
    return Settings(**data)


def save_settings(settings: Settings, path: Path):
    """Save the settings to a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclasses.asdict(settings), indent=2))
