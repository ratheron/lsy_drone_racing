import json
from pathlib import Path

import pytest

from lsy_drone_racing.game.settings import Settings, load_settings, save_settings


@pytest.mark.unit
def test_settings_round_trip(tmp_path: Path):
    path = tmp_path / "DroneRacing" / "settings.json"
    settings = Settings(
        control_freq=100,
        sim_freq=1000,
        camera_tilt="Max",
        control_mode="State",
        fullscreen=True,
        resolution=(1920, 1080),
        framerate=144,
        music_volume=30,
    )
    save_settings(settings, path)
    assert load_settings(path) == settings


@pytest.mark.unit
def test_settings_default_without_file(tmp_path: Path):
    assert load_settings(tmp_path / "settings.json") == Settings()


@pytest.mark.unit
def test_settings_unknown_key(tmp_path: Path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"resolution": [1280, 720], "volume": 50}))
    with pytest.raises(TypeError):
        load_settings(path)
