import numpy as np
import pytest

from lsy_drone_racing.game.sounds import CHUNK, EFFECT_LEVEL, SAMPLE_RATE, EngineSound, effects


def pitch(samples: np.ndarray) -> float:
    """Return the frequency in Hz of the loudest part of the samples."""
    freqs = np.fft.rfftfreq(samples.size, 1 / SAMPLE_RATE)
    return freqs[np.argmax(np.abs(np.fft.rfft(samples)))]


def steady_engines(thrust: float, n_drones: int = 1) -> np.ndarray:
    """Return 1.2 s of the engines of drones that fly with the same thrust for a while."""
    engine = EngineSound(n_drones)
    engine.chunk(np.full(n_drones, thrust))  # Ramps up from the engines off
    return np.concatenate([engine.chunk(np.full(n_drones, thrust)) for _ in range(20)])


@pytest.mark.unit
def test_engine_chunk():
    chunk = EngineSound(4).chunk(np.array([0.0, 0.3, 0.6, 1.0]))
    assert chunk.shape == (round(CHUNK * SAMPLE_RATE),)
    assert 0.01 < np.abs(chunk).max() <= 1.0


@pytest.mark.unit
def test_engine_pitch_and_loudness_rise_with_thrust():
    samples = [steady_engines(thrust) for thrust in (0.2, 0.5, 0.8)]
    pitches = [pitch(s) for s in samples]
    assert 100 < pitches[0] < pitches[1] < pitches[2] < 400  # Hz, the buzz of small propellers
    loudness = [np.sqrt(np.mean(s**2)) for s in samples]
    assert loudness[0] < loudness[1] < loudness[2]


@pytest.mark.unit
def test_engines_silent_without_thrust():
    assert not steady_engines(0.0).any()


@pytest.mark.unit
def test_engines_of_many_drones_do_not_clip():
    assert np.abs(steady_engines(1.0, 8)).max() < 1.0


@pytest.mark.unit
def test_effects():
    sounds = effects()
    assert set(sounds) == {"count", "go", "gate", "crash", "finish"}
    for wave in sounds.values():
        assert wave.ndim == 1
        assert np.abs(wave).max() == pytest.approx(EFFECT_LEVEL)
        assert 0.2 < wave.size / SAMPLE_RATE < 1.5
        assert np.abs(wave[-SAMPLE_RATE // 100 :]).max() < 0.05 * EFFECT_LEVEL  # Ends without click
    assert sounds["count"].size / SAMPLE_RATE < 1.0  # Ends before the next count
    assert pitch(sounds["count"]) < pitch(sounds["go"])
