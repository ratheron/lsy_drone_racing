"""Sounds of the race, synthesized as samples in [-1, 1] at SAMPLE_RATE.

The engines of the drones buzz with their thrust, and effects mark the countdown, gates, crashes and
finishes. `lsy_drone_racing.game.audio` plays them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.signal

if TYPE_CHECKING:
    from numpy.typing import NDArray

SAMPLE_RATE = 22050  # Hz
# s of engine sound per chunk. The engines lag up to two chunks behind the thrust, and frames that
# take longer than a chunk leave gaps
CHUNK = 0.06
ENGINE_LEVEL = 0.12  # Loudness of the engines, a quiet hum below the effects
EFFECT_LEVEL = 0.5  # Peak of the effects


class EngineSound:
    """The engine sounds of all drones, mixed into one stream that is synthesized chunk by chunk.

    Each drone buzzes with a pitch and loudness that rise with its thrust. Drones are slightly
    detuned against each other, so that several of them can be told apart.
    """

    def __init__(self, n_drones: int):
        """Start with all engines off."""
        self.detune = 1 + 0.035 * (np.arange(n_drones) - (n_drones - 1) / 2)
        self.phase = np.zeros(n_drones)
        self.freq = 110.0 * self.detune
        self.amp = np.zeros(n_drones)
        self.rng = np.random.default_rng()

    def chunk(self, thrust: NDArray) -> NDArray:
        """Return the next CHUNK s of samples for each drone's thrust as share of the max thrust."""
        freq = (110.0 + 230.0 * thrust) * self.detune
        # Ramp pitch and loudness from the last chunk, which avoids clicks
        ramp = np.linspace(0, 1, round(CHUNK * SAMPLE_RATE), endpoint=False)[:, None]
        f = self.freq + (freq - self.freq) * ramp
        amp = self.amp + (thrust - self.amp) * ramp
        phase = self.phase + np.cumsum(2 * np.pi * f / SAMPLE_RATE, axis=0)
        self.phase, self.freq, self.amp = phase[-1] % (2 * np.pi), freq, thrust
        # A buzz of the first harmonics, which sounds like small propellers
        wave = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.33 * np.sin(3 * phase)
        wave += 0.25 * np.sin(4 * phase) + 0.15 * self.rng.standard_normal(phase.shape)
        mix = (amp * wave).sum(axis=1) * ENGINE_LEVEL / np.sqrt(len(freq))
        return np.clip(mix, -1.0, 1.0)


def effects() -> dict[str, NDArray]:
    """Return the sound of each race event: "count" (3, 2, 1), "go", "gate", "crash", "finish"."""
    t = _time(0.7)
    noise = np.random.default_rng(0).standard_normal(t.size)
    noise = scipy.signal.sosfilt(scipy.signal.butter(2, 1500, fs=SAMPLE_RATE, output="sos"), noise)
    thud = np.sin(2 * np.pi * np.cumsum(np.geomspace(120.0, 40.0, t.size)) / SAMPLE_RATE)
    waves = {
        "count": _beep(587.0, 0.3),
        "go": _beep(1175.0, 0.8),
        "gate": np.concatenate([_beep(988.0, 0.07), _beep(1319.0, 0.3)]),
        "crash": noise / np.abs(noise).max() * np.exp(-t / 0.12) + thud * np.exp(-t / 0.15),
        "finish": np.concatenate(
            [_beep(f, 0.12) for f in (523.0, 659.0, 784.0)] + [_beep(1047.0, 0.9)]
        ),
    }
    return {name: EFFECT_LEVEL * wave / np.abs(wave).max() for name, wave in waves.items()}


def _time(duration: float) -> NDArray:
    return np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE


def _beep(freq: float, duration: float) -> NDArray:
    """A tone with its octave that starts within 5 ms and fades out over its duration."""
    t = _time(duration)
    tone = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
    return tone * np.minimum(t / 0.005, 1.0) * np.exp(-5 * t / duration)
