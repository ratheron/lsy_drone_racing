"""Plays the sounds of a race through pygame's mixer, at the volumes of the audio settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pygame

from lsy_drone_racing.game.sounds import SAMPLE_RATE, EngineSound, effects

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.game.settings import Settings


class RaceSounds:
    """The engines of all drones, and the effects of the countdown and of the players' events.

    Channel 0 of the mixer streams the engines. Volumes follow the settings while they change.
    """

    def __init__(self, settings: Settings, n_drones: int, n_players: int):
        """Synthesize the effects for a race of n_drones drones, the first n_players of players."""
        # The game opens the mixer in this format, see scripts/game.py
        assert pygame.mixer.get_init() == (SAMPLE_RATE, -16, 1), pygame.mixer.get_init()
        self.settings = settings
        self.n_players = n_players
        self.engine = EngineSound(n_drones)
        self.effects = {name: _sound(wave) for name, wave in effects().items()}
        pygame.mixer.set_reserved(1)
        self.channel = pygame.mixer.Channel(0)

    def engines(self, thrust: NDArray):
        """Keep a chunk of the engines queued, for each drone's thrust as share of its max."""
        # A queue on an idle channel plays at once. Checking get_busy instead would race with
        # the mixer's thread, which starts the queued chunk, and could skip it
        if self.channel.get_queue() is None:
            self.channel.queue(self._engine_chunk(thrust))

    def play(self, events: list[tuple[str, int | None]]):
        """Play the effects of race events as (name, drone), see `sounds.effects`, except bots'."""
        volume = self.settings.master_volume * self.settings.effects_volume / 100**2
        for name, drone in events:
            if drone is None or drone < self.n_players:
                self.effects[name].set_volume(volume)
                self.effects[name].play()

    def _engine_chunk(self, thrust: NDArray) -> pygame.mixer.Sound:
        sound = _sound(self.engine.chunk(thrust))
        sound.set_volume(self.settings.master_volume * self.settings.drone_volume / 100**2)
        return sound


def _sound(samples: NDArray) -> pygame.mixer.Sound:
    return pygame.mixer.Sound(buffer=(samples * 32767).astype(np.int16).tobytes())
