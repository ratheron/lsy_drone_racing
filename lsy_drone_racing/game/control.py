"""Pilots and bots that fly in their own threads, so slow ones do not hold up the race."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from concurrent.futures import Future

    from numpy.typing import NDArray

    from lsy_drone_racing.game.bots import Bot
    from lsy_drone_racing.game.pilot import Pilot


class ControlThread:
    """Runs a pilot or bot in its own thread, which takes the latest observation once it is done.

    Controllers compute while the race renders, so fast ones act on the observation of the last
    step. Slow ones act on older observations instead of holding up the race. The first command
    resets the controller.
    """

    def __init__(self, controller: Pilot | Bot, freq: int, action: NDArray):
        """Start the thread of a controller.

        Args:
            controller: The pilot or bot.
            freq: The control frequency in Hz.
            action: The action until the controller's first command.
        """
        self.controller = controller
        self.freq = freq
        self._action = action
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future | None = None
        self._last_step: int | None = None
        self._reset = True

    def observe(self, obs: dict[str, NDArray], step: int):
        """Give the controller the observation of a step, unless it is busy with an older one.

        The controller gets the time since its last command, which spans the steps it skipped.
        """
        if self._future is not None and not self._future.done():
            return
        self.action()  # Keeps the action of the last command
        n_steps = step - self._last_step if self._last_step is not None else 1
        self._last_step = step
        self._future = self._executor.submit(self._command, obs, n_steps / self.freq, self._reset)
        self._reset = False

    def action(self) -> NDArray:
        """Return the action of the controller's last finished command."""
        if self._future is not None and self._future.done():
            self._action = self._future.result()  # Raises the errors of the controller
            self._future = None
        return self._action

    def reset(self):
        """Reset the controller before its next command, e.g., after its drone respawned."""
        self._reset = True

    def close(self):
        """Wait for the last command, raise its errors, and end the thread."""
        self._executor.shutdown()
        if self._future is not None:
            self._future.result()

    def _command(self, obs: dict[str, NDArray], dt: float, reset: bool) -> NDArray:
        """Reset the controller if asked to, and return its command."""
        if reset:
            self.controller.reset(obs)
        return self.controller.command(obs, dt)
