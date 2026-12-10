"""This module wraps the gamepad StateController to handle batched multi-agent environments.

Each drone is flown with the gamepad whose index matches the drone's rank, i.e., player 1 uses the
first connected gamepad, player 2 the second, and so on.
"""

from __future__ import annotations  # Python 3.10 type hints

from typing import TYPE_CHECKING

from lsy_drone_racing.control.state_input import StateController as SingleStateController

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class StateController(SingleStateController):
    """Gamepad state controller for one drone of a multi-drone race."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the gamepad controller of the drone with index `info["rank"]`.

        Args:
            obs: The initial observation of the environment's state. See the environment's
                observation space for details.
            info: Additional environment information from the reset.
            config: The configuration of the environment.
        """
        self.rank = info["rank"]
        super().__init__({k: v[self.rank] for k, v in obs.items()}, info, config)

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the state command of this drone from its gamepad input.

        Args:
            obs: The current observation of the environment. See the environment's observation space
                for details.
            info: Optional additional information as a dictionary.

        Returns:
            The drone state command [x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz].
        """
        return super().compute_control({k: v[self.rank] for k, v in obs.items()}, info)
