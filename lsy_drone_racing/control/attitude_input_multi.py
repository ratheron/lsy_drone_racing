"""This module wraps the gamepad AttitudeController to handle batched multi-agent environments.

Each drone is flown with the gamepad whose index matches the drone's rank, i.e., player 1 uses the
first connected gamepad, player 2 the second, and so on.
"""

from __future__ import annotations  # Python 3.10 type hints

from typing import TYPE_CHECKING

from lsy_drone_racing.control.attitude_input import AttitudeController as SingleAttitudeController

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class AttitudeController(SingleAttitudeController):
    """Gamepad attitude controller for one drone of a multi-drone race."""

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
        """Compute the attitude command of this drone from its gamepad input.

        Args:
            obs: The current observation of the environment. See the environment's observation space
                for details.
            info: Optional additional information as a dictionary.

        Returns:
            The orientation as roll, pitch, yaw angles, and the collective thrust
            [r_des, p_des, y_des, t_des] as a numpy array.
        """
        return super().compute_control({k: v[self.rank] for k, v in obs.items()}, info)
