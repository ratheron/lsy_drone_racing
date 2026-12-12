import threading
import time

import numpy as np
import pytest

from lsy_drone_racing.game.control import ControlThread


class SlowController:
    """Records its calls and answers commands only once it may go on."""

    def __init__(self, fail: bool = False):
        """Create the controller, which raises an error at its first command if fail is set."""
        self.fail = fail
        self.calls = []
        self.go = threading.Event()

    def reset(self, obs: dict):
        """Record the reset."""
        self.calls.append(("reset", obs["step"]))

    def command(self, obs: dict, dt: float) -> np.ndarray:
        """Wait until the controller may go on, record the command, and return the step."""
        assert self.go.wait(5.0)
        self.calls.append(("command", obs["step"], dt))
        if self.fail:
            raise ValueError("Controller failed")
        return np.array([obs["step"]])


@pytest.mark.unit
def test_control_thread_takes_latest_observation():
    """A busy controller holds up nobody, then takes the latest observation and the time since."""
    controller = SlowController()
    control = ControlThread(controller, 10, np.array([-1.0]))
    try:
        control.observe({"step": 1}, 1)
        for step in (2, 3):  # The controller is busy with step 1 and skips these
            assert control.action() == -1.0
            control.observe({"step": step}, step)
        controller.go.set()
        deadline = time.monotonic() + 5.0
        while control.action() == -1.0:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert control.action() == 1.0
        control.observe({"step": 4}, 4)
    finally:
        control.close()
    assert controller.calls == [("reset", 1), ("command", 1, 0.1), ("command", 4, 0.3)]


@pytest.mark.unit
def test_control_thread_raises_controller_errors():
    """Errors of a controller raise, instead of leaving its drone at the last action."""
    controller = SlowController(fail=True)
    controller.go.set()
    control = ControlThread(controller, 10, np.array([-1.0]))
    control.observe({"step": 1}, 1)
    with pytest.raises(ValueError, match="Controller failed"):
        control.close()
