"""3D views of the race and the arrow to the next gate on top of them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pygame
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from lsy_drone_racing.game.env import GameEnv

HIGHLIGHT_RGBA = np.array([1.0, 0.5, 0.0, 0.4], dtype=np.float32)  # Next gate's opening
ARROW_COLOR = (255, 140, 0)


class RaceView:
    """Renders the race from a drone's camera or from behind it, with its next gate highlighted."""

    def __init__(self, env: GameEnv):
        """Prepare the view of a race. The renderer opens with the first frame."""
        self.env = env
        model = env.sim.mj_model
        self.gate_ids = [model.body(f"gate:{i}").id for i in range(len(env.track.gates))]
        self.drone_ids = [model.body(f"drone:{i}").id for i in range(env.sim.n_drones)]
        gate_size = np.asarray(env.data.gate_size)
        self.highlight_size = np.array([0.005, gate_size[0] / 2, gate_size[1] / 2])
        self.renderer = None

    def render(self, size: tuple[int, int], drone: int, chase: bool, next_gate: int) -> np.ndarray:
        """Render the current state of the race. Call `GameEnv.sync_render` before.

        Args:
            size: The width and height of the image in pixels.
            drone: The drone whose camera to render from.
            chase: Render from behind the drone instead of from its camera.
            next_gate: The gate to highlight.

        Returns:
            The RGB image with shape (height, width, 3).
        """
        model, data = self.env.sim.mj_model, self.env.sim.mj_data
        if self.renderer is None or (self.renderer.width, self.renderer.height) != size:
            self.close()
            model.vis.global_.offwidth, model.vis.global_.offheight = size
            self.renderer = mujoco.Renderer(model, height=size[1], width=size[0])
        camera = self._chase_camera(drone) if chase else f"fpv_cam:{drone}"
        self.renderer.update_scene(data, camera=camera)
        scene = self.renderer.scene
        if scene.ngeom < scene.maxgeom:
            gate = self.gate_ids[next_gate]
            geom = scene.geoms[scene.ngeom]
            box = mujoco.mjtGeom.mjGEOM_BOX
            mujoco.mjv_initGeom(
                geom, box, self.highlight_size, data.xpos[gate], data.xmat[gate], HIGHLIGHT_RGBA
            )
            scene.ngeom += 1
        return self.renderer.render()

    def close(self):
        """Close the renderer."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _chase_camera(self, drone: int) -> mujoco.MjvCamera:
        """Return a camera behind and above the drone that looks along its heading."""
        data = self.env.sim.mj_data
        heading = data.xmat[self.drone_ids[drone]].reshape(3, 3)[:, 0]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = data.xpos[self.drone_ids[drone]] + [0.0, 0.0, 0.1]
        camera.azimuth = math.degrees(math.atan2(heading[1], heading[0]))
        camera.elevation, camera.distance = -15.0, 0.8
        return camera


def draw_arrow(screen: pygame.Surface, pos: np.ndarray, quat: np.ndarray, target: np.ndarray):
    """Draw an arrow at the bottom of the screen that points from a drone to a target, like a map.

    Up on the screen is the drone's heading, so the arrow shows which way to turn. Heights do not
    count.
    """
    heading = R.from_quat(quat).as_matrix()[:2, 0]
    rel = np.asarray(target)[:2] - np.asarray(pos)[:2]
    if np.linalg.norm(heading) < 1e-6 or np.linalg.norm(rel) < 1e-6:
        return
    forward = heading / np.linalg.norm(heading)
    right = np.array([forward[1], -forward[0]])
    direction = np.array([rel @ right, -(rel @ forward)])  # Screen coordinates, y down
    direction /= np.linalg.norm(direction)
    side = np.array([-direction[1], direction[0]])
    size = screen.get_height() / 30
    origin = np.array([screen.get_width() / 2, screen.get_height() - 2.5 * size])
    shape = [(0.0, -1.0), (0.6, 0.55), (0.0, 0.2), (-0.6, 0.55)]  # (side, back) with the tip ahead
    corners = [tuple(origin + size * (a * side - b * direction)) for a, b in shape]
    pygame.draw.polygon(screen, ARROW_COLOR, corners)
    pygame.draw.polygon(screen, "black", corners, 2)
