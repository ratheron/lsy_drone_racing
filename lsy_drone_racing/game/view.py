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
GATE_OPENING = 0.4  # m between the boards of gates at gate scale 1
GATE_ARROW_RGBA = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
GHOST_RGBA = np.array([0.75, 0.9, 1.0, 0.35], dtype=np.float32)
GHOST_FADE = (0.2, 0.7)  # m from the camera where the ghost starts to show and where it fully shows
ARROW_COLOR = (255, 140, 0)


class RaceView:
    """Renders the race from a drone's camera or from behind it, with its next gate highlighted.

    An arrow in the highlighted gate points to the gate after it.

    A ghost, i.e., a see-through copy of the first drone, can fly along, e.g., a recorded run.
    """

    def __init__(self, env: GameEnv):
        """Prepare the view of a race. The renderer opens with the first frame."""
        self.env = env
        model = env.sim.mj_model
        self.gate_ids = [model.body(f"gate:{i}").id for i in range(len(env.track.gates))]
        self.drone_ids = [model.body(f"drone:{i}").id for i in range(env.sim.n_drones)]
        self.fpv_ids = [model.camera(f"fpv_cam:{i}").id for i in range(env.sim.n_drones)]
        self.fpv_quats = model.cam_quat[self.fpv_ids].copy()  # Looking straight ahead
        # The gate check counts a larger opening, whose highlight would overlap the boards
        opening = GATE_OPENING * env.track.get("gate_scale", 1.0)
        self.highlight_size = np.array([0.005, opening / 2, opening / 2])
        self.arrow_length = 0.75 * opening
        # The bodies of the first drone, e.g., its frame and propellers, which the ghost copies
        root = model.body_rootid[self.drone_ids[0]]
        self.ghost_bodies = np.flatnonzero(model.body_rootid == root)
        self.renderer = None

    def color_drones(self, colors: list[tuple[int, int, int]]):
        """Color the propellers and prop guards of each drone, e.g., in the color of its player."""
        model = self.env.sim.mj_model
        for geom in range(model.ngeom):
            body = model.body(model.geom_bodyid[geom]).name
            is_mesh = model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            mesh = model.mesh(model.geom_dataid[geom]).name if is_mesh else ""
            if body.startswith("prop") or mesh.startswith("prop-guards"):
                drone = int(body.rsplit(":", 1)[1])
                model.geom_matid[geom] = -1
                model.geom_rgba[geom] = [*(np.array(colors[drone]) / 255), 1.0]

    def tilt_cameras(self, tilts: list[float]):
        """Tilt the FPV cameras of the first drones up by an angle in rad each, e.g., per player."""
        model = self.env.sim.mj_model
        for camera, quat, tilt in zip(self.fpv_ids, self.fpv_quats, tilts):
            # Up turns about the drone's y axis, which points left, by a negative angle
            rotation = R.from_euler("y", -tilt) * R.from_quat(quat, scalar_first=True)
            model.cam_quat[camera] = rotation.as_quat(scalar_first=True)

    def render(
        self,
        size: tuple[int, int],
        drone: int,
        chase: bool,
        next_gate: int,
        after_gate: int | None,
        ghost: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Render the current state of the race. Call `GameEnv.sync_render` before.

        Args:
            size: The width and height of the image in pixels.
            drone: The drone whose camera to render from.
            chase: Render from behind the drone instead of from its camera.
            next_gate: The gate to highlight.
            after_gate: The gate after the next one, to which the arrow points, or None.
            ghost: The position and scalar-last orientation quaternion of the ghost, or None.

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
        if after_gate is not None and scene.ngeom < scene.maxgeom:
            center = data.xpos[self.gate_ids[next_gate]]
            direction = data.xpos[self.gate_ids[after_gate]] - center
            half = self.arrow_length / 2 * direction / np.linalg.norm(direction)
            geom = scene.geoms[scene.ngeom]
            arrow = mujoco.mjtGeom.mjGEOM_ARROW
            mujoco.mjv_initGeom(geom, arrow, np.zeros(3), np.zeros(3), np.zeros(9), GATE_ARROW_RGBA)
            mujoco.mjv_connector(geom, arrow, self.arrow_length / 12, center - half, center + half)
            geom.emission = 0.6
            scene.ngeom += 1
        if ghost is not None:
            self._add_ghost(*ghost)
        return self.renderer.render()

    def _add_ghost(self, pos: np.ndarray, quat: np.ndarray):
        """Add a see-through copy of the first drone's geoms at a pose to the scene."""
        model, data, scene = self.env.sim.mj_model, self.env.sim.mj_data, self.renderer.scene
        distance = np.linalg.norm(pos - np.asarray(scene.camera[0].pos))
        fade = np.clip((distance - GHOST_FADE[0]) / (GHOST_FADE[1] - GHOST_FADE[0]), 0.0, 1.0)
        if fade == 0:  # Right in front of the camera, the ghost would block the view
            return
        rgba = GHOST_RGBA * np.array([1.0, 1.0, 1.0, fade], dtype=np.float32)
        drone = self.drone_ids[0]
        drone_rot = data.xmat[drone].reshape(3, 3)
        ghost_rot = R.from_quat(quat).as_matrix()
        for i in range(scene.ngeom):
            geom = scene.geoms[i]
            if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM:
                continue
            if model.geom_bodyid[geom.objid] not in self.ghost_bodies:
                continue
            if scene.ngeom >= scene.maxgeom:
                return
            # The geom's pose relative to the drone, moved to the ghost
            rel_pos = drone_rot.T @ (geom.pos - data.xpos[drone])
            rel_mat = drone_rot.T @ geom.mat.reshape(3, 3)
            copy = scene.geoms[scene.ngeom]
            mat = (ghost_rot @ rel_mat).flatten()
            mujoco.mjv_initGeom(copy, geom.type, geom.size, ghost_rot @ rel_pos + pos, mat, rgba)
            copy.dataid = geom.dataid  # The mesh of mesh geoms
            scene.ngeom += 1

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
