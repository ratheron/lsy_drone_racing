"""Race multiple drones in split screen, showing each drone's FPV camera in a grid.

Run as:

    $ pixi run -e gamepad python scripts/split_screen.py --config multi_gamepad.toml

To fly all drones with the gamepad state controller instead of the controllers in the config, run:

    $ pixi run -e gamepad python scripts/split_screen.py --controller state_input_multi.py \
        --control_mode state

Every connected gamepad adds a player, up to the number of start positions in the config. Player n
flies drone n with the n-th connected gamepad, using the n-th controller, env kwargs and start
position of the config. Drones that crash respawn at rest 0.5m behind the point where they crashed.
The race ends when all drones have finished or the time runs out. Close the window or press Escape
to end the race early.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

os.environ["SCIPY_ARRAY_API"] = "1"  # crazyflow requires this before scipy is imported
# SDL would draw the window with OpenGL, which breaks once MuJoCo's renderer switches the OpenGL
# context, and leaves the window black. A software window does not use OpenGL
os.environ["SDL_FRAMEBUFFER_ACCELERATION"] = "0"

import fire
import mujoco
import numpy as np
import pygame
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.envs import race_core
from lsy_drone_racing.envs.multi_drone_race import MultiDroneRaceEnv
from lsy_drone_racing.utils import load_config, load_controller

logger = logging.getLogger(__name__)

WINDOW_SIZE = (1280, 720)


def main(
    config: str = "multi_gamepad.toml",
    controller: str | None = None,
    control_mode: str | None = None,
):
    """Run one race in real time and render the FPV camera of every drone.

    Args:
        config: The path to the configuration file. Assumes the file is in `config/`.
        controller: The controller file in `lsy_drone_racing/control/` for all players. If None,
            the controllers in the config are used.
        control_mode: The control mode of all drones, "state" or "attitude". Has to match the
            controllers. If None, the control mode in the config is used.
    """
    config = load_config(Path(__file__).parents[1] / "config" / config)
    pygame.init()
    n_players = pygame.joystick.get_count()
    assert n_players > 0, "No gamepad found. Connect one gamepad per player"
    n_slots = len(config.env.track.drones)
    assert n_players <= n_slots, (
        f"Found {n_players} gamepads, but the config only has {n_slots} start positions"
    )
    config.controller = config.controller[:n_players]
    config.env.kwargs = config.env.kwargs[:n_players]
    config.env.track.drones = config.env.track.drones[:n_players]
    freqs = {kwargs["freq"] for kwargs in config.env.kwargs}
    assert len(freqs) == 1, f"All controllers must run at the same frequency, got {freqs}"
    config.env.freq = freqs.pop()
    n_gates, n_passes = len(config.env.track.gates), len(config.env.track.gate_order)
    assert n_passes % n_gates == 0, "Each lap must pass through all gates once"
    control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
    files = [controller] * n_players if controller else [c["file"] for c in config.controller]
    controller_classes = [load_controller(control_path / file) for file in files]

    # gymnasium.make would not forward max_episode_steps to the env, so we create it directly
    env = MultiDroneRaceEnv(
        freq=config.env.freq,
        sim_config=config.sim,
        track=config.env.track,
        sensor_range=config.env.kwargs[0]["sensor_range"],
        control_mode=control_mode or config.env.kwargs[0]["control_mode"],
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=config.env.seed,
        max_episode_steps=config.env.max_episode_steps,
    )
    env = JaxToNumpy(env)
    n_drones = env.unwrapped.sim.n_drones
    assert len(controller_classes) == n_drones, "Each drone needs exactly one controller"

    pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
    pygame.display.set_caption("Drone race")
    font = pygame.font.Font(None, 40)
    rows = math.ceil(math.sqrt(n_drones))  # Prefer stacking wide panels over narrow columns
    cols = math.ceil(n_drones / rows)
    sim = env.unwrapped.sim
    renderer = None  # Created for the current window size in the loop
    gate_body_ids = [sim.mj_model.body(f"gate:{i}").id for i in range(n_gates)]
    highlight_size = np.array([0.005, *np.asarray(env.unwrapped.data.gate_size) / 2])
    highlight_rgba = np.array([1.0, 0.5, 0.0, 0.4], dtype=np.float32)

    obs, info = env.reset()
    controllers = [
        cls(obs, info | {"rank": rank}, config) for rank, cls in enumerate(controller_classes)
    ]
    actions = np.zeros(env.action_space.shape, dtype=np.float32)
    finish_times = np.full(n_drones, np.nan)
    clock = pygame.time.Clock()
    step, running = 0, True
    while running:
        disabled = np.asarray(env.unwrapped.data.disabled_drones[0])
        infos = [info | {"rank": rank} for rank in range(n_drones)]
        for rank, ctrl in enumerate(controllers):
            if not disabled[rank]:
                actions[rank] = ctrl.compute_control(obs, infos[rank])
        prev_pos, prev_vel, prev_quat = obs["pos"], obs["vel"], obs["quat"]
        obs, reward, terminated, truncated, info = env.step(actions)
        step += 1
        finish_times[(obs["n_gates_passed"] == n_passes) & np.isnan(finish_times)] = (
            step / config.env.freq
        )
        for rank, ctrl in enumerate(controllers):
            if not disabled[rank]:
                ctrl.step_callback(actions[rank], obs, reward, terminated, truncated, infos[rank])

        # The env disables crashed drones, so we put them back 0.5m against their flight direction
        data = env.unwrapped.data
        crashed = np.flatnonzero(np.asarray(data.disabled_drones[0]) & np.isnan(finish_times))
        if crashed.size:
            vel = prev_vel[crashed]
            back = -0.5 * vel / (np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-6)
            limit_low, limit_high = np.asarray(data.pos_limit_low), np.asarray(data.pos_limit_high)
            pos = np.clip(prev_pos[crashed] + back, limit_low + 0.1, limit_high - 0.1)
            yaw = R.from_quat(prev_quat[crashed]).as_euler("xyz")[:, 2]
            states = data.sim_data.states.replace(
                pos=data.sim_data.states.pos.at[0, crashed].set(pos),
                quat=data.sim_data.states.quat.at[0, crashed].set(
                    R.from_euler("z", yaw[:, None]).as_quat()
                ),
                vel=data.sim_data.states.vel.at[0, crashed].set(0.0),
                ang_vel=data.sim_data.states.ang_vel.at[0, crashed].set(0.0),
            )
            env.unwrapped.data = data.replace(
                sim_data=data.sim_data.replace(states=states),
                disabled_drones=data.disabled_drones.at[0, crashed].set(False),
                last_drone_pos=data.last_drone_pos.at[0, crashed].set(pos),
            )
            obs = {k: np.asarray(v[0]) for k, v in race_core.obs(env.unwrapped.data).items()}
            for rank in crashed:
                controllers[rank].reset()  # Setpoints would steer back to the crash

        # Sync the MuJoCo data with the sim like Sim.render(), which only renders a single camera.
        # mj_forward would raise on drones touching the floor, as drones are static mocap bodies
        env.unwrapped.data, sim.mjx_data = env.unwrapped._render_sync(
            env.unwrapped.data, sim.mjx_data
        )
        sim.mj_data.qpos[:] = sim.mjx_data.qpos[0]
        sim.mj_data.mocap_pos[:] = sim.mjx_data.mocap_pos[0]
        sim.mj_data.mocap_quat[:] = sim.mjx_data.mocap_quat[0]
        mujoco.mj_kinematics(sim.mj_model, sim.mj_data)
        mujoco.mj_comPos(sim.mj_model, sim.mj_data)
        mujoco.mj_camlight(sim.mj_model, sim.mj_data)
        screen = pygame.display.get_surface()  # Follows the window size
        panel_size = (screen.get_width() // cols, screen.get_height() // rows)
        if renderer is None or (renderer.width, renderer.height) != panel_size:
            if renderer is not None:
                renderer.close()
            sim.mj_model.vis.global_.offwidth, sim.mj_model.vis.global_.offheight = panel_size
            renderer = mujoco.Renderer(sim.mj_model, height=panel_size[1], width=panel_size[0])
        for rank in range(n_drones):
            renderer.update_scene(sim.mj_data, camera=f"fpv_cam:{rank}")
            n_passed = obs["n_gates_passed"][rank]
            if not np.isnan(finish_times[rank]):
                status = f"finished in {finish_times[rank]:.2f} s"
            else:
                lap, gate = n_passed // n_gates + 1, n_passed % n_gates + 1
                status = f"lap {lap}/{n_passes // n_gates}  gate {gate}/{n_gates}"
                # Fill the next gate's opening in this player's view only
                gate_body_id = gate_body_ids[obs["gate_sequence"][rank][n_passed]]
                mujoco.mjv_initGeom(
                    renderer.scene.geoms[renderer.scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_BOX,
                    highlight_size,
                    sim.mj_data.xpos[gate_body_id],
                    sim.mj_data.xmat[gate_body_id],
                    highlight_rgba,
                )
                renderer.scene.ngeom += 1
            frame = renderer.render()  # Must outlive the panel, which shares its memory
            panel = pygame.image.frombuffer(frame, panel_size, "RGB")
            panel.blit(font.render(f"P{rank + 1}  {status}", True, "white", "black"), (8, 8))
            pos = ((rank % cols) * panel_size[0], (rank // cols) * panel_size[1])
            screen.blit(panel, pos)
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False
        running &= not truncated and np.isnan(finish_times).any()
        clock.tick(config.env.freq)  # Run in real time

    for ctrl in controllers:
        ctrl.episode_callback()
    lines = [
        f"P{rank + 1}: " + ("DNF" if np.isnan(t) else f"{t:.2f} s")
        for rank, t in enumerate(finish_times)
    ]
    logger.info("Race results:\n" + "\n".join(lines))
    renderer.close()
    env.close()
    pygame.quit()


if __name__ == "__main__":
    logging.basicConfig()
    logger.setLevel(logging.INFO)
    fire.Fire(main, serialize=lambda _: None)
