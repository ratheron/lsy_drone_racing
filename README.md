# Autonomous Drone Racing Challenge

<div align="center">
  <a href="https://github.com/learnsyslab/crazyflow">
    <img width="800" height="450" src="docs/img/race.gif">
  </a>
  <br/>
  <sub><sup style="font-size: 0.8em;"><a href="https://github.com/learnsyslab/crazyflow">Powered by Crazyflow</a></sup></sub>
  </br>
  </br>
</div>

[![Python Version]][Python Version URL] [![Ruff Check]][Ruff Check URL] [![Documentation Status]][Documentation Status URL] [![Tests]][Tests URL]

[Python Version]: https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue  
[Python Version URL]: https://www.python.org  

[Ruff Check]: https://github.com/learnsyslab/lsy_drone_racing/actions/workflows/ruff.yml/badge.svg?style=flat-square  
[Ruff Check URL]: https://github.com/learnsyslab/lsy_drone_racing/actions/workflows/ruff.yml  

[Documentation Status]: https://github.com/learnsyslab/lsy_drone_racing/actions/workflows/docs.yml/badge.svg  
[Documentation Status URL]: https://learnsyslab.github.io/lsy_drone_racing/  

[Tests]: https://github.com/learnsyslab/lsy_drone_racing/actions/workflows/testing.yml/badge.svg  
[Tests URL]: https://github.com/learnsyslab/lsy_drone_racing/actions/workflows/testing.yml  

---

## Introduction

**LSY Autonomous Drone Racing** is a course project designed to help you develop and evaluate autonomous drone racing algorithms — both in simulation and on real Crazyflie hardware.  
Whether you’re new to drones or an experienced developer, this project provides a structured and practical way to explore high-speed autonomy, control, and perception in dynamic environments.

---

## Documentation

To get started, visit our [official documentation](https://learnsyslab.github.io/lsy_drone_racing/getting_started/general/).

---

## Dependencies

This project builds upon [**crazyflow**](https://github.com/learnsyslab/crazyflow), an open-source, high-speed, high-fidelity drone simulator with strong sim-to-real performance developed by the [Learning Systems Lab (LSY)](https://www.ce.cit.tum.de/lsy/home/) at TUM.

---

## Difficulty Levels

Each task setup — from track design to dynamics configuration — is defined by a TOML file (e.g., [`level0.toml`](config/level0.toml)).  
The configuration files specify progressive difficulty levels from easy (0) to hard (3):

|      Evaluation Scenario      | Rand. Inertial Properties | Randomized Obstacles, Gates | Random Tracks |             Notes              |
| :---------------------------: | :-----------------------: | :-------------------------: | :-----------: | :----------------------------: |
| [Level 0](config/level0.toml) |           *No*            |            *No*             |     *No*      |       Perfect knowledge        |
| [Level 1](config/level1.toml) |          **Yes**          |            *No*             |     *No*      |        Adaptive control        |
| [Level 2](config/level2.toml) |          **Yes**          |           **Yes**           |     *No*      |          Re-planning           |
| [Level 3](config/level3.toml) |          **Yes**          |           **Yes**           |    **Yes**    |        Online planning         |
|         **sim2real**          |     **Real hardware**     |           **Yes**           |    **Yes**    | Simulation-to-reality transfer |

---

## Online Competition

Throughout the semester, teams in the course will compete to achieve the fastest autonomous race completion times. 
Competition results visible in the [competition branch](https://github.com/learnsyslab/lsy_drone_racing/tree/competition).

> **Note:** Competition results **do not** directly affect your course grade.  
> However, they provide valuable feedback on the performance and robustness of your approach compared to others.

The competition environment always uses **difficulty level 2**.  
If your code fails the automated tests, it is likely to encounter the same issues in our evaluation environment.  
For full details, refer to the [documentation](https://learnsyslab.github.io/lsy_drone_racing/).

---

## Drone Racing Game

The `game` branch turns the race env into a game for one or more players with gamepads or the keyboard. Run it with `pixi run -e gamepad python scripts/game.py`. So far, it has a main menu, settings, a time trial with ghosts and a leaderboard, and local split-screen races against each other and bots.

### Roadmap

Items marked *(old)* exist in the old branch `split-screen-race`, mostly in `scripts/split_screen.py`, and can be ported from there.

**Races**
- Race cups: a series of races on different tracks and in different themes, with points by place
- More tracks
- Items like in Mario Kart *(old)*: item boxes between the gates with mushrooms (single and triple), green, red and blue shells that fly through the gates, squid ink, lightning, and rockets that fly the drone on autopilot. Players further back get stronger items, and the strongest have cooldowns
- A time limit for races *(old)*

**Look**
- Map themes *(old)*: dark, night with drone lamps and RGB LEDs, snow, desert, water, fog, and sky without a floor, with painted skies of clouds, stars, moon and suns. Also light studio looks
- Particles, which the particles setting turns down or off: crash explosions with a fireball and debris *(old)*, a fading 2s trail behind each drone in its color *(old)*, and effects for gates and items
- Gold, silver and bronze for the first three places *(old)*

**Sound**
- Engine sounds from each drone's thrust *(old)*, item sounds *(old)*, music, and effects for the countdown, gates and finish, at the volumes of the audio settings

**After the race**
- Finished players watch from above the track, with markers on the drones that are still racing *(old)*
- A leaderboard of multiplayer races with the fastest players and the most wins *(old)*

**Players and bots**
- RL bots of different levels
- Rate (acro) and state control besides attitude control *(old)*
- Up to 8 local players, names for all players *(old)*, and a choice of drone models
- Claude as the pilot of the bots, who sets their speed and talks during the race *(old)*
- LAN and online multiplayer

**Technical**
- Smooth races with 8 players and 8 bots, on tracks with 16 start positions. To test: pipelined rendering, in which the GPU draws the views while the CPU runs the next physics steps, one readback for all views, and 3D views at a lower resolution than the window. Together, they gave 50 fps with 6 players *(old)*
- Gamepads that keep working while the window has no focus, e.g., behind a terminal *(old)*
- Move the env changes marked "To be moved upstream" to upstream
- Move the multiplayer screens from the game script into their own module
- Test with real gamepads, on Windows, the standalone builds, and frame times on laptops
