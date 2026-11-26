"""Independent, non-combat toy navigation environment emitting doom_env observations.

This environment implements the exact Gymnasium spaces and ego-centric conventions
of ``doom_env`` (without ViZDoom or combat entities) so the full RL training,
checkpointing, logging, and ``DoomAgent`` evaluation pipeline can be verified fast
and deterministically.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from doom_env import action_space, observation_space
from doom_env import spaces as S
from doom_env.sensors import RAY_ITEM, RAY_WALL, TYPE_ID, ego_rotate

_RAY_ANGLES = np.arange(S.NUM_RAYS, dtype=np.float64) * (2.0 * math.pi / S.NUM_RAYS)
_HALF_FOV = math.radians(45.0)
_GOAL_ENTITY_TYPE = TYPE_ID["key"]


class ToyNavigationEnv(gym.Env):
    """2D ego-centric navigation in an empty square room toward a target beacon.

    Observation space: identical to ``doom_env.observation_space()``.
    Action space: identical to ``doom_env.action_space()`` (``MultiBinary(9)``).
    Non-combat: no enemies, weapons, or damage mechanics; only movement and turning
    affect state.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        room_size: float = 512.0,
        episode_steps: int = 60,
        move_speed: float = 14.0,
        strafe_speed: float = 10.0,
        turn_speed: float = 0.20,
        goal_radius: float = 40.0,
        render_buffers: bool = False,
    ) -> None:
        super().__init__()
        self.observation_space = observation_space()
        self.action_space = action_space()

        self.room_size = float(room_size)
        self.episode_steps = int(episode_steps)
        self.move_speed = float(move_speed)
        self.strafe_speed = float(strafe_speed)
        self.turn_speed = float(turn_speed)
        self.goal_radius = float(goal_radius)
        self.render_buffers = bool(render_buffers)

        self._rng = np.random.default_rng(0)
        self._px = 0.0
        self._py = 0.0
        self._heading = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._gx = 0.0
        self._gy = 0.0
        self._steps = 0
        self._prev_dist = 0.0

    # ------------------------------------------------------------------ gym API
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        margin = 64.0
        self._px = 140.0
        self._py = self.room_size * 0.5
        self._heading = float(self._rng.uniform(-0.25, 0.25))
        self._vx = 0.0
        self._vy = 0.0
        self._steps = 0

        # Place goal ahead at an off-axis angle so turning toward it is required.
        dist = float(self._rng.uniform(170.0, 230.0))
        sign = -1.0 if self._rng.random() < 0.5 else 1.0
        rel_angle = sign * float(self._rng.uniform(0.32, 0.72))
        world_angle = self._heading + rel_angle
        self._gx = float(np.clip(self._px + dist * math.cos(world_angle), margin, self.room_size - margin))
        self._gy = float(np.clip(self._py + dist * math.sin(world_angle), margin, self.room_size - margin))
        self._prev_dist = math.hypot(self._gx - self._px, self._gy - self._py)

        return self._observe(), self._info(reached=False)

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        a = np.asarray(action)
        if a.shape != self.action_space.shape or a.dtype.kind not in "biuf":
            raise ValueError(f"invalid action shape/dtype: {a.shape}, {a.dtype}")
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("action values must be in {0, 1}")

        # Buttons: 0:FWD, 1:BACK, 2:LEFT, 3:RIGHT, 4:TURN_L, 5:TURN_R
        fwd_cmd = float(a[0]) - float(a[1])
        strafe_cmd = float(a[3]) - float(a[2])
        turn_cmd = float(a[4]) - float(a[5])

        self._heading = (self._heading + turn_cmd * self.turn_speed + math.pi) % (2.0 * math.pi) - math.pi

        c, s = math.cos(self._heading), math.sin(self._heading)
        # Forward along (c, s); player-right along (s, -c) matching doom_env.sensors.ego_rotate
        dx = fwd_cmd * self.move_speed * c + strafe_cmd * self.strafe_speed * s
        dy = fwd_cmd * self.move_speed * s - strafe_cmd * self.strafe_speed * c

        margin = 16.0
        new_x = float(np.clip(self._px + dx, margin, self.room_size - margin))
        new_y = float(np.clip(self._py + dy, margin, self.room_size - margin))
        self._vx = (new_x - self._px) / S.FRAME_SKIP
        self._vy = (new_y - self._py) / S.FRAME_SKIP
        self._px, self._py = new_x, new_y
        self._steps += 1

        dist = math.hypot(self._gx - self._px, self._gy - self._py)
        progress = (self._prev_dist - dist) / 50.0
        self._prev_dist = dist

        # Dense progress + alignment shaping, plus terminal goal bonus.
        rel_angle = (math.atan2(self._gy - self._py, self._gx - self._px) - self._heading + math.pi) % (2.0 * math.pi) - math.pi
        align_bonus = 0.02 * math.cos(rel_angle)
        reward = float(progress + align_bonus - 0.01)

        reached = dist <= self.goal_radius
        if reached:
            reward += 2.0

        terminated = bool(reached)
        truncated = bool((not terminated) and (self._steps >= self.episode_steps))
        return self._observe(), reward, terminated, truncated, self._info(reached=reached)

    # ------------------------------------------------------------------ helpers
    def _observe(self) -> dict:
        rays = self._compute_rays()
        entities = self._compute_entities()

        fwd, right = ego_rotate(self._vx, self._vy, self._heading)
        vitals = np.zeros(len(S.VITALS_FIELDS), dtype=np.float32)
        vitals[S.VITALS_INDEX["health"]] = 100.0
        vitals[S.VITALS_INDEX["vel_forward"]] = float(fwd)
        vitals[S.VITALS_INDEX["vel_right"]] = float(right)

        rgb = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH, 3), dtype=np.uint8)
        depth = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH), dtype=np.uint8)
        if self.render_buffers:
            # Optional minimal depth cue for visual debugging; unused by sensor policy.
            depth[:] = int(np.clip(self._prev_dist / self.room_size * 255.0, 0, 255))

        return {
            "rgb": rgb,
            "depth": depth,
            "vitals": vitals,
            "rays": rays,
            "visible_entities": entities,
        }

    def _compute_rays(self) -> dict:
        angles = self._heading + _RAY_ANGLES
        dirs_x = np.cos(angles)
        dirs_y = np.sin(angles)

        # Ray distance to the 4 axis-aligned walls of [0, room_size]^2.
        t_walls = np.full(S.NUM_RAYS, np.inf, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            for target_x in (0.0, self.room_size):
                tx = (target_x - self._px) / dirs_x
                valid = (np.abs(dirs_x) > 1e-9) & (tx > 0.0)
                t_walls = np.minimum(t_walls, np.where(valid, tx, np.inf))
            for target_y in (0.0, self.room_size):
                ty = (target_y - self._py) / dirs_y
                valid = (np.abs(dirs_y) > 1e-9) & (ty > 0.0)
                t_walls = np.minimum(t_walls, np.where(valid, ty, np.inf))

        hit_type = np.full(S.NUM_RAYS, RAY_WALL, dtype=np.int64)
        dist = t_walls

        # Check intersection with goal circle (sensed as RAY_ITEM, matching doom_env).
        cx = self._gx - self._px
        cy = self._gy - self._py
        tc = dirs_x * cx + dirs_y * cy
        d2 = (cx * cx + cy * cy) - tc * tc
        r2 = (self.goal_radius * 0.5) ** 2
        inside = (tc > 0.0) & (d2 <= r2)
        t_goal = np.where(inside, np.maximum(tc - np.sqrt(np.maximum(r2 - d2, 0.0)), 0.0), np.inf)
        closer = t_goal < dist
        dist = np.where(closer, t_goal, dist)
        hit_type = np.where(closer, RAY_ITEM, hit_type)

        in_range = dist <= S.RAY_RANGE
        return {
            "distance": np.where(in_range, dist / S.RAY_RANGE, 1.0).astype(np.float32),
            "hit_type": np.where(in_range, hit_type, 0).astype(np.int64),
        }

    def _compute_entities(self) -> dict:
        feats = np.zeros((S.MAX_ENTITIES, len(S.ENTITY_FEATURES)), dtype=np.float32)
        etype = np.zeros(S.MAX_ENTITIES, dtype=np.int64)
        mask = np.zeros(S.MAX_ENTITIES, dtype=np.int8)

        dx = self._gx - self._px
        dy = self._gy - self._py
        edist = math.hypot(dx, dy)
        if edist > 1e-6:
            rel_angle = (math.atan2(dy, dx) - self._heading + math.pi) % (2.0 * math.pi) - math.pi
            ang_tol = _HALF_FOV + math.atan2(self.goal_radius * 0.5, edist)
            if abs(rel_angle) <= ang_tol:
                fwd, right = ego_rotate(-self._vx, -self._vy, self._heading)
                feats[0] = [
                    edist / S.RAY_RANGE,
                    math.sin(rel_angle),
                    math.cos(rel_angle),
                    float(fwd),
                    float(right),
                ]
                etype[0] = _GOAL_ENTITY_TYPE
                mask[0] = 1

        return {"features": feats, "entity_type": etype, "mask": mask}

    def _info(self, *, reached: bool) -> dict:
        return {
            "step": self._steps,
            "exit_reached": bool(reached),
            "distance": float(self._prev_dist),
        }
