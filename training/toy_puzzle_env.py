"""Independent non-combat toy puzzle environments (doors, keys, and memory branches).

Implements exact ``doom_env`` observation/action spaces without ViZDoom or any
combat mechanics, modeling:
  - Rising-edge ``USE`` door semantics (0 -> 1 triggers open; re-press reverses)
  - Locked doors requiring keycard pickup
  - Transient start-zone cues for GRU vs. memoryless ablation studies
  - Shifted/unseen held-out layouts for generalization evaluation
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from doom_env import action_space, observation_space
from doom_env import spaces as S
from doom_env.sensors import RAY_DOOR, RAY_ITEM, RAY_LOCKED, RAY_WALL, TYPE_ID, ego_rotate

_RAY_ANGLES = np.arange(S.NUM_RAYS, dtype=np.float64) * (2.0 * math.pi / S.NUM_RAYS)
_HALF_FOV = math.radians(45.0)
_KEY_ENTITY_TYPE = TYPE_ID["key"]
_CUE_ENTITY_TYPE = TYPE_ID["health"]


class ToyPuzzleEnv(gym.Env):
    """Non-combat 2D puzzle environment with doors, optional keys, and memory cues."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        mode: str = "door_puzzle",
        room_w: float = 512.0,
        room_h: float = 512.0,
        door_x: float = 256.0,
        door_y: float = 256.0,
        door_half_width: float = 36.0,
        start_x: float = 120.0,
        start_y: float = 256.0,
        exit_x: float = 390.0,
        branch_offset: float = 135.0,
        cue_max_steps: int = 5,
        cue_max_x: float = 175.0,
        require_key: bool = False,
        episode_steps: int = 60,
        move_speed: float = 14.0,
        strafe_speed: float = 10.0,
        turn_speed: float = 0.22,
        goal_radius: float = 38.0,
    ) -> None:
        super().__init__()
        self.observation_space = observation_space()
        self.action_space = action_space()

        self.mode = mode
        self.room_w = float(room_w)
        self.room_h = float(room_h)
        self.door_x = float(door_x)
        self.door_y = float(door_y)
        self.door_half_w = float(door_half_width)
        self.start_x = float(start_x)
        self.start_y = float(start_y)
        self.exit_x = float(exit_x)
        self.branch_offset = float(branch_offset)
        self.cue_max_steps = int(cue_max_steps)
        self.cue_max_x = float(cue_max_x)
        self.require_key = bool(require_key)
        self.episode_steps = int(episode_steps)
        self.move_speed = float(move_speed)
        self.strafe_speed = float(strafe_speed)
        self.turn_speed = float(turn_speed)
        self.goal_radius = float(goal_radius)

        self._rng = np.random.default_rng(0)
        self._px = 0.0
        self._py = 0.0
        self._heading = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._gx = 0.0
        self._gy = 0.0
        self._kx = 0.0
        self._ky = 0.0
        self._has_key = False
        self._cue_x = 0.0
        self._cue_y = 0.0
        self._branch_sign = 1.0

        self._door_open_frac = 0.0
        self._door_state = "closed"  # closed | opening | open | closing
        self._prev_use = 0
        self._door_started_bonus = False
        self._door_opened_bonus = False
        self._visited: set[tuple[int, int]] = set()
        self._steps = 0
        self._prev_dist = 0.0
        self._use_edge_triggers = 0

    @classmethod
    def from_preset(cls, preset: str) -> ToyPuzzleEnv:
        """Create one of the standard or held-out non-combat puzzle presets."""
        presets: dict[str, dict] = {
            "door_puzzle": {
                "mode": "door_puzzle",
                "episode_steps": 60,
            },
            "memory_branch_puzzle": {
                "mode": "memory_branch",
                "start_x": 120.0,
                "door_x": 256.0,
                "exit_x": 292.0,
                "branch_offset": 135.0,
                "episode_steps": 44,
            },
            "heldout_shifted_door": {
                "mode": "door_puzzle",
                "room_w": 600.0,
                "room_h": 512.0,
                "door_x": 290.0,
                "door_y": 230.0,
                "start_x": 115.0,
                "start_y": 215.0,
                "exit_x": 430.0,
                "episode_steps": 65,
            },
            "heldout_locked_key_door": {
                "mode": "door_puzzle",
                "room_w": 560.0,
                "door_x": 280.0,
                "start_x": 100.0,
                "exit_x": 420.0,
                "require_key": True,
                "episode_steps": 70,
            },
            "heldout_long_memory_branch": {
                "mode": "memory_branch",
                "room_w": 576.0,
                "start_x": 84.0,
                "door_x": 280.0,
                "exit_x": 318.0,
                "branch_offset": 135.0,
                "cue_max_steps": 5,
                "cue_max_x": 150.0,
                "episode_steps": 50,
            },
        }
        if preset not in presets:
            raise KeyError(f"unknown puzzle preset {preset!r}")
        return cls(**presets[preset])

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

        self._px = self.start_x
        self._py = self.start_y + float(self._rng.uniform(-12.0, 12.0))
        self._heading = float(self._rng.uniform(-0.18, 0.18))
        self._vx = 0.0
        self._vy = 0.0
        self._steps = 0
        self._door_open_frac = 0.0
        self._door_state = "closed"
        self._prev_use = 0
        self._door_started_bonus = False
        self._door_opened_bonus = False
        self._use_edge_triggers = 0
        self._has_key = not self.require_key

        self._branch_sign = -1.0 if self._rng.random() < 0.5 else 1.0
        if self.mode == "memory_branch":
            self._gx = self.exit_x
            self._gy = self.door_y + self._branch_sign * self.branch_offset
            self._cue_x = self.start_x + 70.0
            self._cue_y = self.door_y + self._branch_sign * 45.0
        else:
            dy = float(self._rng.uniform(-70.0, 70.0))
            self._gx = self.exit_x
            self._gy = float(np.clip(self.door_y + dy, 64.0, self.room_h - 64.0))
            self._cue_x = 0.0
            self._cue_y = 0.0

        if self.require_key:
            self._kx = 0.5 * (self.start_x + self.door_x)
            self._ky = self.door_y + float(self._rng.uniform(-35.0, 35.0))
        else:
            self._kx = 0.0
            self._ky = 0.0

        self._visited = {(int(self._px // 32), int(self._py // 32))}
        self._prev_dist = math.hypot(self._gx - self._px, self._gy - self._py)
        return self._observe(), self._info(reached=False)

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        a = np.asarray(action)
        if a.shape != self.action_space.shape or a.dtype.kind not in "biuf":
            raise ValueError(f"invalid action shape/dtype: {a.shape}, {a.dtype}")
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("action values must be in {0, 1}")

        reward = -0.01

        # 1. Rising-edge USE door mechanics (exact match to docs/CONTRACT.md §3)
        use_now = int(a[7])
        use_edge = use_now == 1 and self._prev_use == 0
        self._prev_use = use_now

        dist_to_door = math.hypot(self.door_x - self._px, self.door_y - self._py)
        if use_edge and dist_to_door <= 64.0 and self._has_key:
            self._use_edge_triggers += 1
            if self._door_state in ("closed", "closing"):
                self._door_state = "opening"
                if not self._door_started_bonus:
                    self._door_started_bonus = True
                    reward += 1.5
            elif self._door_state in ("opening", "open"):
                self._door_state = "closing"
                reward -= 0.15

        if self._door_state == "opening":
            self._door_open_frac = min(1.0, self._door_open_frac + 0.34)
            if self._door_open_frac >= 1.0:
                self._door_state = "open"
        elif self._door_state == "closing":
            self._door_open_frac = max(0.0, self._door_open_frac - 0.34)
            if self._door_open_frac <= 0.0:
                self._door_state = "closed"

        if self._door_passable() and not self._door_opened_bonus:
            self._door_opened_bonus = True
            reward += 1.5

        # 2. Movement & wall/closed-door collision
        fwd_cmd = float(a[0]) - float(a[1])
        strafe_cmd = float(a[3]) - float(a[2])
        turn_cmd = float(a[4]) - float(a[5])
        self._heading = (self._heading + turn_cmd * self.turn_speed + math.pi) % (2.0 * math.pi) - math.pi

        c, s = math.cos(self._heading), math.sin(self._heading)
        dx = fwd_cmd * self.move_speed * c + strafe_cmd * self.strafe_speed * s
        dy = fwd_cmd * self.move_speed * s - strafe_cmd * self.strafe_speed * c

        margin = 16.0
        cand_x = float(np.clip(self._px + dx, margin, self.room_w - margin))
        cand_y = float(np.clip(self._py + dy, margin, self.room_h - margin))

        # Partition wall at x = door_x blocks movement except through open doorway
        in_doorway = abs(cand_y - self.door_y) <= (self.door_half_w - 10.0)
        can_cross = self._door_passable() and in_doorway
        if not can_cross:
            if self._px <= self.door_x - margin and cand_x > self.door_x - margin:
                cand_x = self.door_x - margin
            elif self._px >= self.door_x + margin and cand_x < self.door_x + margin:
                cand_x = self.door_x + margin

        self._vx = (cand_x - self._px) / S.FRAME_SKIP
        self._vy = (cand_y - self._py) / S.FRAME_SKIP
        self._px, self._py = cand_x, cand_y
        self._steps += 1

        # 3. Key pickup
        if self.require_key and not self._has_key:
            if math.hypot(self._kx - self._px, self._ky - self._py) <= 32.0:
                self._has_key = True
                reward += 1.5

        # 4. Exploration & distance shaping
        cell = (int(self._px // 32), int(self._py // 32))
        if cell not in self._visited:
            self._visited.add(cell)
            reward += 0.15

        dist = math.hypot(self._gx - self._px, self._gy - self._py)
        reward += (self._prev_dist - dist) / 80.0
        self._prev_dist = dist

        reached = dist <= self.goal_radius
        if reached:
            reward += 3.0

        terminated = bool(reached)
        truncated = bool((not terminated) and (self._steps >= self.episode_steps))
        return self._observe(), float(reward), terminated, truncated, self._info(reached=reached)

    # ------------------------------------------------------------------ helpers
    def _door_passable(self) -> bool:
        return self._door_open_frac >= 0.75

    def _partition_segments(self) -> list[tuple[tuple[float, float], tuple[float, float], int]]:
        """Return [(p1, p2, ray_hit_type)] for solid wall segments and closed door."""
        segs: list[tuple[tuple[float, float], tuple[float, float], int]] = [
            ((0.0, 0.0), (self.room_w, 0.0), RAY_WALL),
            ((self.room_w, 0.0), (self.room_w, self.room_h), RAY_WALL),
            ((self.room_w, self.room_h), (0.0, self.room_h), RAY_WALL),
            ((0.0, self.room_h), (0.0, 0.0), RAY_WALL),
            # Partition wall segments above and below doorway
            ((self.door_x, 0.0), (self.door_x, self.door_y - self.door_half_w), RAY_WALL),
            ((self.door_x, self.door_y + self.door_half_w), (self.door_x, self.room_h), RAY_WALL),
        ]
        if not self._door_passable():
            door_type = RAY_LOCKED if self.require_key else RAY_DOOR
            segs.append((
                (self.door_x, self.door_y - self.door_half_w),
                (self.door_x, self.door_y + self.door_half_w),
                door_type,
            ))
        return segs

    def _ray_hits(self) -> tuple[np.ndarray, np.ndarray]:
        segs = self._partition_segments()
        p1 = np.array([s[0] for s in segs], dtype=np.float64)
        p2 = np.array([s[1] for s in segs], dtype=np.float64)
        seg_types = np.array([s[2] for s in segs], dtype=np.int64)

        angles = self._heading + _RAY_ANGLES
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        origin = np.array([self._px, self._py], dtype=np.float64)

        d = p2 - p1
        w = p1 - origin
        denom = dirs[:, None, 0] * d[None, :, 1] - dirs[:, None, 1] * d[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[None, :, 0] * d[None, :, 1] - w[None, :, 1] * d[None, :, 0]) / denom
            u = (w[None, :, 0] * dirs[:, None, 1] - w[None, :, 1] * dirs[:, None, 0]) / denom
        ok = (np.abs(denom) > 1e-9) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0)
        t_mat = np.where(ok, t, np.inf)
        best = np.argmin(t_mat, axis=1)
        dist = t_mat[np.arange(S.NUM_RAYS), best]
        hit = np.where(np.isfinite(dist), seg_types[best], 0)
        return dist, hit

    def _line_blocked(self, tx: float, ty: float) -> bool:
        segs = self._partition_segments()
        rx, ry = tx - self._px, ty - self._py
        for (x1, y1), (x2, y2), _ in segs:
            dx, dy = x2 - x1, y2 - y1
            wx, wy = x1 - self._px, y1 - self._py
            denom = rx * dy - ry * dx
            if abs(denom) <= 1e-9:
                continue
            t = (wx * dy - wy * dx) / denom
            u = (wx * ry - wy * rx) / denom
            if 1e-6 < t < 1.0 - 1e-6 and 0.0 <= u <= 1.0:
                return True
        return False

    def _observe(self) -> dict:
        dist, hit = self._ray_hits()

        # Visible entities (key if uncollected, transient cue in memory_branch, goal if LOS & FOV)
        candidates: list[tuple[int, float, float, float]] = []
        if self.require_key and not self._has_key:
            candidates.append((_KEY_ENTITY_TYPE, self._kx, self._ky, 20.0))
        if self.mode == "memory_branch" and self._steps < self.cue_max_steps and self._px < self.cue_max_x:
            candidates.append((_CUE_ENTITY_TYPE, self._cue_x, self._cue_y, 20.0))
        candidates.append((_KEY_ENTITY_TYPE, self._gx, self._gy, 20.0))

        # Rays also detect visible item targets not occluded by closed partition
        for etype, ex, ey, rad in candidates:
            if self._line_blocked(ex, ey):
                continue
            cx, cy = ex - self._px, ey - self._py
            angles = self._heading + _RAY_ANGLES
            dirs_x, dirs_y = np.cos(angles), np.sin(angles)
            tc = dirs_x * cx + dirs_y * cy
            d2 = (cx * cx + cy * cy) - tc * tc
            inside = (tc > 0.0) & (d2 <= rad * rad)
            t_ent = np.where(inside, np.maximum(tc - np.sqrt(np.maximum(rad * rad - d2, 0.0)), 0.0), np.inf)
            closer = t_ent < dist
            dist = np.where(closer, t_ent, dist)
            hit = np.where(closer, RAY_ITEM, hit)

        in_range = dist <= S.RAY_RANGE
        rays = {
            "distance": np.where(in_range, dist / S.RAY_RANGE, 1.0).astype(np.float32),
            "hit_type": np.where(in_range, hit, 0).astype(np.int64),
        }

        feats = np.zeros((S.MAX_ENTITIES, len(S.ENTITY_FEATURES)), dtype=np.float32)
        etypes = np.zeros(S.MAX_ENTITIES, dtype=np.int64)
        mask = np.zeros(S.MAX_ENTITIES, dtype=np.int8)

        visible: list[tuple[float, int, float]] = []
        for etype, ex, ey, rad in candidates:
            edist = math.hypot(ex - self._px, ey - self._py)
            if edist <= 1e-6 or edist > 4096.0:
                continue
            rel_angle = (math.atan2(ey - self._py, ex - self._px) - self._heading + math.pi) % (2.0 * math.pi) - math.pi
            if abs(rel_angle) <= _HALF_FOV + math.atan2(rad, edist):
                if not self._line_blocked(ex, ey):
                    visible.append((edist, etype, rel_angle))

        visible.sort(key=lambda item: item[0])
        rel_fwd, rel_right = ego_rotate(-self._vx, -self._vy, self._heading)
        for idx, (edist, etype, rel_angle) in enumerate(visible[: S.MAX_ENTITIES]):
            feats[idx] = [
                edist / S.RAY_RANGE,
                math.sin(rel_angle),
                math.cos(rel_angle),
                float(rel_fwd),
                float(rel_right),
            ]
            etypes[idx] = etype
            mask[idx] = 1

        fwd, right = ego_rotate(self._vx, self._vy, self._heading)
        vitals = np.zeros(len(S.VITALS_FIELDS), dtype=np.float32)
        vitals[S.VITALS_INDEX["health"]] = 100.0
        vitals[S.VITALS_INDEX["key_red_card"]] = 1.0 if (self.require_key and self._has_key) else 0.0
        vitals[S.VITALS_INDEX["vel_forward"]] = float(fwd)
        vitals[S.VITALS_INDEX["vel_right"]] = float(right)

        return {
            "rgb": np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH, 3), dtype=np.uint8),
            "depth": np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH), dtype=np.uint8),
            "vitals": vitals,
            "rays": rays,
            "visible_entities": {
                "features": feats,
                "entity_type": etypes,
                "mask": mask,
            },
        }

    def _info(self, *, reached: bool) -> dict:
        return {
            "step": self._steps,
            "exit_reached": bool(reached),
            "door_opened": bool(self._door_opened_bonus),
            "has_key": bool(self._has_key),
            "use_edge_triggers": self._use_edge_triggers,
            "distance": float(self._prev_dist),
        }
