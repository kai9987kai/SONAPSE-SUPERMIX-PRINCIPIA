"""PRINCIPIA-WORLD: Procedural GridWorld navigation, dynamic obstacles, multi-goal, and rule-shift environments."""
from __future__ import annotations

from collections import deque
from typing import Any
import numpy as np

ACTIONS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)  # Up, Down, Left, Right
N_ACT = 4
TRAIN0, VAL0, TEST0 = 0, 1_000_000, 2_000_000


def pico_obs_dim(view: int = 2) -> int:
    w = 2 * view + 1
    return 2 * w * w + N_ACT + 1


def bfs_dist(walls: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    s = walls.shape[0]
    dist = np.full((s, s), -1, dtype=np.int32)
    if walls[start]:
        return dist
    q = deque([start])
    dist[start] = 0
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for dy, dx in ACTIONS:
            ny, nx = y + int(dy), x + int(dx)
            if 0 <= ny < s and 0 <= nx < s and not walls[ny, nx] and dist[ny, nx] < 0:
                dist[ny, nx] = d
                q.append((ny, nx))
    return dist


class GridWorldEnv:
    """Partially observable grid world compatible with SONAPSE-PICO (obs_dim=55) and extended PRINCIPIA modes."""

    def __init__(
        self,
        seed: int,
        size: int = 13,
        n_res: int = 5,
        wall_p: float = 0.18,
        max_steps: int = 60,
        view: int = 2,
        noise: float = 0.0,
        dropout_p: float = 0.0,
        dynamic_obstacle: bool = False,
        rule_shift_step: int | None = None,
    ) -> None:
        self.seed = int(seed)
        self.size = int(size)
        self.n_res = int(n_res)
        self.wall_p = float(wall_p)
        self.max_steps = int(max_steps)
        self.view = int(view)
        self.noise = float(noise)
        self.dropout_p = float(dropout_p)
        self.dynamic_obstacle = dynamic_obstacle
        self.rule_shift_step = rule_shift_step
        self.rng = np.random.default_rng(self.seed)
        self._gen()

    def _gen(self) -> None:
        s = self.size
        while True:
            w = self.rng.random((s, s)) < self.wall_p
            w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            free = np.argwhere(~w)
            if len(free) < self.n_res + 5:
                continue
            idx = self.rng.choice(len(free), self.n_res + 1, replace=False)
            pos = (int(free[idx[0]][0]), int(free[idx[0]][1]))
            res = {(int(free[i][0]), int(free[i][1])) for i in idx[1:]}
            reach = bfs_dist(w, pos)
            if all(reach[r] >= 0 for r in res):
                break
        self.walls = w
        self.pos = pos
        self.res = res
        self.t = 0
        self.last_a = -1
        self.got = 0.0
        self.collected = 0
        self.shifted = False
        # Optional dynamic hazard cell
        free_after = np.argwhere(~w)
        self.hazard: tuple[int, int] | None = None
        if self.dynamic_obstacle and len(free_after) > self.n_res + 2:
            for c in free_after:
                cand = (int(c[0]), int(c[1]))
                if cand != self.pos and cand not in self.res:
                    self.hazard = cand
                    break

    def obs(self) -> np.ndarray:
        v, s = self.view, self.size
        W = 2 * v + 1
        o = np.zeros((2, W, W), dtype=np.float32)
        if self.dropout_p > 0.0 and self.rng.random() < self.dropout_p:
            o.fill(-1.0)
        else:
            for i in range(W):
                for j in range(W):
                    y, x = self.pos[0] + i - v, self.pos[1] + j - v
                    if 0 <= y < s and 0 <= x < s:
                        is_wall = bool(self.walls[y, x]) or (self.hazard == (y, x))
                        o[0, i, j] = 1.0 if is_wall else 0.0
                        o[1, i, j] = 1.0 if (y, x) in self.res else 0.0
                    else:
                        o[0, i, j] = 1.0
            if self.noise > 0.0:
                flip = self.rng.random(o.shape) < self.noise
                o = np.where(flip, 1.0 - o, o).astype(np.float32)

        la = np.zeros(N_ACT + 1, dtype=np.float32)
        if 0 <= self.last_a < N_ACT:
            la[self.last_a] = 1.0
        la[-1] = self.got
        return np.concatenate([o.ravel(), la]).astype(np.float32)

    def _move_hazard(self) -> None:
        if self.hazard is None:
            return
        hy, hx = self.hazard
        cands = []
        for dy, dx in ACTIONS:
            ny, nx = hy + int(dy), hx + int(dx)
            if 0 < ny < self.size - 1 and 0 < nx < self.size - 1 and not self.walls[ny, nx]:
                if (ny, nx) != self.pos and (ny, nx) not in self.res:
                    cands.append((ny, nx))
        if cands:
            self.hazard = cands[int(self.rng.integers(0, len(cands)))]

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        a = int(action) % N_ACT
        if self.rule_shift_step is not None and self.t >= self.rule_shift_step:
            self.shifted = True
            # Invert Up<->Down, Left<->Right after shift step
            a = a ^ 1

        dy, dx = ACTIONS[a]
        ny, nx = self.pos[0] + int(dy), self.pos[1] + int(dx)
        blocked = bool(self.walls[ny, nx]) or (self.hazard == (ny, nx))
        if not blocked:
            self.pos = (ny, nx)

        self.got = 0.0
        reward = -0.01
        if self.pos in self.res:
            self.res.remove(self.pos)
            self.got = 1.0
            self.collected += 1
            reward = 1.0

        self.t += 1
        self.last_a = int(action) % N_ACT
        if self.dynamic_obstacle and (self.t % 2 == 0):
            self._move_hazard()

        done = (self.collected >= self.n_res) or (self.t >= self.max_steps)
        return self.obs(), reward, done, {"collected": self.collected, "success": self.collected >= self.n_res}


class MapperExpert:
    """Non-privileged frontier-exploring BFS expert (uses only observed tiles; safe as baseline)."""

    def __init__(self, size: int = 13, view: int = 2) -> None:
        self.size = size
        self.view = view
        self.known_wall = np.zeros((size, size), dtype=bool)
        self.visited = np.zeros((size, size), dtype=bool)
        self.known_res: set[tuple[int, int]] = set()
        self.pos = (size // 2, size // 2)

    def reset(self, pos: tuple[int, int]) -> None:
        self.known_wall.fill(False)
        self.visited.fill(False)
        self.known_res.clear()
        self.pos = pos

    def act(self, obs_vec: np.ndarray, true_pos: tuple[int, int] | None = None) -> int:
        if true_pos is not None:
            self.pos = true_pos
        W = 2 * self.view + 1
        plane = obs_vec[: 2 * W * W].reshape(2, W, W)
        if plane[0, 0, 0] >= 0.0:  # not dropped out
            for i in range(W):
                for j in range(W):
                    y, x = self.pos[0] + i - self.view, self.pos[1] + j - self.view
                    if 0 <= y < self.size and 0 <= x < self.size:
                        self.known_wall[y, x] = plane[0, i, j] > 0.5
                        if plane[1, i, j] > 0.5:
                            self.known_res.add((y, x))
        self.visited[self.pos] = True
        self.known_res.discard(self.pos)

        # BFS to nearest known resource, else nearest unvisited cell
        q = deque([(self.pos, -1)])
        seen = {self.pos}
        while q:
            cur, first_a = q.popleft()
            if cur in self.known_res and first_a >= 0:
                return first_a
            if not self.visited[cur] and first_a >= 0 and not self.known_res:
                return first_a
            for a, (dy, dx) in enumerate(ACTIONS):
                ny, nx = cur[0] + int(dy), cur[1] + int(dx)
                if 0 <= ny < self.size and 0 <= nx < self.size and not self.known_wall[ny, nx]:
                    nxt = (ny, nx)
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, a if first_a < 0 else first_a))
        return 0


def bfs_oracle_action(env: GridWorldEnv) -> int:
    """Privileged full-map shortest-path oracle (TRAINING DATA GENERATION ONLY)."""
    if not env.res:
        return 0
    q = deque([(env.pos, -1)])
    seen = {env.pos}
    while q:
        cur, first_a = q.popleft()
        if cur in env.res and first_a >= 0:
            return first_a
        for a, (dy, dx) in enumerate(ACTIONS):
            ny, nx = cur[0] + int(dy), cur[1] + int(dx)
            if 0 <= ny < env.size and 0 <= nx < env.size and not env.walls[ny, nx] and env.hazard != (ny, nx):
                nxt = (ny, nx)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, a if first_a < 0 else first_a))
    return 0
