from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

GRID = 16
VIEW = 5
MAX_STEPS = 120

UNK, WALL, FLOOR, DIRT, VEIN, EXIT = 0, 1, 2, 3, 4, 5

GOLD, COPPER, PYRITE = 0, 1, 2
# (yield_mu, yield_sigma, tint_mu, tint_sigma, sparkle_mu, sparkle_sigma, depletion)
ORE_PARAMS = {
    GOLD:   (8.0, 1.5, 0.85, 0.07, 0.80, 0.10, 0.45),
    COPPER: (3.0, 0.8, 0.45, 0.08, 0.50, 0.10, 0.45),
    PYRITE: (0.0, 0.5, 0.70, 0.12, 0.60, 0.15, 0.30),
}
ORE_WEIGHTS = (0.40, 0.30, 0.30)

STRESS_INIT_HOT = (0.65, 0.85)
STRESS_INIT_HOT_FRAC = 0.18
STRESS_PER_VISIT = 0.12
STRESS_COLLAPSE_THRESH = 0.5
COLLAPSE_FACTOR = 0.6
COLLAPSE_O2_LOSS = 6
COLLAPSE_REWARD = -1.5

SONAR_BASE_NOISE = 0.05
SONAR_DIST_NOISE = 0.13
SIGMA_O2 = 0.04

CELL = 38
PANEL = 380
MRG = 14
W_PX = GRID * CELL + PANEL + 3 * MRG
H_PX = GRID * CELL + 2 * MRG

C_BG       = (10,   8,  14)
C_WALL     = (52,  44,  60)
C_WALL_HI  = (78,  66,  88)
C_FLOOR    = (90,  70,  50)
C_DIRT     = (110, 78,  52)
C_DIRT_HI  = (160, 116, 78)
C_CRACK    = (20,  10,  18)
C_VEIN_BASE= (180, 130, 60)
C_GOLD_HI  = (255, 220, 60)
C_ORANGE_HI= (220, 130, 50)
C_EXIT     = (90,  220, 200)
C_FOG      = (40,  36,  50)
C_HIDDEN   = (16,  14,  22)
C_AGENT    = (240, 230, 220)
C_AGENT_D  = (90,  70,  50)
C_PANEL    = (24,  22,  30)
C_TEXT     = (220, 215, 225)
C_DIM      = (110, 105, 120)
C_OK       = (90,  220, 100)
C_WARN     = (255, 180, 30)
C_BAD      = (230, 70,  70)
C_SONAR    = (140, 200, 255)


def _lerp(a, b, t: float):
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class GoldMinerEnv(gym.Env):
    """Старатель ищет руду в пещере, видя только 5x5 вокруг. См. README.md."""
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 8}

    def __init__(self, render_mode: str | None = None, seed: int | None = None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(5)

        self.observation_space = spaces.Dict({
            "vision":        spaces.Box(0, 5, (VIEW, VIEW), np.int8),
            "vein_features": spaces.Box(0.0, 1.0, (VIEW, VIEW, 2), np.float32),
            "stress_local":  spaces.Box(0.0, 1.0, (VIEW, VIEW), np.float32),
            "memory":        spaces.Box(0, 5, (GRID, GRID), np.int8),
            "sonar":         spaces.Box(-3.0, 3.0, (2,), np.float32),
            "oxygen_noisy":  spaces.Box(0.0, 1.0, (1,), np.float32),
            "carrying":      spaces.Box(0.0, 1000.0, (1,), np.float32),
            "pos":           spaces.Box(0, GRID - 1, (2,), np.int32),
        })

        self._rng = np.random.default_rng(seed)
        self._screen = None
        self._font = self._font_sm = self._font_lg = None
        self._pg = False

        self._g = self._mem = None
        self._stress = None
        self._veins: dict[tuple, dict] = {}
        self._agent = self._exit = (0, 0)
        self._o2 = self._o2_max = 0
        self._carrying = 0.0
        self._steps = 0
        self._reward_total = 0.0
        self._last_action = self._last_event = None
        self._stunned = False
        self._episode = 0
        self._last_yield = 0.0

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._g, self._exit, vein_cells = self._gen_cave()                 # [3.3]
        self._stress = np.zeros_like(self._g, dtype=np.float32)

        floor_cells = list(zip(*np.where((self._g == FLOOR) | (self._g == EXIT))))
        n_hot = int(STRESS_INIT_HOT_FRAC * len(floor_cells))
        if n_hot:
            for idx in self._rng.choice(len(floor_cells), n_hot, replace=False):
                r, c = floor_cells[idx]
                self._stress[r, c] = float(self._rng.uniform(*STRESS_INIT_HOT))

        self._veins = {}
        for cell in vein_cells:
            ore = int(self._rng.choice(3, p=ORE_WEIGHTS))
            ymu, ysig, tmu, tsig, smu, ssig, depl = ORE_PARAMS[ore]
            self._veins[cell] = {                                          # [3.2]
                "ore":      ore,
                "tint":     float(np.clip(self._rng.normal(tmu, tsig), 0, 1)),
                "sparkle":  float(np.clip(self._rng.normal(smu, ssig), 0, 1)),
                "richness": float(np.clip(self._rng.normal(ymu, ysig), 0, ymu + 4)),
                "depl":     depl,
            }

        self._mem = np.zeros_like(self._g)
        self._agent = self._exit
        self._o2_max = int(self._rng.integers(45, 61))                     # [3.3]
        self._o2 = self._o2_max
        self._carrying = 0.0
        self._steps = 0
        self._reward_total = 0.0
        self._last_action = self._last_event = None
        self._stunned = False
        self._last_yield = 0.0
        self._episode += 1
        self._reveal()
        return self._obs(), {}

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        action = int(action)
        self._last_action, self._last_event = action, None
        reward = -0.05
        terminated = truncated = False

        if self._stunned:
            self._stunned = False
            self._last_event = "stunned"
        elif action in (0, 1, 2, 3):
            dr, dc = [(-1,0),(1,0),(0,1),(0,-1)][action]
            r, c = self._agent[0] + dr, self._agent[1] + dc
            if not (0 <= r < GRID and 0 <= c < GRID) or self._g[r, c] == WALL:
                reward -= 0.4
                self._last_event = "bump"
            elif self._g[r, c] == DIRT:
                self._g[r, c] = FLOOR
                reward -= 0.2
                self._last_event = "dig"
            else:
                self._stress[r, c] = min(1.0, self._stress[r, c] + STRESS_PER_VISIT)
                p_col = max(0.0, (self._stress[r, c] - STRESS_COLLAPSE_THRESH) * COLLAPSE_FACTOR)
                if self._rng.random() < p_col:                              # [3.1]
                    reward += COLLAPSE_REWARD
                    self._o2 -= COLLAPSE_O2_LOSS
                    self._stunned = True
                    self._last_event = "collapse"
                else:
                    self._agent = (r, c)
                    if self._g[r, c] == EXIT and self._carrying > 0:
                        reward += float(self._carrying)
                        self._last_event = "banked"
                        terminated = True

        elif action == 4:
            r, c = self._agent
            if (r, c) in self._veins:
                v = self._veins[(r, c)]
                yield_ = max(0.0, float(self._rng.normal(v["richness"],     # [3.2]
                                                          ORE_PARAMS[v["ore"]][1])))
                self._carrying += yield_
                self._last_yield = yield_
                v["richness"] *= v["depl"]
                if v["richness"] < 0.4:
                    self._g[(r, c)] = FLOOR
                    del self._veins[(r, c)]
                self._last_event = "mine"
            else:
                reward -= 0.2
                self._last_event = "no_vein"

        self._o2 -= 1
        self._steps += 1
        self._reveal()

        if not terminated and self._o2 <= 0:
            reward -= 5.0
            self._last_event = "suffocated"
            terminated = True

        if not terminated and self._steps >= MAX_STEPS:
            truncated = True

        self._reward_total += reward
        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        if self.render_mode is None:
            return None
        self._init_pg()
        self._draw()
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            return None
        return np.transpose(pygame.surfarray.array3d(self._screen), (1, 0, 2))

    def close(self):
        if self._pg:
            pygame.quit()
            self._pg = False

    def _reveal(self):
        ar, ac = self._agent
        h = VIEW // 2
        for i in range(-h, h + 1):
            for j in range(-h, h + 1):
                r, c = ar + i, ac + j
                if 0 <= r < GRID and 0 <= c < GRID:
                    self._mem[r, c] = self._g[r, c]

    def _sonar(self) -> np.ndarray:
        if not self._veins:
            return np.zeros(2, np.float32)
        ar, ac = self._agent
        nearest = min(self._veins, key=lambda p: max(abs(p[0]-ar), abs(p[1]-ac)))
        dr = nearest[0] - ar
        dc = nearest[1] - ac
        if dr == 0 and dc == 0:
            return np.zeros(2, np.float32)
        norm = np.sqrt(dr * dr + dc * dc)
        dist = max(abs(dr), abs(dc))
        sigma = SONAR_BASE_NOISE + SONAR_DIST_NOISE * dist                  # [3.4]
        return np.array([
            dr / norm + self._rng.normal(0, sigma),
            dc / norm + self._rng.normal(0, sigma),
        ], np.float32)

    def _obs(self) -> dict[str, Any]:
        h = VIEW // 2
        vision = np.zeros((VIEW, VIEW), np.int8)
        feats = np.zeros((VIEW, VIEW, 2), np.float32)
        stress = np.zeros((VIEW, VIEW), np.float32)
        for i in range(VIEW):
            for j in range(VIEW):
                r, c = self._agent[0] - h + i, self._agent[1] - h + j
                if 0 <= r < GRID and 0 <= c < GRID:
                    vision[i, j] = self._g[r, c]
                    stress[i, j] = self._stress[r, c]
                    if (r, c) in self._veins:
                        feats[i, j, 0] = self._veins[(r, c)]["tint"]
                        feats[i, j, 1] = self._veins[(r, c)]["sparkle"]
                else:
                    vision[i, j] = WALL

        o2_n = self._o2 / max(1, self._o2_max) + float(self._rng.normal(0, SIGMA_O2))  # [3.4]
        return {
            "vision":        vision,
            "vein_features": feats,
            "stress_local":  stress,
            "memory":        self._mem.copy(),
            "sonar":         self._sonar(),
            "oxygen_noisy":  np.array([np.clip(o2_n, 0.0, 1.0)], np.float32),
            "carrying":      np.array([self._carrying], np.float32),
            "pos":           np.array(self._agent, np.int32),
        }

    def _info(self) -> dict[str, Any]:
        return {
            "true_o2":   self._o2, "o2_max": self._o2_max,
            "carrying":  self._carrying, "agent": self._agent, "exit": self._exit,
            "last_event": self._last_event, "last_yield": self._last_yield,
            "n_veins":   len(self._veins),
            "cumulative_reward": self._reward_total,
        }

    def _gen_cave(self) -> tuple[np.ndarray, tuple, list]:
        g = np.full((GRID, GRID), WALL, dtype=np.int8)
        rooms = []
        for _ in range(self._rng.integers(5, 8)):
            h = int(self._rng.integers(3, 5))
            w = int(self._rng.integers(3, 5))
            r0 = int(self._rng.integers(1, GRID - h - 1))
            c0 = int(self._rng.integers(1, GRID - w - 1))
            g[r0:r0+h, c0:c0+w] = FLOOR
            rooms.append((r0 + h // 2, c0 + w // 2))

        for i in range(len(rooms) - 1):
            self._dig_corridor(g, rooms[i], rooms[i + 1])

        floor_cells = list(zip(*np.where(g == FLOOR)))
        for r, c in floor_cells:
            for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID and 0 <= nc < GRID and g[nr, nc] == WALL:
                    if self._rng.random() < 0.45:
                        g[nr, nc] = DIRT

        ex = rooms[0]
        g[ex] = EXIT

        dirt_cells = [(r, c) for r, c in zip(*np.where(g == DIRT))
                      if abs(r - ex[0]) + abs(c - ex[1]) >= 5]
        self._rng.shuffle(dirt_cells)
        veins = []
        for cell in dirt_cells[: self._rng.integers(5, 9)]:
            g[cell] = VEIN
            veins.append(cell)

        return g, ex, veins

    def _dig_corridor(self, g, a, b):
        r, c = a
        if self._rng.random() < 0.5:
            while c != b[1]:
                c += 1 if b[1] > c else -1
                g[r, c] = FLOOR
            while r != b[0]:
                r += 1 if b[0] > r else -1
                g[r, c] = FLOOR
        else:
            while r != b[0]:
                r += 1 if b[0] > r else -1
                g[r, c] = FLOOR
            while c != b[1]:
                c += 1 if b[1] > c else -1
                g[r, c] = FLOOR

    def _init_pg(self):
        if self._pg:
            return
        import os
        if self.render_mode == "rgb_array":
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        pygame.font.init()
        self._screen = (pygame.display.set_mode((W_PX, H_PX))
                        if self.render_mode == "human"
                        else pygame.Surface((W_PX, H_PX)))
        if self.render_mode == "human":
            pygame.display.set_caption("GoldMinerEnv")
        fn = pygame.font.match_font("menlo,consolas,dejavusansmono,monospace")
        self._font    = pygame.font.Font(fn, 15)
        self._font_sm = pygame.font.Font(fn, 12)
        self._font_lg = pygame.font.Font(fn, 20)
        self._pg = True

    def _draw(self):
        scr = self._screen
        scr.fill(C_BG)
        x0, y0 = MRG, MRG
        ar, ac = self._agent

        for r in range(GRID):
            for c in range(GRID):
                px, py = x0 + c * CELL, y0 + r * CELL
                cell = self._mem[r, c]
                if cell == UNK:
                    pygame.draw.rect(scr, C_HIDDEN, (px, py, CELL, CELL))
                    continue
                dist = max(abs(r - ar), abs(c - ac))
                lit = max(0.0, 1.0 - dist / (VIEW // 2 + 0.5))
                self._draw_cell(scr, px, py, r, c, cell, lit)

        epx = x0 + self._exit[1] * CELL + CELL // 2
        epy = y0 + self._exit[0] * CELL + CELL // 2
        pygame.draw.circle(scr, C_EXIT, (epx, epy), CELL // 3, 2)
        pygame.draw.polygon(scr, C_EXIT, [
            (epx, epy + 6), (epx - 5, epy - 2), (epx + 5, epy - 2),
        ])

        apx, apy = x0 + ac * CELL, y0 + ar * CELL
        cx, cy = apx + CELL // 2, apy + CELL // 2
        pygame.draw.circle(scr, C_AGENT_D, (cx, cy - 6), 6)
        pygame.draw.circle(scr, (255, 255, 80), (cx, cy - 8), 3)
        pygame.draw.rect(scr, C_AGENT, (cx - 5, cy - 2, 10, 9), border_radius=2)
        leg = int(2 * np.sin(self._steps * 1.3))
        pygame.draw.line(scr, C_AGENT_D, (cx - 3, cy + 7), (cx - 3 + leg, cy + 12), 2)
        pygame.draw.line(scr, C_AGENT_D, (cx + 3, cy + 7), (cx + 3 - leg, cy + 12), 2)

        if self._last_event == "mine":
            for k in range(3):
                pygame.draw.circle(scr, C_GOLD_HI, (cx, cy), CELL // 2 - k * 4, 2)
        elif self._last_event == "collapse":
            pygame.draw.circle(scr, C_BAD, (cx, cy), CELL // 2, 3)
        elif self._last_event == "banked":
            pygame.draw.circle(scr, C_EXIT, (cx, cy), CELL, 4)

        s = self._sonar()
        if abs(s[0]) + abs(s[1]) > 0.05:
            mag = float(np.linalg.norm(s))
            sx = int(cx + s[1] / max(mag, 0.001) * 14)
            sy = int(cy + s[0] / max(mag, 0.001) * 14)
            pygame.draw.line(scr, C_SONAR, (cx, cy), (sx, sy), 2)
            pygame.draw.circle(scr, C_SONAR, (sx, sy), 3)

        self._draw_panel()

    def _draw_cell(self, scr, px, py, r, c, kind, lit):
        if kind == WALL:
            base = _lerp(C_FOG, C_WALL, lit)
            pygame.draw.rect(scr, base, (px, py, CELL, CELL))
            hi = _lerp(C_FOG, C_WALL_HI, lit)
            pygame.draw.line(scr, hi, (px, py), (px + CELL, py))
            pygame.draw.line(scr, hi, (px, py), (px, py + CELL))
            return
        if kind == DIRT:
            base = _lerp(C_FOG, C_DIRT, lit)
            pygame.draw.rect(scr, base, (px, py, CELL, CELL))
            spec = _lerp(C_FOG, C_DIRT_HI, lit)
            for (dr, dc) in [(8,8),(20,12),(14,24),(28,20),(6,28)]:
                pygame.draw.circle(scr, spec, (px + dr, py + dc), 2)
            return
        if kind == EXIT:
            base = _lerp(C_FOG, _lerp(C_FLOOR, C_EXIT, 0.45), lit)
            pygame.draw.rect(scr, base, (px, py, CELL, CELL))
            self._draw_cracks(scr, px, py, r, c, lit)
            return
        if kind == FLOOR:
            base = _lerp(C_FOG, C_FLOOR, lit)
            pygame.draw.rect(scr, base, (px, py, CELL, CELL))
            self._draw_cracks(scr, px, py, r, c, lit)
            return
        if kind == VEIN and (r, c) in self._veins:
            v = self._veins[(r, c)]
            base = _lerp(C_FOG, C_DIRT, lit)
            pygame.draw.rect(scr, base, (px, py, CELL, CELL))
            self._draw_cracks(scr, px, py, r, c, lit)
            self._draw_vein_features(scr, px, py, r, c, v["tint"], v["sparkle"], lit)

    def _draw_cracks(self, scr, px, py, r, c, lit):
        s = float(self._stress[r, c])
        if s < 0.3:
            return
        n = 1 if s < 0.6 else (2 if s < 0.85 else 3)
        crack = _lerp(C_FOG, C_CRACK, lit)
        seeds = [(r * 13 + c) % 7, (r * 7 + c * 5) % 11, (r + c * 17) % 13]
        for i in range(n):
            sd = seeds[i]
            x1 = px + 4 + (sd * 5 + 3) % (CELL - 8)
            y1 = py + 6 + (sd * 7 + 1) % (CELL - 12)
            x2 = x1 + 6 + (sd * 3) % 14
            y2 = y1 + 6 + (sd * 5) % 14
            pygame.draw.line(scr, crack, (x1, y1), (x2, y2), 1 + (i if s > 0.85 else 0))

    def _draw_vein_features(self, scr, px, py, r, c, tint, sparkle, lit):
        spark_col = _lerp(C_FOG, _lerp(C_ORANGE_HI, C_GOLD_HI, tint), lit)
        n = int(2 + 6 * sparkle)
        size = 2 + int(sparkle * 2)
        seed = r * 31 + c * 17
        for i in range(n):
            sx = px + 4 + (seed * 7 + i * 11 + 3) % (CELL - 10)
            sy = py + 4 + (seed * 11 + i * 7 + 5) % (CELL - 10)
            pygame.draw.circle(scr, spark_col, (sx, sy), size)

    def _draw_panel(self):
        scr = self._screen
        px = GRID * CELL + 2 * MRG
        py = MRG
        ph = H_PX - 2 * MRG

        pygame.draw.rect(scr, C_PANEL, (px, py, PANEL, ph), border_radius=8)
        pygame.draw.rect(scr, (60, 50, 70), (px, py, PANEL, ph), 1, border_radius=8)

        def text(s, x, y, color=C_TEXT, font=None):
            scr.blit((font or self._font).render(s, True, color), (x, y))

        def bar(x, y, w, h, frac, lo, hi, bg=(50, 45, 60)):
            pygame.draw.rect(scr, bg, (x, y, w, h), border_radius=3)
            fill = max(2, int(w * max(0.0, min(1.0, frac))))
            pygame.draw.rect(scr, _lerp(lo, hi, frac), (x, y, fill, h), border_radius=3)

        def hline(y):
            pygame.draw.line(scr, (60, 50, 70), (px + 10, y), (px + PANEL - 10, y))

        lx = px + 16
        y = py + 14

        text(f"GoldMiner  ep.{self._episode}", lx, y, C_TEXT, self._font_lg)
        y += 28
        hline(y); y += 12

        # O2
        o2_n = self._o2 / max(1, self._o2_max) + float(self._rng.normal(0, SIGMA_O2))
        o2_n = float(np.clip(o2_n, 0, 1))
        text("OXYGEN (sensor)", lx, y, C_DIM); y += 18
        bar(lx, y, PANEL - 32, 14, o2_n, C_BAD, C_OK); y += 22
        text(f"  noisy={o2_n:.2f}   true={self._o2}/{self._o2_max}", lx, y, C_DIM, self._font_sm)
        y += 18

        # carrying
        text("CARRYING", lx, y, C_DIM); y += 18
        text(f"{self._carrying:.1f}", lx, y, C_GOLD_HI, self._font_lg); y += 28
        hline(y); y += 10

        # сонар: компас + длина = сила сигнала
        text("SONAR  (→ nearest vein)", lx, y, C_DIM); y += 18
        cx, cy = lx + 36, y + 36
        pygame.draw.circle(scr, (50, 45, 60), (cx, cy), 32)
        pygame.draw.circle(scr, (75, 65, 90), (cx, cy), 32, 1)
        s = self._sonar()
        if abs(s[0]) + abs(s[1]) > 0.05:
            mag = float(np.linalg.norm(s))
            length = min(28, 14 + int(mag * 14))
            ex = int(cx + s[1] / max(mag, 0.001) * length)
            ey = int(cy + s[0] / max(mag, 0.001) * length)
            pygame.draw.line(scr, C_SONAR, (cx, cy), (ex, ey), 3)
            pygame.draw.circle(scr, C_SONAR, (ex, ey), 4)
        text(f"   |s|={float(np.linalg.norm(s)):.2f}",
             lx + 80, y + 16, C_DIM, self._font_sm)
        text(f"   dx={s[1]:+.2f}", lx + 80, y + 32, C_DIM, self._font_sm)
        text(f"   dy={s[0]:+.2f}", lx + 80, y + 48, C_DIM, self._font_sm)
        y += 78
        hline(y); y += 10

        # текущая клетка / последнее событие
        ar, ac = self._agent
        cell_label = ["UNK","wall","floor","dirt","vein","exit"][int(self._g[ar, ac])]
        text(f"ON  {cell_label.upper()}   stress={self._stress[ar, ac]:.2f}",
             lx, y, C_DIM, self._font_sm); y += 16

        if (ar, ac) in self._veins:
            v = self._veins[(ar, ac)]
            text(f"  tint={v['tint']:.2f}  sparkle={v['sparkle']:.2f}",
                 lx, y, C_TEXT, self._font_sm); y += 16
            text(f"  richness={v['richness']:.2f}  ore={'GCP'[v['ore']]}",
                 lx, y, C_DIM, self._font_sm); y += 16
        else:
            y += 32

        action_names = ["Move N","Move S","Move E","Move W","Mine"]
        last_a = action_names[self._last_action] if self._last_action is not None else "—"
        text(f"ACTION  {last_a}", lx, y, C_DIM); y += 18
        ev = self._last_event or "—"
        ev_color = {
            "mine":     C_GOLD_HI, "banked":   C_EXIT,
            "collapse": C_BAD,     "suffocated": C_BAD,
            "bump":     C_DIM,     "dig":      C_DIRT_HI,
            "stunned":  C_BAD,     "no_vein":  C_DIM,
        }.get(ev, C_DIM)
        text(f"EVENT   {ev}", lx, y, ev_color); y += 18
        if self._last_event == "mine":
            text(f"  +{self._last_yield:.1f}", lx, y, C_GOLD_HI, self._font_sm)
        y += 16
        hline(y); y += 10

        r_color = C_OK if self._reward_total >= 0 else C_BAD
        text(f"REWARD  {self._reward_total:+.2f}", lx, y, r_color, self._font_lg)
        y += 32

        hline(y); y += 8
        legend = [
            ("rock",       C_WALL),
            ("tunnel",     C_FLOOR),
            ("dirt",       C_DIRT),
            ("gold ore",   C_GOLD_HI),
            ("copper ore", C_ORANGE_HI),
            ("exit",       C_EXIT),
            ("sonar",      C_SONAR),
            ("agent",      C_AGENT),
        ]
        for i, (label, color) in enumerate(legend):
            yy = y + i * 18
            pygame.draw.rect(scr, color, (lx, yy + 2, 12, 12))
            text(label, lx + 22, yy, C_TEXT, self._font_sm)
