from __future__ import annotations

import argparse
from collections import deque

import imageio.v2 as iio
import numpy as np

from gold_miner_env import (
    GoldMinerEnv, GRID, VIEW,
    UNK, WALL, FLOOR, DIRT, VEIN, EXIT,
)


def random_agent(env, obs, info):
    return int(env.action_space.sample())


def _bfs_step(memory, start, target_pred, allow_dirt=True):
    seen = {tuple(start): None}
    q = deque([tuple(start)])
    while q:
        r, c = q.popleft()
        if target_pred(r, c) and (r, c) != tuple(start):
            cur = (r, c)
            while seen[cur] is not None:
                prev, action = seen[cur]
                if prev == tuple(start):
                    return action
                cur = prev
            return None
        for a, (dr, dc) in enumerate([(-1,0),(1,0),(0,1),(0,-1)]):
            nb = (r + dr, c + dc)
            if not (0 <= nb[0] < GRID and 0 <= nb[1] < GRID) or nb in seen:
                continue
            kind = memory[nb[0], nb[1]]
            if kind in (FLOOR, VEIN, EXIT) or (allow_dirt and kind == DIRT):
                seen[nb] = ((r, c), a)
                q.append(nb)
    return None


def heuristic_agent(env, obs, info):
    mem = obs["memory"]
    pos = tuple(int(x) for x in obs["pos"])
    o2 = float(obs["oxygen_noisy"][0])
    carrying = float(obs["carrying"][0])
    sonar = obs["sonar"]
    feats = obs["vein_features"]
    h = VIEW // 2

    if mem[pos] == VEIN:
        tint, sparkle = float(feats[h, h, 0]), float(feats[h, h, 1])
        if tint > 0.78 and sparkle > 0.70:        # похоже на золото
            return 4
        if tint < 0.55 and sparkle < 0.62:        # похоже на медь
            return 4

    if o2 < 0.30 or carrying >= 16:
        a = _bfs_step(mem, pos, lambda r, c: mem[r, c] == EXIT)
        if a is not None:
            return a

    best, best_score = None, -1.0
    for i in range(VIEW):
        for j in range(VIEW):
            mr, mc = pos[0] - h + i, pos[1] - h + j
            if not (0 <= mr < GRID and 0 <= mc < GRID) or mem[mr, mc] != VEIN:
                continue
            score = (feats[i, j, 0] - 0.5) + (feats[i, j, 1] - 0.5)
            if score > best_score:
                best_score, best = score, (mr, mc)

    if best is not None:
        a = _bfs_step(mem, pos, lambda r, c: (r, c) == best)
        if a is not None:
            return a

    a = _bfs_step(mem, pos, lambda r, c: mem[r, c] == VEIN)
    if a is not None:
        return a

    if float(np.linalg.norm(sonar)) > 0.7:
        if abs(sonar[0]) >= abs(sonar[1]):
            a = 1 if sonar[0] > 0 else 0
        else:
            a = 2 if sonar[1] > 0 else 3
        dr, dc = [(-1,0),(1,0),(0,1),(0,-1)][a]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < GRID and 0 <= nc < GRID and mem[nr, nc] != WALL:
            return a

    def frontier(r, c):
        if mem[r, c] == DIRT:
            return True
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < GRID and 0 <= nb[1] < GRID and mem[nb] == UNK:
                return True
        return False

    a = _bfs_step(mem, pos, frontier)
    if a is not None:
        return a

    a = _bfs_step(mem, pos, lambda r, c: mem[r, c] == EXIT)
    return a if a is not None else 4


AGENTS = {"random": random_agent, "heuristic": heuristic_agent}


def run(episodes: int, agent_name: str, output: str, fps: int):
    env = GoldMinerEnv(render_mode="rgb_array")
    agent = AGENTS[agent_name]

    writer = iio.get_writer(output, fps=fps, codec="libx264", quality=8,
                            macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"])

    totals, outcomes = [], {"banked": 0, "suffocated": 0, "timeout": 0}

    for ep in range(episodes):
        obs, info = env.reset(seed=42 + ep)
        ep_r = 0.0
        done = False
        writer.append_data(env.render())

        while not done:
            obs, r, term, trunc, info = env.step(agent(env, obs, info))
            ep_r += r
            done = term or trunc
            writer.append_data(env.render())

        last = info.get("last_event")
        outcome = ("banked" if last == "banked"
                   else "suffocated" if last == "suffocated"
                   else "timeout")
        outcomes[outcome] += 1

        for _ in range(fps):
            writer.append_data(env.render())

        totals.append(ep_r)
        print(f"ep {ep+1:>2}/{episodes}  reward={ep_r:+.2f}  carry={info['carrying']:.1f}  {outcome}")

    writer.close()
    env.close()
    print(f"\n→ {output}  |  mean={np.mean(totals):+.2f}  |  {outcomes}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--agent", choices=list(AGENTS), default="heuristic")
    p.add_argument("--output", default="gold_miner_simulation.mp4")
    p.add_argument("--fps", type=int, default=6)
    args = p.parse_args()
    run(args.episodes, args.agent, args.output, args.fps)
