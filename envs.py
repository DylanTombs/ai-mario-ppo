"""Several copies of one level running in their own processes, stepped together for training."""
import multiprocessing as mp
import signal

import numpy as np

from ppo_core import shape_reward
from runner import LevelRunner


def _worker(conn, world, stage):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the trainer; it shuts workers down cleanly
    runner = LevelRunner(world, stage)
    episode_return, episode_steps = 0.0, 0
    try:
        while True:
            cmd, action = conn.recv()
            if cmd == "close":
                break
            if cmd == "state":
                conn.send(runner.state[0])
                continue
            _, info = runner.step(action)
            flag = bool(info.get("flag_get"))
            done = runner.done or flag
            reward = shape_reward(info["reward"], flag, died=done and not flag)
            episode_return += reward
            episode_steps += 1
            episode = None
            if done:
                episode = {"return": episode_return, "steps": episode_steps,
                           "x": int(info.get("x_pos", 0)), "cleared": flag}
                runner.reset()
                episode_return, episode_steps = 0.0, 0
            conn.send((runner.state[0], reward, done, episode))
    finally:
        runner.close()
        conn.close()


class ParallelEnvs:
    """n workers playing world-stage. step(actions) -> states, rewards, dones, finished episodes."""

    def __init__(self, world, stage, n):
        if n < 1:
            raise ValueError("need at least one environment")
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, world, stage), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

    @property
    def n(self):
        return len(self.conns)

    def states(self):
        for c in self.conns:
            c.send(("state", None))
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", int(a)))
        results = [c.recv() for c in self.conns]
        states = np.stack([r[0] for r in results])
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=np.float32)
        episodes = [r[3] for r in results if r[3] is not None]
        return states, rewards, dones, episodes

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
