"""The game plus the exact frame processing the trained models were trained on.

Matches vietnh1009's wrappers: each NES frame -> grey 84x84 in [0,1]; one action is held
for 4 frames; the new observation is the max of the last 2 of those; the last 4
observations are stacked as the network's input.
"""
import cv2
import gym_super_mario_bros
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

ACTIONS = SIMPLE_MOVEMENT  # the repo's default "simple" action set
SKIP = 4
SIZE = 84


def process(frame_rgb):
    grey = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    return (cv2.resize(grey, (SIZE, SIZE)) / 255.0)[None, :, :]


class LevelRunner:
    def __init__(self, world, stage):
        env = gym_super_mario_bros.make(f"SuperMarioBros-{world}-{stage}-v0")
        self.env = JoypadSpace(env, ACTIONS)
        self.reset()

    def reset(self):
        """Start the level again (keeps the same emulator, which is much faster than a new one)."""
        first, _ = self.env.reset()
        self.stack = np.concatenate([process(first)] * SKIP, 0).astype(np.float32)
        self.done = False

    @property
    def state(self):
        """Network input, shape (1, 4, 84, 84)."""
        return self.stack[None, :, :, :]

    def step(self, action, on_frame=None):
        """Hold the action for SKIP frames. Returns (raw RGB frames shown, last info).

        info["reward"] is the game's reward summed over those frames.

        on_frame(frame, ram), if given, is called after every NES frame with the game memory.
        """
        frames, late = [], []
        info, total = {}, 0.0
        for i in range(SKIP):
            frame, reward, terminated, truncated, info = self.env.step(action)
            total += reward
            frames.append(frame.copy())
            if on_frame:
                on_frame(frames[-1], self.env.unwrapped.ram)
            if terminated or truncated:
                self.done = True
                return frames, {**info, "reward": total}
            if i >= SKIP / 2:
                late.append(process(frame))
        newest = np.max(np.concatenate(late, 0), 0).astype(np.float32)
        self.stack = np.concatenate([self.stack[1:], newest[None]], 0)
        return frames, {**info, "reward": total}

    def close(self):
        self.env.close()
