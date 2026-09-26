"""Watch a trained AI play Super Mario Bros, and save a clean recording for the reel.

Run:     uv run python play.py --level 1-1
Several: uv run python play.py --level 1-1 1-2 4-1
Yours:   uv run python play.py --level 1-3 --model checkpoints/1-3.pt
Record:  uv run python play.py --level 1-1 --record   (saves recordings/mario_1-1.mp4)
No window, just the file: add --no-window

Models: vietnh1009/Super-mario-bros-PPO-pytorch (MIT), one trained PPO agent per level.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from model import PPO
from recorder import Recorder
from runner import ACTIONS, LevelRunner

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
RECORDINGS_DIR = HERE / "recordings"
WINDOW = "AI plays Mario"
NES_FPS = 60
DEFAULT_SCALE = 4
STACK = 4
QUIT_KEY = ord("q")


def parse_level(text):
    try:
        world, stage = (int(n) for n in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"level must look like 1-1, got {text!r}")
    if not (1 <= world <= 8 and 1 <= stage <= 4):
        raise argparse.ArgumentTypeError(f"no such level {text} (worlds 1-8, stages 1-4)")
    return world, stage


def load_model(world, stage):
    path = MODELS_DIR / f"ppo_super_mario_bros_{world}_{stage}"
    if not path.exists():
        sys.exit(f"No trained model for {world}-{stage} at {path}.\nRun ../setup.sh, or pick another level "
                 f"(the repo has none for 8-4).")
    return load_weights(path)


def load_weights(path):
    """A PPO net from either a pretrained weights file or one of train.py's checkpoints."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"No model file at {path}.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PPO(STACK, len(ACTIONS))
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.eval()


def show(frame_rgb, scale, next_tick):
    """Show one NES frame scaled up with sharp pixels, paced to 60 fps. False if q pressed."""
    big = cv2.resize(frame_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.imshow(WINDOW, cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    wait_ms = max(1, int((next_tick - time.monotonic()) * 1000))
    return (cv2.waitKey(wait_ms) & 0xFF) != QUIT_KEY


def play_level(world, stage, scale, window, recorder, model_path=None):
    """Play one level to the flag or a death. Returns 'clear', 'died' or 'quit'."""
    model = load_weights(model_path) if model_path else load_model(world, stage)
    runner = LevelRunner(world, stage)
    tick = 1 / NES_FPS
    next_tick = time.monotonic()
    try:
        with torch.no_grad():
            while True:
                logits, _ = model(torch.from_numpy(runner.state))
                frames, info = runner.step(int(torch.argmax(logits).item()))
                for frame in frames:
                    if recorder:
                        recorder.write(frame)
                    if window:
                        next_tick += tick
                        if not show(frame, scale, next_tick):
                            return "quit"
                if info["flag_get"]:
                    return "clear"
                if runner.done:
                    return "died"
    finally:
        runner.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=parse_level, nargs="+", default=[(1, 1)], help="e.g. 1-1 (or several)")
    p.add_argument("--scale", type=int, default=DEFAULT_SCALE, help="window and video size: 256x240 times this")
    p.add_argument("--record", action="store_true", help="save an mp4 per level into recordings/")
    p.add_argument("--no-window", action="store_true", help="don't show it, just record (implies --record)")
    p.add_argument("--model", help="play your own checkpoint (e.g. checkpoints/1-3.pt) instead of the pretrained one")
    args = p.parse_args()
    record = args.record or args.no_window
    if args.no_window and not args.record:
        print("--no-window: recording to file.")
    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        for world, stage in args.level:
            run_one(world, stage, args.scale, not args.no_window, record, args.model)
    finally:
        cv2.destroyAllWindows()


def run_one(world, stage, scale, window, record, model_path=None):
    out = RECORDINGS_DIR / f"mario_{world}-{stage}.mp4" if record else None
    recorder = Recorder(out, scale, NES_FPS) if out else None
    try:
        outcome = play_level(world, stage, scale, window, recorder, model_path)
    finally:
        if recorder:
            recorder.close()
    print(f"{world}-{stage}: {outcome}" + (f"  -> {out}" if out else ""))
    if outcome == "quit":
        sys.exit(0)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
