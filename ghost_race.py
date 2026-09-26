"""Many AI attempts at one level at once: the fastest clear plays, every other attempt is a ghost.

Each attempt lets the AI pick its moves with a little randomness, so some clear the level and some
die in different places. Ghosts fade out where they die, leaving a red X.

Run:   uv run python ghost_race.py --level 1-1            (window + recordings/mario_1-1_ghosts.mp4)
More:  uv run python ghost_race.py --level 1-1 --runs 50 --temperature 0.7
Duel:  uv run python ghost_race.py --level 1-3 --challenger checkpoints/1-3.pt   (yours are cyan)
Fast:  add --no-window to just save the file
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from dataclasses import replace

from ghosts import (SPRITE_H, SPRITE_W, Attempt, camera_left, composite_ghosts, extract_sample, pick_leader, tally,
                    tally_by_team, tint)
from play import DEFAULT_SCALE, NES_FPS, QUIT_KEY, RECORDINGS_DIR, load_model, load_weights, parse_level
from recorder import NES_H, NES_W, Recorder
from runner import LevelRunner

WINDOW = "AI ghost race"
DEFAULT_RUNS = 30
DEFAULT_TEMPERATURE = 0.5  # 0 = always the top move; higher = more random, more deaths
MAX_STEPS = 3000           # decisions per attempt (4 frames each); the level timer runs out first
GHOST_ALPHA = 0.45
BAR_H = 28                 # NES pixels of caption bar under the game
TEXT_MAX = 0.4             # caption font size per unit of scale; shrinks to fit the width
HOLD_SECONDS = 2
WHITE, GREEN, RED, GREY, DARK = (255, 255, 255), (90, 220, 90), (240, 60, 60), (170, 170, 170), (40, 0, 0)
CYAN = (60, 200, 255)
TEAM_COLOURS = {"pretrained": WHITE, "yours": CYAN}


def play_attempt(model, world, stage, seed, temperature, team="pretrained"):
    """Play the level once with seeded random moves, noting Mario's position every frame."""
    gen = torch.Generator().manual_seed(seed)
    runner = LevelRunner(world, stage)
    samples, actions, info = [], [], {}

    def collect(frame, ram):
        samples.append(extract_sample(frame, ram))

    try:
        with torch.no_grad():
            for _ in range(MAX_STEPS):
                logits, _ = model(torch.from_numpy(runner.state))
                probs = torch.softmax(logits[0] / max(temperature, 1e-3), 0)
                action = int(torch.multinomial(probs, 1, generator=gen).item())
                actions.append(action)
                _, info = runner.step(action, on_frame=collect)
                if info.get("flag_get") or runner.done:
                    break
    finally:
        runner.close()
    if team != "pretrained":
        samples = [replace(s, sprite=tint(s.sprite, TEAM_COLOURS[team])) for s in samples]
    return Attempt(seed=seed, actions=tuple(actions), samples=tuple(samples), cleared=bool(info.get("flag_get")),
                   team=team)


def play_attempts(world, stage, runs, temperature, first_seed, model=None, team="pretrained"):
    model = model or load_model(world, stage)
    attempts = []
    for i, seed in enumerate(range(first_seed, first_seed + runs), 1):
        a = play_attempt(model, world, stage, seed, temperature, team)
        result = "cleared" if a.cleared else f"died at x={a.samples[-1].level_x}"
        print(f"{team} attempt {i}/{runs}: {result} ({a.frames} frames)", flush=True)
        attempts.append(a)
    return attempts


def replay(world, stage, actions):
    """Yield the game frames of an attempt again, from its recorded moves."""
    runner = LevelRunner(world, stage)
    try:
        for action in actions:
            frames, _ = runner.step(action)
            yield from frames
    finally:
        runner.close()


def draw_deaths(img, leader_sample, dead, scale):
    """A new image with a red X where each dead attempt's Mario was last seen."""
    out = img.copy()
    left = camera_left(leader_sample)
    r = 6 * scale
    for a in dead:
        last = a.samples[-1]
        if last.area != leader_sample.area:
            continue
        x = (last.level_x - left + SPRITE_W // 2) * scale
        y = int(np.clip(last.y + SPRITE_H - 8, 8, NES_H - 8)) * scale
        if -r <= x <= NES_W * scale + r:
            for colour, width in ((DARK, 3 * scale), (RED, 2 * scale)):
                cv2.line(out, (x - r, y - r), (x + r, y + r), colour, width, cv2.LINE_AA)
                cv2.line(out, (x - r, y + r), (x + r, y - r), colour, width, cv2.LINE_AA)
    return out


def caption(img, parts, scale):
    """A new image with a black caption bar under it; parts is [(text, colour), ...]."""
    bar = np.zeros((BAR_H * scale, img.shape[1], 3), dtype=np.uint8)
    font, thick, gap, margin = cv2.FONT_HERSHEY_SIMPLEX, max(2, scale // 2), 10 * scale, 8 * scale
    widths = [cv2.getTextSize(text, font, 1.0, thick)[0][0] for text, _ in parts]
    room = img.shape[1] - 2 * margin - gap * (len(parts) - 1)
    size = min(TEXT_MAX * scale, room / sum(widths))
    (_, text_h), _ = cv2.getTextSize("A", font, size, thick)
    x, y = margin, (BAR_H * scale + text_h) // 2
    for (text, colour), w in zip(parts, widths):
        cv2.putText(bar, text, (x, y), font, size, colour, thick, cv2.LINE_AA)
        x += int(w * size) + gap
    return np.vstack([img, bar])


def render(frame, t, leader, attempts, scale):
    others = [a for a in attempts if a is not leader]
    ghosts = [a.samples[t] for a in others if t < a.frames]
    mixed = composite_ghosts(frame, leader.samples[t], ghosts, GHOST_ALPHA)
    big = cv2.resize(mixed, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    big = draw_deaths(big, leader.samples[t], [a for a in others if not a.cleared and t >= a.frames], scale)
    teams = sorted({a.team for a in attempts})
    if len(teams) > 1:
        return caption(big, team_parts(attempts, t), scale)
    n = tally(attempts, t)
    return caption(big, [(f"{len(attempts)} AIs", WHITE), (f"playing {n['alive']}", GREY),
                         (f"cleared {n['cleared']}", GREEN), (f"died {n['dead']}", RED)], scale)


def team_parts(attempts, t):
    """Caption parts for a head-to-head: each team's clears so far, in its ghost colour."""
    parts = []
    for team in TEAM_COLOURS:
        members = [a for a in attempts if a.team == team]
        n = tally(members, t)
        parts.append((f"{team}: cleared {n['cleared']} died {n['dead']}", TEAM_COLOURS[team]))
    return parts


def final_card(last_img, attempts, scale):
    game = last_img[: NES_H * scale]
    teams = tally_by_team(attempts)
    if len(teams) > 1:
        return caption(game, [(f"{team} {c}/{n} cleared", TEAM_COLOURS[team]) for team, (c, n) in teams.items()], scale)
    cleared = sum(a.cleared for a in attempts)
    return caption(game, [(f"{cleared}/{len(attempts)} AIs cleared the level", GREEN if cleared else RED)], scale)


def show(img_rgb, next_tick):
    cv2.imshow(WINDOW, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    wait_ms = max(1, int((next_tick - time.monotonic()) * 1000))
    return (cv2.waitKey(wait_ms) & 0xFF) != QUIT_KEY


def make_video(world, stage, attempts, scale, window, out):
    leader = pick_leader(attempts)
    print(f"leader: attempt with seed {leader.seed} ({'cleared' if leader.cleared else 'got furthest'})")
    size = (NES_W * scale, (NES_H + BAR_H) * scale)
    recorder = Recorder(out, 1, NES_FPS, size=size)
    next_tick, tick, img = time.monotonic(), 1 / NES_FPS, None
    try:
        for t, frame in enumerate(replay(world, stage, leader.actions)):
            if t >= leader.frames:
                break
            img = render(frame, t, leader, attempts, scale)
            recorder.write(img)
            next_tick += tick
            if window and not show(img, next_tick):
                print("Stopped early; saved what was done.")
                return
        card = final_card(img, attempts, scale)
        for _ in range(HOLD_SECONDS * NES_FPS):
            recorder.write(card)
            next_tick += tick
            if window and not show(card, next_tick):
                return
    finally:
        recorder.close()
        print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=parse_level, default=(1, 1), help="e.g. 1-1")
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="how many attempts")
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="randomness of moves")
    p.add_argument("--seed", type=int, default=0, help="change for a different set of attempts")
    p.add_argument("--scale", type=int, default=DEFAULT_SCALE, help="video size: 256x268 times this")
    p.add_argument("--no-window", action="store_true", help="don't show it, just save the file")
    p.add_argument("--out", help="file name in recordings/ (default: mario_<level>_ghosts.mp4)")
    p.add_argument("--challenger", help="race your checkpoint (e.g. checkpoints/1-3.pt) against the pretrained agent; "
                                        "its ghosts are cyan")
    args = p.parse_args()
    if args.runs < 1:
        sys.exit("--runs must be at least 1.")
    if args.temperature < 0:
        sys.exit("--temperature can't be negative.")
    world, stage = args.level
    attempts = play_attempts(world, stage, args.runs, args.temperature, args.seed)
    suffix = "ghosts"
    if args.challenger:
        challenger = load_weights(args.challenger)
        attempts += play_attempts(world, stage, args.runs, args.temperature, args.seed, challenger, "yours")
        suffix = "vs"
        for team, (c, n) in tally_by_team(attempts).items():
            print(f"{team}: {c}/{n} cleared")
    out = RECORDINGS_DIR / (Path(args.out).name if args.out else f"mario_{world}-{stage}_{suffix}.mp4")
    if out.suffix != ".mp4":
        out = out.with_suffix(".mp4")
    try:
        make_video(world, stage, attempts, args.scale, not args.no_window, out)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
