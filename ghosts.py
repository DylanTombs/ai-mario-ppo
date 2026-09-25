"""Ghost overlay: where each attempt's Mario was on every frame, drawn over one leader run.

Positions come from the NES RAM (same addresses gym-super-mario-bros reads):
level x = page 0x6D * 256 + 0x86, on-screen x = (0x86 - 0x71C) % 256, sprite top y = 0x3B8,
area = 0x750. Mario's sprite box is 16 wide and 32 tall from (screen x, y); only pixels in
Mario's own palette are kept, so scenery behind him stays out of the ghost.
"""
from dataclasses import dataclass

import numpy as np

SPRITE_W, SPRITE_H = 16, 32
# Mario's palette (brown, red, skin) as nes_py renders it.
MARIO_COLORS = ((172, 124, 0), (248, 56, 0), (252, 160, 68))
RAM_PAGE, RAM_X, RAM_SCREEN_EDGE, RAM_Y, RAM_AREA = 0x6D, 0x86, 0x71C, 0x3B8, 0x750


@dataclass(frozen=True)
class Sample:
    """One attempt's Mario on one frame."""
    level_x: int
    screen_x: int
    y: int
    area: int
    sprite: np.ndarray  # (SPRITE_H, SPRITE_W, 4) RGBA, alpha 0 where not Mario


@dataclass(frozen=True)
class Attempt:
    """One full play of the level."""
    seed: int
    actions: tuple
    samples: tuple
    cleared: bool
    team: str = "pretrained"

    @property
    def frames(self):
        return len(self.samples)

    @property
    def furthest(self):
        return max((s.level_x for s in self.samples), default=0)


def crop(frame, x, y, w, h):
    """frame[y:y+h, x:x+w], padded with zeros where the box leaves the frame."""
    out = np.zeros((h, w, frame.shape[2]), dtype=frame.dtype)
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if x0 < x1 and y0 < y1:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = frame[y0:y1, x0:x1]
    return out


def mario_mask(rgb):
    """True where a pixel is one of Mario's colours."""
    return np.any([np.all(rgb == c, axis=-1) for c in MARIO_COLORS], axis=0)


def extract_sample(frame, ram):
    """Read Mario's position from RAM and cut his sprite out of the frame."""
    x = int(ram[RAM_X])
    screen_x = (x - int(ram[RAM_SCREEN_EDGE])) % 256
    y = int(ram[RAM_Y])
    box = crop(frame, screen_x, y, SPRITE_W, SPRITE_H)
    alpha = np.where(mario_mask(box), 255, 0).astype(np.uint8)
    return Sample(
        level_x=int(ram[RAM_PAGE]) * 256 + x,
        screen_x=screen_x,
        y=y,
        area=int(ram[RAM_AREA]),
        sprite=np.dstack([box, alpha]),
    )


def camera_left(leader_sample):
    """Level x of the left edge of the leader's screen."""
    return leader_sample.level_x - leader_sample.screen_x


def pick_leader(attempts):
    """The fastest attempt to clear the level, or the one that got furthest if none did."""
    cleared = [a for a in attempts if a.cleared]
    if cleared:
        return min(cleared, key=lambda a: a.frames)
    return max(attempts, key=lambda a: a.furthest)


def tally(attempts, t):
    """How many attempts are still playing, have cleared, or have died by frame t."""
    ended = [a for a in attempts if t >= a.frames]
    cleared = sum(a.cleared for a in ended)
    return {"alive": len(attempts) - len(ended), "cleared": cleared, "dead": len(ended) - cleared}


def composite_ghosts(frame, leader_sample, ghosts, alpha):
    """A new frame with each ghost sample blended in, placed relative to the leader's camera."""
    out = frame.astype(np.float32)
    left = camera_left(leader_sample)
    h, w = frame.shape[:2]
    for g in ghosts:
        if g.area != leader_sample.area:
            continue
        x, y = g.level_x - left, g.y
        if x + SPRITE_W <= 0 or x >= w or y + SPRITE_H <= 0 or y >= h:
            continue
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + SPRITE_W, w), min(y + SPRITE_H, h)
        sprite = g.sprite[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
        a = (sprite[..., 3:] / 255.0) * alpha
        region = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = region * (1 - a) + sprite[..., :3] * a
    return np.round(out).astype(np.uint8)


def tint(sprite, colour, strength=0.75):
    """A new RGBA sprite with its visible pixels pushed towards colour (keeps shading)."""
    rgb = sprite[..., :3].astype(np.float32)
    shade = rgb.mean(-1, keepdims=True) / 255.0
    target = np.array(colour, dtype=np.float32) * (0.5 + shade)
    mixed = np.clip(rgb * (1 - strength) + target * strength, 0, 255)
    visible = sprite[..., 3:] > 0
    out = sprite.copy()
    out[..., :3] = np.where(visible, mixed, rgb).astype(np.uint8)
    return out


def tally_by_team(attempts):
    """{team: (cleared, total)} in the order teams first appear."""
    teams = {}
    for a in attempts:
        cleared, total = teams.get(a.team, (0, 0))
        teams[a.team] = (cleared + a.cleared, total + 1)
    return teams
