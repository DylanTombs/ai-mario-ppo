"""Tests for the ghost overlay: where each attempt's Mario is, and drawing them on the leader's view."""
import numpy as np
import pytest

from ghosts import (
    MARIO_COLORS,
    SPRITE_H,
    SPRITE_W,
    Attempt,
    Sample,
    camera_left,
    composite_ghosts,
    extract_sample,
    pick_leader,
    tally,
    tally_by_team,
    tint,
)

SKY = (104, 136, 252)
RED = MARIO_COLORS[1]
AREA = 194


def make_ram(level_x, screen_x, y, area=AREA):
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[0x6D], ram[0x86] = divmod(level_x, 256)
    ram[0x71C] = (int(ram[0x86]) - screen_x) % 256
    ram[0x3B8] = y
    ram[0x750] = area
    return ram


def sky_frame():
    return np.full((240, 256, 3), SKY, dtype=np.uint8)


def sample(level_x, screen_x=100, y=150, area=AREA, sprite=None):
    if sprite is None:
        sprite = np.zeros((SPRITE_H, SPRITE_W, 4), dtype=np.uint8)
        sprite[20, 5] = (*RED, 255)
    return Sample(level_x=level_x, screen_x=screen_x, y=y, area=area, sprite=sprite)


def test_extract_sample_reads_position_from_ram():
    s = extract_sample(sky_frame(), make_ram(level_x=700, screen_x=112, y=94))
    assert (s.level_x, s.screen_x, s.y, s.area) == (700, 112, 94, AREA)


def test_extract_sample_keeps_only_mario_colours():
    frame = sky_frame()
    frame[100 + 20, 50 + 3] = RED                  # a Mario pixel inside his box
    frame[100 + 5, 50 + 8] = (0, 168, 0)           # green hill pixel inside his box
    s = extract_sample(frame, make_ram(level_x=50, screen_x=50, y=100))
    assert s.sprite.shape == (SPRITE_H, SPRITE_W, 4)
    assert s.sprite[20, 3, 3] == 255 and tuple(s.sprite[20, 3, :3]) == RED
    assert s.sprite[5, 8, 3] == 0                  # hill is see-through
    assert s.sprite[0, 0, 3] == 0                  # sky is see-through


def test_extract_sample_clips_at_screen_edge():
    s = extract_sample(sky_frame(), make_ram(level_x=250, screen_x=250, y=230))
    assert s.sprite.shape == (SPRITE_H, SPRITE_W, 4)


def test_camera_left_is_level_x_minus_screen_x():
    assert camera_left(sample(level_x=900, screen_x=112)) == 788


def test_pick_leader_prefers_fastest_clear():
    slow = Attempt(seed=1, actions=(), samples=(sample(1),) * 10, cleared=True)
    fast = Attempt(seed=2, actions=(), samples=(sample(1),) * 5, cleared=True)
    died = Attempt(seed=3, actions=(), samples=(sample(3000),) * 2, cleared=False)
    assert pick_leader([slow, died, fast]).seed == 2


def test_pick_leader_falls_back_to_furthest():
    near = Attempt(seed=1, actions=(), samples=(sample(500),), cleared=False)
    far = Attempt(seed=2, actions=(), samples=(sample(2000),), cleared=False)
    assert pick_leader([near, far]).seed == 2


def test_tally_counts_alive_cleared_and_dead_at_frame():
    a = Attempt(seed=1, actions=(), samples=(sample(1),) * 10, cleared=True)
    b = Attempt(seed=2, actions=(), samples=(sample(1),) * 3, cleared=False)
    c = Attempt(seed=3, actions=(), samples=(sample(1),) * 20, cleared=False)
    assert tally([a, b, c], t=5) == {"alive": 2, "cleared": 0, "dead": 1}
    assert tally([a, b, c], t=15) == {"alive": 1, "cleared": 1, "dead": 1}


def test_composite_draws_ghost_relative_to_leader_camera_without_mutating():
    frame = sky_frame()
    before = frame.copy()
    leader = sample(level_x=1000, screen_x=100)       # camera at 900
    ghost = sample(level_x=950, y=150)                 # should land at screen x 50
    out = composite_ghosts(frame, leader, [ghost], alpha=1.0)
    assert np.array_equal(frame, before)
    assert tuple(out[150 + 20, 50 + 5]) == RED
    assert tuple(out[150 + 20, 51 + 5]) == SKY


def test_composite_skips_ghosts_off_screen_or_in_another_area():
    leader = sample(level_x=1000, screen_x=100)
    off = sample(level_x=5000)
    other_area = sample(level_x=950, area=AREA + 1)
    out = composite_ghosts(sky_frame(), leader, [off, other_area], alpha=1.0)
    assert np.array_equal(out, sky_frame())


@pytest.mark.parametrize("alpha", [0.3, 0.6])
def test_composite_blends_with_alpha(alpha):
    leader = sample(level_x=1000, screen_x=100)
    out = composite_ghosts(sky_frame(), leader, [sample(level_x=950)], alpha=alpha)
    expected = np.round(np.array(SKY) * (1 - alpha) + np.array(RED) * alpha)
    assert np.allclose(out[170, 55], expected, atol=1)


def test_tint_recolours_only_mario_pixels_and_keeps_alpha():
    sprite = np.zeros((SPRITE_H, SPRITE_W, 4), dtype=np.uint8)
    sprite[3, 4] = (*RED, 255)
    out = tint(sprite, (0, 200, 255))
    assert out is not sprite
    assert tuple(out[3, 4, :3]) != RED and out[3, 4, 3] == 255
    assert out[3, 4, 2] > out[3, 4, 0]  # bluish now
    assert out[0, 0, 3] == 0
    assert tuple(sprite[3, 4, :3]) == RED  # original untouched


def test_tally_by_team_counts_clears_per_team():
    s = sample(10)
    attempts = [
        Attempt(seed=0, actions=(), samples=(s,), cleared=True, team="pretrained"),
        Attempt(seed=1, actions=(), samples=(s,), cleared=False, team="pretrained"),
        Attempt(seed=2, actions=(), samples=(s,), cleared=True, team="yours"),
    ]
    assert tally_by_team(attempts) == {"pretrained": (1, 2), "yours": (1, 1)}


def test_attempt_team_defaults_to_pretrained():
    assert Attempt(seed=0, actions=(), samples=(), cleared=False).team == "pretrained"
