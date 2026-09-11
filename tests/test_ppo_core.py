"""Tests for the PPO maths: advantages, the clipped loss, and reward shaping."""
import numpy as np
import pytest
import torch

from ppo_core import PPOConfig, compute_gae, ppo_loss, shape_reward


def test_gae_single_step_is_td_error():
    adv, ret = compute_gae(
        rewards=np.array([[1.0]]), values=np.array([[0.5]]), dones=np.array([[0.0]]),
        last_values=np.array([2.0]), gamma=0.9, lam=0.95,
    )
    assert adv[0, 0] == pytest.approx(1.0 + 0.9 * 2.0 - 0.5)
    assert ret[0, 0] == pytest.approx(adv[0, 0] + 0.5)


def test_gae_does_not_bootstrap_past_episode_end():
    adv, _ = compute_gae(
        rewards=np.array([[1.0], [1.0]]), values=np.array([[0.0], [0.0]]), dones=np.array([[1.0], [0.0]]),
        last_values=np.array([100.0]), gamma=1.0, lam=1.0,
    )
    assert adv[0, 0] == pytest.approx(1.0)  # step 0 ended its episode: nothing from step 1 leaks back
    assert adv[1, 0] == pytest.approx(101.0)


def test_gae_handles_several_envs_independently():
    adv, _ = compute_gae(
        rewards=np.array([[1.0, 0.0]]), values=np.zeros((1, 2)), dones=np.zeros((1, 2)),
        last_values=np.array([0.0, 3.0]), gamma=1.0, lam=1.0,
    )
    np.testing.assert_allclose(adv[0], [1.0, 3.0])


def test_gae_does_not_mutate_inputs():
    rewards = np.array([[1.0], [2.0]])
    before = rewards.copy()
    compute_gae(rewards, np.zeros((2, 1)), np.zeros((2, 1)), np.zeros(1), 0.9, 0.9)
    np.testing.assert_array_equal(rewards, before)


def _batch(n=8, actions=3):
    torch.manual_seed(0)
    logits = torch.randn(n, actions, requires_grad=True)
    acts = torch.randint(0, actions, (n,))
    old_log_probs = torch.log_softmax(logits.detach(), -1).gather(1, acts[:, None]).squeeze(1)
    return logits, acts, old_log_probs


def test_loss_with_unchanged_policy_has_ratio_one():
    logits, acts, old = _batch()
    values = torch.zeros(8)
    out = ppo_loss(logits, values, acts, old, torch.ones(8), torch.zeros(8), PPOConfig())
    assert out["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert out["clip_frac"] == pytest.approx(0.0)
    assert out["policy_loss"] == pytest.approx(-1.0, abs=1e-5)  # -mean(ratio * adv) with ratio 1, adv 1


def test_loss_clips_big_policy_moves():
    logits, acts, old = _batch()
    shifted = old - 1.0  # new policy far more likely than the old one -> ratio e^1 > 1 + clip
    out = ppo_loss(logits, torch.zeros(8), acts, shifted, torch.ones(8), torch.zeros(8), PPOConfig(clip=0.2))
    assert out["clip_frac"] == pytest.approx(1.0)
    assert out["policy_loss"] == pytest.approx(-1.2, abs=1e-5)


def test_loss_is_differentiable():
    logits, acts, old = _batch()
    values = torch.zeros(8, requires_grad=True)
    out = ppo_loss(logits, values, acts, old, torch.randn(8), torch.randn(8), PPOConfig())
    out["loss"].backward()
    assert logits.grad is not None and values.grad is not None


@pytest.mark.parametrize("env_reward,flag,died,expected", [
    (3.0, False, False, 0.2),
    (0.0, True, False, 5.0),
    (-15.0, False, True, -2.0),
    (60.0, False, False, 1.0),  # clipped
])
def test_shape_reward(env_reward, flag, died, expected):
    assert shape_reward(env_reward, flag, died) == pytest.approx(expected)
