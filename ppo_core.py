"""PPO maths kept free of the game so it can be tested on its own.

compute_gae   generalised advantage estimates over a (steps, envs) rollout
ppo_loss      clipped surrogate + value loss + entropy bonus, with diagnostics
shape_reward  the game's reward squashed to a stable scale, plus clear / death signals
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

REWARD_SCALE = 15.0   # the game's per-step reward is x progress - time penalty, roughly within +-15
FLAG_BONUS = 5.0
DEATH_PENALTY = 1.0


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.9
    lam: float = 1.0
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    lr: float = 1e-4
    epochs: int = 10
    minibatches: int = 4
    steps_per_env: int = 512
    max_grad_norm: float = 0.5


def compute_gae(rewards, values, dones, last_values, gamma, lam):
    """Advantages and returns for arrays shaped (steps, envs). dones[t] means step t ended an episode."""
    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards, dtype=np.float64)
    running = np.zeros(rewards.shape[1], dtype=np.float64)
    for t in reversed(range(steps)):
        next_values = last_values if t == steps - 1 else values[t + 1]
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
    return advantages, advantages + values


def ppo_loss(logits, values, actions, old_log_probs, advantages, returns, cfg):
    """The PPO objective for one minibatch. Returns the loss tensor plus float diagnostics."""
    log_probs_all = torch.log_softmax(logits, -1)
    log_probs = log_probs_all.gather(1, actions[:, None]).squeeze(1)
    ratio = torch.exp(log_probs - old_log_probs)
    clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    value_loss = F.smooth_l1_loss(values, returns)
    entropy = -(log_probs_all.exp() * log_probs_all).sum(-1).mean()
    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
    with torch.no_grad():
        approx_kl = (old_log_probs - log_probs).mean().item()
        clip_frac = ((ratio - 1).abs() > cfg.clip).float().mean().item()
    return {
        "loss": loss,
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
    }


def shape_reward(env_reward, flag, died):
    """Squash the game's reward into [-1, 1] and add clear bonus / death penalty."""
    reward = float(np.clip(env_reward / REWARD_SCALE, -1.0, 1.0))
    if flag:
        reward += FLAG_BONUS
    if died:
        reward -= DEATH_PENALTY
    return reward
