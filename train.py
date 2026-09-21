"""Train (or fine-tune) your own PPO agent on one level.

Fine-tune the pretrained agent on a level it fails:
    uv run python train.py --level 1-3 --init pretrained --minutes 60
From scratch:
    uv run python train.py --level 1-1 --init scratch --minutes 240
Continue your own run:
    uv run python train.py --level 1-3 --init checkpoints/1-3.pt

Writes checkpoints/<level>.pt (best so far by clear rate, then distance) and runs/<level>/*.csv.
Plot with: uv run python plot_training.py --level 1-3
"""
import argparse
import csv
import sys
import time
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from envs import ParallelEnvs
from model import PPO
from play import MODELS_DIR, STACK, parse_level
from ppo_core import PPOConfig, compute_gae, ppo_loss
from runner import ACTIONS

HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE / "checkpoints"
RUNS = HERE / "runs"
RECENT = 50  # episodes in the rolling clear-rate / distance window
UPDATE_FIELDS = ["update", "seconds", "frames", "episodes", "clear_rate", "mean_x", "mean_return",
                 "loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"]
EPISODE_FIELDS = ["episode", "update", "return", "steps", "x", "cleared"]


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(init, world, stage):
    model = PPO(STACK, len(ACTIONS))
    if init == "scratch":
        return model
    path = MODELS_DIR / f"ppo_super_mario_bros_{world}_{stage}" if init == "pretrained" else Path(init)
    if not path.exists():
        sys.exit(f"No weights at {path}. Run ./setup.sh for the pretrained models, or use --init scratch.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
    return model


def collect(envs, model, device, steps):
    """Play `steps` moves in every env. Returns the rollout arrays and finished episodes."""
    n = envs.n
    obs = np.zeros((steps, n, STACK, 84, 84), dtype=np.float16)
    actions = np.zeros((steps, n), dtype=np.int64)
    log_probs = np.zeros((steps, n), dtype=np.float32)
    values = np.zeros((steps, n), dtype=np.float32)
    rewards = np.zeros((steps, n), dtype=np.float32)
    dones = np.zeros((steps, n), dtype=np.float32)
    episodes = []
    state = envs.states()
    with torch.no_grad():
        for t in range(steps):
            logits, value = model(torch.from_numpy(state).to(device))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            obs[t], actions[t] = state, action.cpu().numpy()
            log_probs[t] = dist.log_prob(action).cpu().numpy()
            values[t] = value.squeeze(1).cpu().numpy()
            state, rewards[t], dones[t], finished = envs.step(actions[t])
            episodes.extend(finished)
        _, last_value = model(torch.from_numpy(state).to(device))
    rollout = dict(obs=obs, actions=actions, log_probs=log_probs, values=values,
                   rewards=rewards, dones=dones, last_values=last_value.squeeze(1).cpu().numpy())
    return rollout, episodes


def learn(model, optimizer, rollout, cfg, device):
    """A few epochs of minibatch PPO updates on one rollout. Returns averaged diagnostics."""
    adv, ret = compute_gae(rollout["rewards"], rollout["values"], rollout["dones"],
                           rollout["last_values"], cfg.gamma, cfg.lam)
    flat = lambda a: torch.as_tensor(a.reshape(-1, *a.shape[2:]))
    obs = flat(rollout["obs"])
    actions, old_lp = flat(rollout["actions"]).to(device), flat(rollout["log_probs"]).to(device)
    adv_t = flat(adv.astype(np.float32)).to(device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    ret_t = flat(ret.astype(np.float32)).to(device)
    size = len(actions)
    batch = size // cfg.minibatches
    stats = []
    for _ in range(cfg.epochs):
        for idx in torch.randperm(size).split(batch):
            logits, values = model(obs[idx].float().to(device))
            out = ppo_loss(logits, values.squeeze(1), actions[idx], old_lp[idx], adv_t[idx], ret_t[idx], cfg)
            optimizer.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            stats.append({**out, "loss": out["loss"].item()})
    return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


def score(recent):
    """Higher is better: clear rate first, then how far it gets."""
    if not recent:
        return (0.0, 0.0)
    return (np.mean([e["cleared"] for e in recent]), np.mean([e["x"] for e in recent]))


def open_csv(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="")
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    return f, writer


def train(args):
    world, stage = args.level
    name = f"{world}-{stage}"
    cfg = replace(PPOConfig(), lr=args.lr, steps_per_env=args.steps)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    model = build_model(args.init, world, stage).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    run_dir = RUNS / name
    upd_file, upd_log = open_csv(run_dir / "updates.csv", UPDATE_FIELDS)
    ep_file, ep_log = open_csv(run_dir / "episodes.csv", EPISODE_FIELDS)
    CHECKPOINTS.mkdir(exist_ok=True)
    ckpt = CHECKPOINTS / f"{name}.pt"
    print(f"Training {name} from {args.init} on {device} with {args.envs} envs. Ctrl+C stops and keeps the best.")
    envs = ParallelEnvs(world, stage, args.envs)
    recent, best, n_episodes, start = deque(maxlen=RECENT), (-1.0, -1.0), 0, time.monotonic()
    try:
        for update in range(1, args.updates + 1):
            model.eval()
            rollout, finished = collect(envs, model, device, cfg.steps_per_env)
            model.train()
            stats = learn(model, optimizer, rollout, cfg, device)
            for e in finished:
                n_episodes += 1
                recent.append(e)
                ep_log.writerow({"episode": n_episodes, "update": update, **e})
            clear_rate, mean_x = score(recent)
            elapsed = time.monotonic() - start
            upd_log.writerow({"update": update, "seconds": round(elapsed), "episodes": n_episodes,
                              "frames": update * cfg.steps_per_env * envs.n * 4, "clear_rate": clear_rate,
                              "mean_x": mean_x, "mean_return": np.mean([e["return"] for e in recent]) if recent else 0,
                              **stats})
            upd_file.flush()
            ep_file.flush()
            if len(recent) >= min(10, RECENT) and (clear_rate, mean_x) > best:
                best = (clear_rate, mean_x)
                torch.save({"model": model.state_dict(), "level": name, "update": update,
                            "clear_rate": float(clear_rate), "mean_x": float(mean_x), "config": asdict(cfg)}, ckpt)
            print(f"update {update:4d}  {elapsed / 60:5.1f} min  episodes {n_episodes:5d}  "
                  f"clear {clear_rate:5.0%}  x {mean_x:6.0f}  kl {stats['approx_kl']:.4f}", flush=True)
            if args.minutes and elapsed > args.minutes * 60:
                break
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        envs.close()
        upd_file.close()
        ep_file.close()
    if best[0] < 0:
        print("Too few finished episodes to save a checkpoint; train for longer.")
    else:
        print(f"Best clear rate {best[0]:.0%} (mean x {best[1]:.0f}) -> {ckpt}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=parse_level, default=(1, 1), help="e.g. 1-3")
    p.add_argument("--init", default="pretrained", help="pretrained, scratch, or a checkpoint path")
    p.add_argument("--envs", type=int, default=8, help="games played in parallel")
    p.add_argument("--updates", type=int, default=10_000, help="max PPO updates")
    p.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = no limit)")
    p.add_argument("--steps", type=int, default=PPOConfig.steps_per_env, help="moves per env per update")
    p.add_argument("--lr", type=float, default=PPOConfig.lr)
    p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.envs < 1 or args.steps < PPOConfig.minibatches:
        sys.exit("--envs must be >= 1 and --steps >= 4.")
    train(args)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
