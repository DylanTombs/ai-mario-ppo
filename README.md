# Mario PPO: fine-tuning an AI that couldn't beat 1-3

[![tests](https://github.com/DylanTombs/ai-mario-ppo/actions/workflows/tests.yml/badge.svg)](https://github.com/DylanTombs/ai-mario-ppo/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.13-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)

The public pretrained PPO agents for Super Mario Bros clear most levels, but **level 1-3 beats them**: the
greedy agent falls to its death every time. This repo adds a PPO trainer, fine-tunes that agent, and races the
two head to head. In about 1.5 hours on a laptop, the fine-tuned agent went from **0% to 100%** clears.

![your agent (cyan ghosts) vs the pretrained agent on 1-3](docs/duel_1-3.gif)

*15 attempts each, with a little randomness in every move. White ghosts are the pretrained agent, cyan ghosts
are the fine-tuned one, and a red ✕ marks where an attempt died.*

## Results on level 1-3

| Agent | Greedy run | Clear rate | Mean furthest x | Median clear time |
|---|---|---:|---:|---:|
| pretrained ([vietnh1009](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch)) | dies at x=2195 | 17% | 1646 | 17.7 s |
| **fine-tuned (this repo)** | **clears** | **100%** | **2425** | **14.0 s** |

30 attempts per agent at sampling temperature 0.5, plus one greedy run each (`evaluate.py`, full table in
[docs/results_1-3.md](docs/results_1-3.md)). The fine-tuned agent clears every time, and 3.7 s faster.

![training curve](docs/training_1-3.png)

Fine-tuned from the pretrained 1-3 weights with 8 parallel games on an Apple M-series laptop (PyTorch MPS).
Clears started at about 3 minutes, passed 50% at 15 minutes and held at 80-95% after 40 minutes. Training ran
for about 1.5 hours.

## How it works

```mermaid
flowchart LR
    subgraph workers [8 game processes]
        g1[NES emulator<br/>frame skip + stack] --- g2[...]
    end
    workers -->|states, shaped rewards| roll[rollout<br/>512 steps × 8 games]
    roll --> gae[GAE advantages]
    gae --> ppo[PPO update<br/>clipped objective, 10 epochs]
    ppo -->|new policy| workers
    ppo --> ckpt[(best checkpoint<br/>by clear rate)]
    ckpt --> eval[evaluate.py / ghost_race.py]
```

| File | What it does |
|---|---|
| `ppo_core.py` | The maths: generalised advantage estimation, the clipped PPO loss with entropy bonus, reward shaping. Pure functions, unit tested. |
| `envs.py` | Runs N copies of a level in separate processes and steps them together. |
| `train.py` | Collects rollouts, runs PPO updates, logs to CSV, keeps the best checkpoint. Fine-tune from pretrained, from scratch, or resume. |
| `evaluate.py` | Pretrained vs yours: clear rate, distance and clear time → a markdown table. |
| `ghost_race.py` | Plays many attempts and renders them as ghosts over the fastest clear. `--challenger` races two agents. |
| `plot_training.py` | Training curves → PNG. |
| `play.py` | Watch or record any agent on any level at a clean 60 fps. |

**Reward shaping.** The game's per-step reward (progress minus a time penalty) is scaled into [-1, 1], with
+5 for reaching the flag and -1 for dying.

## Try it

```bash
./setup.sh                                                  # Python 3.13 env + the pretrained models
uv run python train.py --level 1-3 --init pretrained --minutes 60
uv run python evaluate.py --level 1-3 --model checkpoints/1-3.pt
uv run python ghost_race.py --level 1-3 --challenger checkpoints/1-3.pt   # the duel video
uv run python play.py --level 1-3 --model checkpoints/1-3.pt --record     # a clean recording of yours
```

Train any level the pretrained agents fail (1-3, 2-1, 3-1, 5-1, 7-1, 7-2, 7-3, 8-1, 8-3), or try one from
scratch with `--init scratch`. That takes far longer, so give it a few hours. Ctrl+C stops training and keeps
the best checkpoint.

## Ghost race

![30 attempts at 1-1 as ghosts](docs/ghost_race.gif)

One agent plays a level many times with a little randomness. The fastest clear becomes the main video, every
other attempt is a see-through ghost, and a red ✕ marks each death. Positions come from the NES RAM, and each
ghost is Mario's own sprite cut out of its frame.

```bash
uv run python ghost_race.py --level 1-1                         # 30 attempts, window + recordings/
uv run python ghost_race.py --level 4-1 --temperature 0.8       # more randomness, more deaths
```

## Tests

```bash
uv run pytest
```

The PPO maths, ghost compositing and results tables are unit tested. CI runs them without the emulator.

## Credits

The pretrained agents, and the network layout in `model.py` that their weights need, are from
[vietnh1009/Super-mario-bros-PPO-pytorch](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch)
(MIT, © 2020 Viet Nguyen). `setup.sh` downloads them along with their licence. This repo adds the trainer,
evaluation, ghost race, duel mode and recording. The game environment is
[gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros). Super Mario Bros is © Nintendo; this
is a non-commercial research demo.
