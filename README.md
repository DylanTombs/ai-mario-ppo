# Mario PPO agent

- **VS Code:** Run and Debug → "Mario AI (pick level)" or "Mario AI: record level" → type a level like `1-1`.
- **Terminal:**
  ```bash
  uv run python play.py --level 1-1                 # watch
  uv run python play.py --level 1-1 4-1 --record    # watch + save recordings/mario_<level>.mp4
  uv run python play.py --level 1-1 --no-window     # just save the file, fast
  ```
- Recordings come straight from the game, not a screen capture: 1024×960, 60 fps, sharp pixels. `--scale 5` for bigger.
- **Ghost race** (many attempts at once): the AI plays a level many times with a little randomness. The fastest clear is the main video, every other attempt is a see-through ghost Mario, and a red ✕ marks where each one died. A bar underneath counts playing / cleared / died.
  ```bash
  uv run python ghost_race.py --level 1-1                         # 30 attempts, window + recordings/mario_1-1_ghosts.mp4
  uv run python ghost_race.py --level 1-1 --runs 50 --no-window   # more ghosts, just save
  uv run python ghost_race.py --level 4-1 --temperature 0.8       # more randomness = more deaths
  ```
  `--seed 5` gives a different set of attempts. It plays every attempt first (about 2 s each), then the window opens.
- **Levels it clears:** 1-1, 1-2, 1-4, 2-2, 2-3, 2-4, 3-2, 3-3, 3-4, 4-1, 4-2, 4-3, 4-4, 5-2, 5-3, 5-4, 6-1, 6-2, 6-3, 6-4, 7-4, 8-2. It dies on 1-3, 2-1, 3-1, 5-1, 7-1, 7-2, 7-3, 8-1, 8-3 (no model for 8-4). A death is useful footage too.

## Setup (once)

```bash
./setup.sh
```

Needs [uv](https://docs.astral.sh/uv/). This makes a Python 3.13 env and downloads the trained models into `models/`.

## Tests

```bash
uv run pytest
```

## Credits

The trained PPO agents come from [vietnh1009/Super-mario-bros-PPO-pytorch](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch) (MIT licence, copied into `models/` by `setup.sh`). Playback, recording and the ghost race are this repo.
