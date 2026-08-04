#!/bin/bash
# One-time setup: Python 3.13 env + the 31 trained PPO models from vietnh1009 (MIT).
set -euo pipefail
cd "$(dirname "$0")"
uv sync --python 3.13
if [ ! -f models/ppo_super_mario_bros_1_1 ]; then
  tmp=$(mktemp -d)
  git clone -q --depth 1 https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch "$tmp/repo"
  mkdir -p models && cp "$tmp/repo/trained_models/"* models/ && cp "$tmp/repo/LICENSE" models/LICENSE-Super-mario-bros-PPO-pytorch
  rm -rf "$tmp"
fi
echo "Ready. Try: uv run python play.py --level 1-1"
