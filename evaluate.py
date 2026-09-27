"""Pretrained agent vs your checkpoint on one level: clear rate, distance and time, as a markdown table.

Run: uv run python evaluate.py --level 1-3 --model checkpoints/1-3.pt --runs 30
Writes docs/results_<level>.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from ghost_race import play_attempt
from play import load_model, load_weights, parse_level
from results import summarise, table

HERE = Path(__file__).resolve().parent
DEFAULT_TEMPERATURE = 0.5


def evaluate(model, world, stage, runs, temperature, team):
    greedy = play_attempt(model, world, stage, seed=0, temperature=0.0, team=team)
    sampled = [play_attempt(model, world, stage, seed=s, temperature=temperature, team=team) for s in range(runs)]
    return greedy, summarise(sampled)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=parse_level, default=(1, 1))
    p.add_argument("--model", required=True, help="your checkpoint, e.g. checkpoints/1-3.pt")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = p.parse_args()
    if args.runs < 1:
        sys.exit("--runs must be at least 1.")
    world, stage = args.level
    level = f"{world}-{stage}"
    rows = []
    for name, model, team in (("pretrained (vietnh1009)", load_model(world, stage), "pretrained"),
                              ("yours (fine-tuned)", load_weights(args.model), "yours")):
        greedy, summary = evaluate(model, world, stage, args.runs, args.temperature, team)
        rows.append((name, greedy, summary))
        print(f"{name}: {summary}", flush=True)
    out = HERE / "docs" / f"results_{level}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(table(rows, level, args.runs, args.temperature))
    print(out.read_text())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
