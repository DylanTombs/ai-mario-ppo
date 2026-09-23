"""Training curves from runs/<level>/updates.csv -> docs/training_<level>.png.

Run: uv run python plot_training.py --level 1-3
     add --baseline-x 1240 to mark how far the pretrained agent gets (a dashed reference line)
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from play import parse_level  # noqa: E402

HERE = Path(__file__).resolve().parent
SERIES = "#257de0"
REFERENCE = "#666666"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read_updates(path):
    if not path.exists():
        sys.exit(f"No training log at {path}. Run train.py first.")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no updates yet.")
    return [{k: float(v) for k, v in r.items()} for r in rows]


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def plot(rows, level, baseline_x, out):
    minutes = [r["seconds"] / 60 for r in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, dpi=150)
    top.plot(minutes, [r["clear_rate"] * 100 for r in rows], color=SERIES, linewidth=2)
    style(top, f"Level {level}: clear rate (last 50 episodes)", "% of episodes cleared")
    top.set_ylim(0, 100)
    bottom.plot(minutes, [r["mean_x"] for r in rows], color=SERIES, linewidth=2)
    style(bottom, "How far Mario gets", "mean x position")
    if baseline_x:
        bottom.axhline(baseline_x, color=REFERENCE, linewidth=1.5, linestyle="--")
        bottom.annotate("pretrained agent", (minutes[0], baseline_x), xytext=(4, 4),
                        textcoords="offset points", color=MUTED, fontsize=9)
    bottom.set_xlabel("training time (minutes)", color=MUTED)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=parse_level, default=(1, 1))
    p.add_argument("--baseline-x", type=float, help="x position the pretrained agent reaches, drawn as a reference")
    args = p.parse_args()
    world, stage = args.level
    name = f"{world}-{stage}"
    rows = read_updates(HERE / "runs" / name / "updates.csv")
    plot(rows, name, args.baseline_x, HERE / "docs" / f"training_{name}.png")


if __name__ == "__main__":
    main()
