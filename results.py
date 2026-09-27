"""Turn evaluation attempts into numbers and a markdown table (no game needed, so it is unit tested)."""
import statistics

NES_FPS = 60


def summarise(attempts):
    """Clear rate, mean furthest x and median clear time (seconds) over a list of attempts."""
    clears = [a for a in attempts if a.cleared]
    return {
        "runs": len(attempts),
        "clear_rate": len(clears) / len(attempts) if attempts else 0.0,
        "mean_x": statistics.mean(a.furthest for a in attempts) if attempts else 0.0,
        "median_clear_s": statistics.median(a.frames / NES_FPS for a in clears) if clears else None,
    }


def table(rows, level, runs, temperature):
    lines = [f"Level {level}: {runs} attempts per agent at temperature {temperature}, plus one greedy run.", "",
             "| Agent | Greedy run | Clear rate | Mean furthest x | Median clear time |",
             "|---|---|---:|---:|---:|"]
    for name, greedy, s in rows:
        g = "clears" if greedy.cleared else f"dies at x={greedy.furthest}"
        t = f"{s['median_clear_s']:.1f} s" if s["median_clear_s"] is not None else "-"
        lines.append(f"| {name} | {g} | {s['clear_rate']:.0%} | {s['mean_x']:.0f} | {t} |")
    return "\n".join(lines) + "\n"
