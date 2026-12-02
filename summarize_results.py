"""Collect results.json files into a mean ± SD table and an accuracy-vs-signal chart.

Usage:
  python summarize_results.py results_seeds_rnn results_seeds_cnn [more result folders]
Writes summary.md (tables) and accuracy_vs_signal.png in the current folder.

Runs of the same model with different seeds (names ending _seedN) are grouped.
RNN models give a full accuracy-vs-signal curve from one model; each CNN is one
point at its window length.
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np


def load(folders):
    runs = defaultdict(list)       # model group -> list of result dicts
    for d in folders:
        path = os.path.join(d, "results.json")
        if not os.path.exists(path):
            print(f"skip {d}: no results.json")
            continue
        with open(path) as f:
            res = json.load(f)
        for name, r in res["models"].items():
            runs[re.sub(r"_seed\d+$", "", name)].append(r)
    return runs


def ms(vals, pct=True):
    v = np.array(vals, dtype=float) * (100 if pct else 1)
    d = 1 if pct else 2
    if len(v) == 1:
        return f"{v[0]:.{d}f}"
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def main(folders):
    runs = load(folders)
    if not runs:
        sys.exit("No results found. Check the folder names with:  ls -d results_*")
    rnn ={k: v for k, v in runs.items() if "acc_vs_signal" in v[0]}
    cnn = {k: v for k, v in runs.items() if "window_s" in v[0]}
    lines = ["# Results summary", "",
             "Values are mean ± SD over seeds (single value = one run). Accuracy in %.", ""]

    budgets = ["0.3", "0.5", "0.75", "1.0"]
    lines += ["## Accuracy vs signal used", "",
              "| Model | Params | Runs | " + " | ".join(f"{b} s" for b in budgets) +
              " | Precision @0.75 s | Recall @0.75 s |",
              "|---" * (5 + len(budgets)) + "|"]
    for name, rs in sorted(rnn.items()):
        cells = [ms([r["acc_vs_signal"][b] for r in rs]) for b in budgets]
        lines.append(f"| {name.upper()} | {rs[0]['params']:,} | {len(rs)} | " + " | ".join(cells) +
                     f" | {ms([r['precision'] for r in rs])} | {ms([r['recall'] for r in rs])} |")
    for name, rs in sorted(cnn.items(), key=lambda kv: kv[1][0]["window_s"]):
        w = rs[0]["window_s"]
        cells = [ms([r["acc"] for r in rs]) if abs(float(b) - w) < 1e-9 else "-" for b in budgets]
        lines.append(f"| {name.upper()} | {rs[0]['params']:,} | {len(rs)} | " + " | ".join(cells) +
                     f" | {ms([r['precision'] for r in rs])} | {ms([r['recall'] for r in rs])} |")

    lines += ["", "## Early exit (RNN models)", "",
              "| Model | Threshold | Accuracy | Mean signal used (s) |", "|---|---|---|---|"]
    for name, rs in sorted(rnn.items()):
        for thr in rs[0]["early_exit"]:
            lines.append(f"| {name.upper()} | {thr} | {ms([r['early_exit'][thr]['acc'] for r in rs])} | "
                         f"{ms([r['early_exit'][thr]['mean_signal_s'] for r in rs], pct=False)} |")
    lines += ["", "Note: the first 0.3 s of each read (adapter region) is skipped before the "
              "model starts, for all models; add it for total decision time."]
    with open("summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(pip install matplotlib for the chart)")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, rs in sorted(rnn.items()):
        xs = [float(b) for b in rs[0]["acc_vs_signal"]]
        ys = np.array([[r["acc_vs_signal"][b] * 100 for b in rs[0]["acc_vs_signal"]] for r in rs])
        ax.plot(xs, ys.mean(0), marker="o", ms=4, label=f"{name.upper()} (one model)")
        if len(rs) > 1:
            ax.fill_between(xs, ys.mean(0) - ys.std(0, ddof=1), ys.mean(0) + ys.std(0, ddof=1), alpha=0.2)
    if cnn:
        pts = sorted((rs[0]["window_s"], [r["acc"] * 100 for r in rs]) for rs in cnn.values())
        ax.errorbar([p[0] for p in pts], [np.mean(p[1]) for p in pts],
                    yerr=[np.std(p[1], ddof=1) if len(p[1]) > 1 else 0 for p in pts],
                    fmt="s--", color="black", capsize=3, label="CNN (one model per window)")
    ax.set_xlabel("Signal used (s, after 0.3 s trim)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Target vs rest, unseen flow cell")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("accuracy_vs_signal.png", dpi=200)
    print("\nsaved summary.md and accuracy_vs_signal.png")


if __name__ == "__main__":
    main(sys.argv[1:] or ["results_seeds_rnn", "results_seeds_cnn"])
