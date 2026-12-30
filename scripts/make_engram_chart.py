"""The bank against an Engram-style table, and the two together, for the README.

Numbers are copied from the result write-ups on branch research/sparse-capacity:
- phone book: docs/research/SPARSE_CAPACITY/F6_ENGRAM_EM1_RESULT.md, section 1, column K2048 (bank 0.923, 2-bit
  table 0.996), and F6_MIXED_RESULT.md (the two together, 0.984); exact 8-digit recall, seed 0;
- definition from the name and rule from examples: F6_MIXED_EM1.md, Result, rows "Recall among use lines (a
  reading), DEMO" and "EX apply", seeds 0 and 1, at the precision of results/sparse_capacity/f6m_stage2_seeds.json;
- strongest control of the rule: F6_CORES_RESULT.md, line 39 (exclusion with parity, 0.023).

Usage: python make_engram_chart.py OUT.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ARMS = ["Bank", "2-bit table", "Bank + table"]
COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, validated all-pairs on white (dataviz reference)
PHONE = [(92.3,), (99.6,), (98.4,)]  # K2048, seed 0
DEF_USE = [(93.36, 93.36), (18.36, 22.27), (92.19, 93.75)]  # recall among use lines, DEMO, seeds 0 and 1
RULE = [(16.11, 16.02), (7.32, 9.96), (0.20, 0.20)]  # EX apply on never-seen digits, seeds 0 and 1
CONTROL = 2.3  # strongest control of EX

TEXT = "#191919"
DOT = "#191919"  # the seed dots: neutral, so they read the same on a bar and off it
TEXT_2 = "#666666"
GRID = "#e6e6e6"
WIDTH = 0.24


def rounded_bar(ax, x, h, color, ymax):
    """Bar with a rounded top and a square base: a square bar plus a rounded cap."""
    r_y = ymax * 0.012
    ax.bar(x, max(h - r_y, 0), width=WIDTH, color=color, zorder=3)
    if h > 0:
        cap = FancyBboxPatch(
            (x - WIDTH / 2, max(h - 2 * r_y, 0)), WIDTH, min(2 * r_y, h),
            boxstyle=f"round,pad=0,rounding_size={WIDTH * 0.18}",
            mutation_aspect=ymax / 3.0 * 0.06, color=color, zorder=3, linewidth=0,
        )
        ax.add_patch(cap)


def fmt(v):
    return f"{v:.1f}%" if v < 10 else f"{v:.0f}%"


def panel(ax, values, ymax, step, title, label_fmt=fmt):
    top_axis = ymax * 1.12  # room for the value labels under the title
    for x, (seeds, color) in enumerate(zip(values, COLORS)):
        mean = sum(seeds) / len(seeds)
        rounded_bar(ax, x, mean, color, ymax)
        if len(seeds) > 1:  # one dot per seed: seed 0 on the left, seed 1 on the right
            for dx, v in zip((-0.055, 0.055), seeds):
                ax.plot(x + dx, v, "o", ms=6, color=DOT, mec="white", mew=1.5, zorder=4, clip_on=False)
        top = max(mean, *seeds)
        ax.text(x, top + ymax * 0.03, label_fmt(mean), ha="center", va="bottom", fontsize=11, color=TEXT)
    ax.set_ylim(0, top_axis)
    ax.set_yticks(range(0, ymax + 1, step))
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(ARMS, fontsize=10, color=TEXT_2)
    ax.set_title(title, fontsize=11.5, color=TEXT, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")


def main(out):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.5, 4.5), dpi=160)
    fig.patch.set_facecolor("white")
    panel(a, PHONE, 100, 25, "Phone book, 2,048 entries:\nexact recall (%)", lambda v: f"{v:.1f}%")
    panel(b, DEF_USE, 100, 25, "Definition written back from its name,\namid code that uses it (%)")
    panel(c, RULE, 20, 5, "Rule learned from examples,\non digits never seen there (%)")
    c.axhline(CONTROL, color=TEXT_2, linewidth=1.1, dashes=(4.5, 3), zorder=3.5)
    c.text(2.58, CONTROL + 0.35, f"strongest control {CONTROL}%", ha="right", va="bottom", fontsize=8.5, color=TEXT_2)
    fig.text(
        0.012, 0.015,
        "Same core (D256) and 240M tokens of Python in all three; the table at 2 bits like the bank. Bars: the mean of "
        "two seeds, dots: seed 0 (left) and seed 1 (right);\nthe phone book has one seed. Sources: F6_ENGRAM_EM1_RESULT.md, "
        "F6_MIXED_RESULT.md, F6_MIXED_EM1.md, F6_CORES_RESULT.md (branch research/sparse-capacity).",
        fontsize=8.2, color=TEXT_2, ha="left", va="bottom",
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.85, bottom=0.2, wspace=0.2)
    fig.savefig(out, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
