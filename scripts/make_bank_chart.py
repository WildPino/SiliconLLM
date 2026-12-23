"""Bank size against recall and CPU speed, for the README.

Numbers are copied from the result write-ups on branch research/sparse-capacity:
- recall: docs/research/SPARSE_CAPACITY/F4_BEYOND_VRAM_RESULT.md, table "K, the phone book", column K16384
  (exact 8-digit recall on 4,096 of the 16,384 phone-book entries);
- speed: docs/research/SPARSE_CAPACITY/F5_ENGINE_RESULT.md, section 2, tok/s at 1 thread (median of 5 runs,
  4,096 validation tokens one at a time, Ryzen 5 3600X).

Usage: python make_bank_chart.py OUT.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BANKS = ["2k experts\n101M params", "8k experts\n403M params", "32k experts\n1.61B params"]
RECALL_PCT = [0.6, 5.4, 16.0]  # F4, K16384: 0.006, 0.054, 0.160
TOKS_1T = [66.7, 66.3, 65.7]  # F5, tok/s at 1 thread

SERIES = "#257de0"  # one series per panel; validated on white (dataviz reference slot 1)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def rounded_bar(ax, x, h, width, ymax):
    """Bar with a rounded top and a square base: a square bar plus a rounded cap."""
    r_y = ymax * 0.012
    ax.bar(x, max(h - r_y, 0), width=width, color=SERIES, zorder=3)
    if h > 0:
        cap = FancyBboxPatch(
            (x - width / 2, max(h - 2 * r_y, 0)), width, min(2 * r_y, h),
            boxstyle=f"round,pad=0,rounding_size={width * 0.18}",
            mutation_aspect=ymax / 3.0 * 0.06, color=SERIES, zorder=3, linewidth=0,
        )
        ax.add_patch(cap)


def panel(ax, values, ymax, step, title, fmt):
    xs = range(len(values))
    for x, v in zip(xs, values):
        rounded_bar(ax, x, v, 0.32, ymax)
        ax.text(x, v + ymax * 0.025, fmt(v), ha="center", va="bottom", fontsize=11, color=TEXT)
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, step))
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(BANKS, fontsize=9.5, color=TEXT_2)
    ax.set_title(title, fontsize=12, color=TEXT, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")


def main(out):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.1), dpi=160)
    fig.patch.set_facecolor("white")
    panel(a, RECALL_PCT, 20, 5, "Phone-book recall, exact match (%)", lambda v: f"{v:.1f}%")
    panel(b, TOKS_1T, 80, 20, "CPU speed, tokens/s (1 thread)", lambda v: f"{v:.1f}")
    fig.text(
        0.012, 0.015,
        "Same 4.6M-parameter core and 240M training tokens in all three. Recall: 16,384 made-up entries, each seen "
        "10-14 times in training.\nSpeed: C engine on a Ryzen 5 3600X. Sources: F4_BEYOND_VRAM_RESULT.md, "
        "F5_ENGINE_RESULT.md (branch research/sparse-capacity).",
        fontsize=8.2, color=TEXT_2, ha="left", va="bottom",
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.215, wspace=0.18)
    fig.savefig(out, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
