"""Draw pair quality, pair completeness, F1* and final F1 against the fraction of comparisons.

Reads the CSV files written by run_experiments.py (one per representation) and draws the four measures in a
2 x 2 figure, one line per CSV file.

Example:
    python run_experiments.py --representation ours  --out results/ours.csv
    python run_experiments.py --representation msmp  --out results/msmp.csv
    python run_experiments.py --representation msmp+ --out results/msmp_plus.csv
    python plot_curves.py
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")                    # write files only, no window
import matplotlib.pyplot as plt

DEFAULT_INPUTS = ["Ours=results/ours.csv",
                  "MSMP representation=results/msmp.csv",
                  "MSMP+ representation=results/msmp_plus.csv"]
# colour, marker and line style per line, so the lines can be told apart without colour (print, colour blindness)
STYLES = [("#257de0", "o", "-"), ("#f47230", "s", "--"), ("#00b894", "^", ":"), ("#f2a600", "D", "-.")]
PANELS = [("PQ", "Pair quality"), ("PC", "Pair completeness"), ("F1star", "F1*"), ("F1", "F1 (final)")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS,
                   help="label=path pairs, one per line in the plots (at most 4)")
    p.add_argument("--count", default="lsh", choices=["lsh", "scored"],
                   help="lsh: comparisons = all LSH candidate pairs; scored: only pairs left after the filters")
    p.add_argument("--xscale", default="log", choices=["log", "linear"])
    p.add_argument("--out", default="figures/curves", help="output path without extension (.pdf and .png written)")
    return p.parse_args()


def read_rows(path):
    with open(path, newline="") as f:
        rows = [{k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]  # t_target can be empty
    return rows


def main():
    args = parse_args()
    if len(args.inputs) > len(STYLES):
        raise SystemExit(f"at most {len(STYLES)} inputs")
    suffix = "" if args.count == "lsh" else "_scored"       # column names in the CSV, e.g. PC or PC_scored
    x_column = "frac_lsh" if args.count == "lsh" else "frac_scored"

    fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.9), sharex=True)   # inches; LNCS text width is 12.2 cm
    for (label, path), (colour, marker, dash) in zip((s.split("=", 1) for s in args.inputs), STYLES):
        rows = sorted(read_rows(path), key=lambda row: row[x_column])
        x = [row[x_column] for row in rows]
        for ax, (metric, _) in zip(axes.flat, PANELS):
            column = metric if metric == "F1" else metric + suffix      # final F1 has a single version
            ax.plot(x, [row[column] for row in rows], color=colour, marker=marker, linestyle=dash,
                    linewidth=1.2, markersize=3.5, label=label)

    for ax, (_, title) in zip(axes.flat, PANELS):
        ax.set_title(title, fontsize=9)
        ax.set_xscale(args.xscale)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#e6e6e6", linewidth=0.6)
        ax.tick_params(labelsize=7, colors="#444444")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#999999")
    what = "all LSH candidates" if args.count == "lsh" else "pairs left after the filters"
    for ax in axes[1]:
        ax.set_xlabel(f"Fraction of comparisons\n({what})", fontsize=7)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels) if len(labels) <= 3 else 2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if len(labels) <= 3 else 0.89))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300)
    print(f"saved {args.out}.pdf and {args.out}.png")


if __name__ == "__main__":
    main()
