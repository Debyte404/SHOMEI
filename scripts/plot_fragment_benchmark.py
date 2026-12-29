"""Plot baseline registration failure against retained pair coverage."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SERIES = {
    "clique": ("Disjoint cliques", "#00695c", "-", "o"),
    "pair": ("Disjoint pairs", "#2568a5", "--", "s"),
    "confidence": ("Descriptor margin", "#bc4b00", ":", "D"),
    "mutual": ("Mutual neighbors", "#794b84", "-.", "^"),
    "collision": ("Target collisions", "#53575d", "--", "x"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.report.read_text(encoding="utf-8"))["summary"]
    benchmarks = [name for name in ("3DMatch", "3DLoMatch") if name in summary]

    fig, axes = plt.subplots(1, len(benchmarks), figsize=(9, 3.9), squeeze=False)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.83, bottom=0.30, wspace=0.27)
    for benchmark, ax in zip(benchmarks, axes[0]):
        group = summary[benchmark]
        for score, (label, color, style, marker) in SERIES.items():
            curve = group["baseline_failure_ranking"][score]["pose_failure_rate_at_coverage"]
            coverage = sorted(curve, key=float)
            ax.plot([100 * float(c) for c in coverage], [100 * curve[c] for c in coverage],
                    color=color, linestyle=style, marker=marker, label=label, linewidth=1.7, markersize=5)
        ax.set_title(f"{benchmark}  |  {group['pair_count']:,} pairs", loc="left", fontsize=11)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlabel("Pairs retained (%)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].set_ylabel("Pose failure among retained pairs (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Predicting FCGF + RANSAC failure with confidence and geometry", fontsize=13)
    fig.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
