"""Render the scene comparison in the README from verified trial records."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .verify_paired_results import DEFAULT_FOLDERS, SCENE_PAIRS, checked_passes


SCENES = {
    "sun3d-home_at-home_at_scan1_2013_jan_1": "Home AT",
    "sun3d-home_md-home_md_scan9_2012_sep_30": "Home MD",
    "sun3d-hotel_uc-scan3": "Hotel UC",
    "sun3d-hotel_umd-maryland_hotel1": "Hotel UMD 1",
    "sun3d-hotel_umd-maryland_hotel3": "Hotel UMD 3",
    "sun3d-mit_76_studyroom-76-1studyroom2": "MIT study room",
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika": "MIT lab",
}


def main():
    passes, _ = checked_passes(DEFAULT_FOLDERS)
    methods = ("mutual", "native_shortlist_refit_large")
    rates = {}
    for scene, count in SCENE_PAIRS.items():
        rates[scene] = [
            sum(row[0] for batch in passes for key, row in batch[method].items() if key[0] == scene)
            / (count * 6) for method in methods
        ]
    order = sorted(rates, key=lambda s: rates[s][1] - rates[s][0])
    ink, grey, teal = "#142939", "#536880", "#00776A"
    fig, ax = plt.subplots(figsize=(10, 4.55), facecolor="white")
    fig.subplots_adjust(left=0.22, right=0.86, top=0.74, bottom=0.12)
    fig.text(0.04, 0.885, "On-time pose success by scene", color=ink, size=19, weight="bold")
    fig.text(0.04, 0.81, "3DLoMatch    /    1,256 pairs    /    2.9 ms verification budget", color=grey, size=11)
    for i, scene in enumerate(order):
        left, right = rates[scene]
        ax.plot([left, right], [i, i], lw=3, color="#9BCFC8", solid_capstyle="round")
        for rate, color, name in zip((left, right), (grey, teal), ("Mutual RANSAC", "Split shortlist")):
            ax.plot(rate, i, "o", color=color, markersize=9, label=name if i == 0 else None)
        ax.text(1.16, i, f"+{100*(right-left):.1f} pp", transform=ax.get_yaxis_transform(),
                color=teal, va="center", ha="right", weight="bold", size=11)
    ax.set_yticks(range(len(order)), labels=[SCENES[s] for s in order], color=ink)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_xlim(0, 0.70)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=9, labelsize=11)
    ax.tick_params(axis="x", colors=grey)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#DFE7EC")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1.16, 1.015), frameon=False,
              ncol=2, handletextpad=0.35, columnspacing=1.0, labelcolor=ink, fontsize=11)
    fig.savefig(Path("docs") / "paired_success.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
