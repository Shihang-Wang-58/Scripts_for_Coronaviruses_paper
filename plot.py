"""Render a review figure from the archived tables, without model inference."""
from collections import defaultdict
from pathlib import Path
import argparse
from math import log10

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from review import ROOT, EVAL, read, check_clusters, check_panel, check_split


def plot_profiles(output):
    names = {"CCoV": "CCoV-HuPn-2018", "Jingmen": "Jingmen CoV",
             "Longquan": "Longquan CoV", "Wenzhou": "Wenzhou CoV"}
    labels = {"SWDO407": "SWD0407", "WU04": "WU-04"}
    rows = read(EVAL / "paper.csv")
    fig, panels = plt.subplots(2, 2, figsize=(11, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.975, top=.835, bottom=.205, wspace=.12, hspace=.39)
    for ax, (target, name) in zip(panels.flat, names.items(), strict=True):
        subset = [r for r in rows if r["target"] == target]
        x = list(range(len(subset)))
        for key, label, color, marker in [("observed_nM", "Reference", "#275d97", "o"),
                                          ("GEM-DTA_nM", "GEM-DTA", "#c0552d", "s")]:
            y = [-log10(float(r[key])) for r in subset]
            ax.plot(x, y, color=color, marker=marker, ms=5, lw=1.4, label=label)
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", pad=9)
        ax.set_ylim(-5.5, -1.35)
        ax.grid(axis="y", color="#dfebef")
        ax.set_xticks(x, [labels.get(r["compound"], r["compound"]).capitalize()
                          if r["compound"] not in labels else labels[r["compound"]] for r in subset],
                      rotation=27, ha="right", fontsize=9)
    fig.text(.08, .943, "Affinity scores across the test panel", fontsize=16, weight="bold")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="upper right", ncols=2,
               bbox_to_anchor=(.974, .985), frameon=False)
    fig.text(.023, .52, "−log₁₀(IC₅₀ in nM)", rotation=90, va="center", fontsize=11)
    fig.text(.08, .028, "WU-04 for Jingmen and Longquan uses the archived numeric scores. Table S1 reports both as >100 µM.",
             fontsize=9, color="#526879")
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work/overview.png")
    parser.add_argument("--profiles", type=Path, default=ROOT / "work/profiles.png")
    args = parser.parse_args()
    rows = read(ROOT / "02_clustering/clusters.csv")
    check_clusters(rows)
    scores = check_panel(read(EVAL / "paper.csv"), read(EVAL / "deployment.csv"), check_split())
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["cluster"])].append((float(r["tsne1"]), float(r["tsne2"])))
    navy, grey, teal = "#132b40", "#526879", "#007d73"
    palette = ["#cf5d38", "#b44974", "#007b69", "#265a9a", "#aa7941", "#6294c6",
               "#7450a4", "#74a639", "#0c6176", "#57ae9f", "#354458", "#b795c6",
               "#df8951", "#a53637"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": navy,
                         "axes.labelcolor": grey, "xtick.color": grey, "ytick.color": grey,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bdcbd4", "axes.axisbelow": True})
    fig, (ax, bar) = plt.subplots(ncols=2, figsize=(12, 4.75), gridspec_kw={"width_ratios": [1.17, 1]})
    fig.subplots_adjust(left=.065, right=.975, bottom=.16, top=.79, wspace=.59)
    for x, title, subtitle in [
        (.065, "Mpro sequence clusters", "205 representatives   /   14 K-means clusters"),
        (bar.get_position().x0, "Affinity prediction", "4 targets   /   7 compounds   /   28 pairs"),
    ]:
        fig.text(x, .91, title, fontsize=15, fontweight="bold")
        fig.text(x, .849, subtitle, fontsize=10.5, color=grey)
    for k, points in sorted(groups.items()):
        x, y = zip(*points)
        ax.scatter(x, y, label=str(k), color=palette[k], s=29, linewidths=.35, edgecolors="white", alpha=.94)
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.margins(x=.08, y=.08)
    ax.legend(title="Cluster ID", loc="center left", bbox_to_anchor=(1.02, .5), ncols=2, frameon=False,
              columnspacing=.7, handlelength=.8, handletextpad=.45, labelspacing=.73, markerscale=1.28,
              fontsize=9.5, title_fontsize=9.5)
    entries = [(name, r) for src, name, _, _, r in scores if src == "paper"]
    for i, (name, value) in enumerate(entries):
        bar.barh(i, value, color=teal if i == 0 else "#6384a4", height=.53)
        bar.text(value + .026, i, f"{value:.3f}", va="center", fontsize=10, weight="bold" if not i else "normal")
    bar.set_yticks(range(len(entries)), [name for name, _ in entries])
    bar.set(xlim=(0, 1.11), ylim=(len(entries) - .5, -.5), xlabel="Pearson r against measured IC50 (nM)")
    bar.xaxis.set_major_locator(MultipleLocator(.2))
    bar.grid(axis="x", linewidth=.8, color="#e4edf0")
    bar.tick_params(axis="y", length=0, pad=7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)
    args.profiles.parent.mkdir(parents=True, exist_ok=True)
    plot_profiles(args.profiles)


if __name__ == "__main__":
    main()
