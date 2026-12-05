"""Render Stage 4 manuscript figures from the frozen analysis tables."""

import argparse
from collections import Counter

import numpy as np

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_stage4 import load_metrics, measured_value
from empirical_study.scripts.generate_stage2_figures import COLORS, save
from empirical_study.scripts.prepare_stage4 import MANIFEST, RESULTS, SPLIT
from empirical_study.scripts.stage2_common import read_csv
from empirical_study.scripts.stage4_plan import MATRIX
from empirical_study.scripts.run_stage4 import result_path
from src.dataset import load_mri

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = rq.STUDY_ROOT / "figures" / "stage4"
SITE = {"HH": "#369894", "Guys": "#50799e", "IOP": "#dc974c"}
COHORT = {"original": ("Original", "#556d83"), "new": ("New", "#008573"),
          "combined": ("Combined", "#9c633b")}
LABELS = {
    "r2_adapted_frozen": "Adapted − Frozen",
    "r2_adapted_scratch": "Adapted − Scratch",
    "scale_interaction": "Adaptation × scale",
    "haar_l1": "Haar − L1",
    "fourier_l1": "Fourier − L1",
    "no_gap_matched_legacy": "No Gap · Matched − Legacy",
    "with_gap_matched_legacy": "With Gap · Matched − Legacy",
    "gap_interaction": "Matching × gap",
    "no_gap_wdsr_edsr": "No Gap · WDSR − EDSR",
    "with_gap_wdsr_edsr": "With Gap · WDSR − EDSR",
}


def finish(fig, name, partial, root=ROOT):
    if partial:
        fig.text(0.99, 0.005, "Partial analysis", ha="right", fontsize=8, color="#885335")
    save(fig, name, root / "partial" if partial else root)


def site_legend(ax):
    handles = [Line2D([], [], color=color, marker="o", markersize=3, label=site)
               for site, color in SITE.items()]
    ax.legend(handles=handles, frameon=False, loc="best", fontsize=7)


def cohort_figure(partial):
    data = read_csv(MANIFEST)
    groups = ("original", "new", "development", "source")
    counts = Counter((r["cohort"], r["center"]) for r in data)
    fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
    offset = np.zeros(len(groups))
    for site, color in SITE.items():
        values = [counts[g, site] for g in groups]
        ax.barh(range(len(groups)), values, left=offset, label=site, color=color)
        for index, value in enumerate(values):
            if value:
                ax.text(offset[index] + value / 2, index, str(value), ha="center", va="center", color="white")
        offset += values
    ax.set(yticks=range(len(groups)), yticklabels=["Original test", "New validation", "Development", "Source"],
           xlabel="Participants", title="Disjoint IXI-T1 cohorts")
    ax.invert_yaxis()
    ax.legend(frameon=False, ncols=3, loc="lower right")
    finish(fig, "fig01_cohort", partial)


def intervals(ax, rows, *, title=None):
    for index, row in enumerate(rows):
        if not int(row["n"]):
            continue
        mean, lo, hi = (float(row[k]) for k in ("mean", "mean_ci_low", "mean_ci_high"))
        name = row.get("cohort", "new")
        ax.plot([lo, hi], [index, index], color=COHORT[name][1], lw=1.5)
        ax.plot(mean, index, "D", color=COHORT[name][1], ms=4)
    ax.axvline(0, ls="--", lw=0.8, color="#8997a6")
    ax.grid(axis="x", alpha=0.22)
    if title:
        ax.set_title(title)
    ax.invert_yaxis()


def forest(rows, partial):
    primary = [r for r in rows if r["primary"] == "True" and r["cohort"] in COHORT]
    by = {(r["cohort"], r["contrast"]): r for r in primary}
    order = [(r["question"], r["contrast"]) for r in primary if r["cohort"] == "original"]
    fig, axes = plt.subplots(1, 3, sharex=True, figsize=(11, 5.5), layout="constrained")
    for ax, (cohort, (label, _)) in zip(axes, COHORT.items()):
        selected = [by[cohort, contrast] for _, contrast in order]
        intervals(ax, selected, title=label)
        labels = [f"{q} · {LABELS.get(c, c)}" for q, c in order]
        ax.set(yticks=range(len(order)), yticklabels=labels if cohort == "original" else [])
        ax.set_ylim(len(order) - 0.5, -0.5)
        for index, row in enumerate(selected):
            ax.text(0.99, index - 0.15, f"n={row['n']}", transform=ax.get_yaxis_transform(),
                    ha="right", fontsize=7, color="#647080")
    fig.supxlabel("Mean paired PSNR difference (dB), 95% participant bootstrap CI")
    finish(fig, "fig02_primary_effects", partial)


def learning(main, partial):
    aliases = sorted({k[0] for k, row in main.items() if row["cohort"] == "new"})
    methods = ("sinc", "frozen", "scratch", "adapted")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for alias in aliases:
        scores = [main.get((alias, "r2", method), {}).get("psnr", np.nan) for method in methods]
        axes[0].plot(range(4), scores, "o-", color="#697c8c", alpha=.28, ms=3)
        values = [main.get((alias, cell, method), {}).get("psnr", np.nan)
                  for cell in ("r2", "r4") for method in ("adapted", "frozen")]
        axes[1].plot([2, 4], [values[0] - values[1], values[2] - values[3]], "o-",
                     color=SITE[next(row["center"] for key, row in main.items() if key[0] == alias)],
                     alpha=.5, ms=3)
    axes[0].set(xticks=range(4), xticklabels=[m.capitalize() for m in methods], ylabel="PSNR (dB)", title="r = 2")
    axes[1].set(xticks=[2, 4], xlabel="Additional simulated degradation factor",
                ylabel="Adapted − Frozen PSNR (dB)", title="Change in adaptation benefit")
    axes[1].axhline(0, ls="--", color="#798995", lw=.8)
    site_legend(axes[1])
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
    finish(fig, "fig03_learning_and_scale", partial)


def losses_and_acquisition(rows, partial):
    metrics = {"psnr": "PSNR (dB)", "ssim": "SSIM", "hfen": "HFEN", "hf_complex_error": "Complex error"}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    for ax, (metric, title) in zip(axes, metrics.items()):
        selected = [r for r in rows if r["cohort"] == "new" and r["metric"] == metric
                    and r["question"] in ("RQ3", "RQ4") and r["contrast"] in LABELS]
        intervals(ax, selected, title=title)
        ax.set(yticks=range(len(selected)),
               yticklabels=[LABELS[r["contrast"]] if ax is axes[0] else "" for r in selected])
        ax.set_ylim(len(selected) - .5, -.5)
    fig.supxlabel("Mean raw paired difference and 95% CI")
    finish(fig, "fig04_frequency_and_acquisition", partial)


def efficiency(main, partial):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.65), layout="constrained")
    metrics = (("psnr", "PSNR gain (dB)"), ("target_training_time", "Fit wall time (s)"),
               ("training_peak_gpu_memory", "Peak allocated (MiB)"))
    for idx, (metric, label) in enumerate(metrics):
        ax = axes[idx]
        for cell_index, cell in enumerate(("no_gap", "with_gap")):
            pairs = [(row, main[other]) for key, row in main.items()
                     if key[1:] == (cell, "matched") and row["cohort"] == "new"
                     and (other := (key[0], cell, "wdsr")) in main]
            for first, second in pairs:
                v1, v2 = measured_value(first, metric), measured_value(second, metric)
                if v1 == "" or v2 == "":
                    continue
                if metric == "psnr":
                    v1, v2 = 0, v2 - v1
                ax.plot([cell_index * 3, cell_index * 3 + 1], [v1, v2], "o-",
                        color=SITE[first["center"]], alpha=.4, ms=3)
        ax.set(xticks=[0, 1, 3, 4], xticklabels=["EDSR", "WDSR"] * 2, ylabel=label)
        for center, caption in ((.5, "No Gap"), (3.5, "With Gap")):
            ax.text(center, 1.015, caption, transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
        ax.grid(axis="y", alpha=.23)
    site_legend(axes[0])
    finish(fig, "fig05_accuracy_and_efficiency", partial)


def source_plot(rows, spread, partial):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.5), layout="constrained")
    selected = [r for r in rows if r["metric"] == "psnr" and r["contrast"] == "adapted_frozen"
                and r["source"] in ("A", "B", "C")]
    intervals(axes[0], selected)
    axes[0].set(yticks=range(len(selected)), yticklabels=[f"Source {r['source']} (n={r['n']})" for r in selected],
                xlabel="Adapted − Frozen PSNR (dB)")
    for r in spread:
        if r["metric"] == "psnr":
            axes[1].plot([0, 1], [float(r["frozen_range"]), float(r["adapted_range"])], "o-",
                         color=COLORS["adapted"], alpha=.45, ms=3)
    axes[1].set(xticks=[0, 1], xticklabels=["Frozen", "Adapted"], ylabel="Within-target source range (dB)")
    finish(fig, "fig06_source_sensitivity", partial)


def cases(main, partial):
    aliases = sorted({k[0] for k, row in main.items() if row["cohort"] == "new"})
    available = [(main[a, "with_gap", "matched"]["psnr"] - main[a, "with_gap", "legacy"]["psnr"], a)
                 for a in aliases if all((a, "with_gap", m) in main for m in ("legacy", "matched", "sinc"))]
    if len(available) < 2:
        return
    available.sort()
    selected = [
        ("Median matching effect", available[len(available) // 2], "Matched − Legacy"),
        ("Lowest matching effect", available[0], "Matched − Legacy"),
    ]
    existing = {entry[1][1] for entry in selected}
    failures = sorted((main[alias, "with_gap", "legacy"]["psnr"] - main[alias, "with_gap", "sinc"]["psnr"], alias)
                      for _, alias in available if alias not in existing)
    if failures and failures[0][0] < 0:
        selected.append(("Legacy failure", failures[0], "Legacy − Sinc"))
    private = rq.read_json(SPLIT)["subjects"]
    matrix = {(r["subject_id"], r["method"]): r for r in read_csv(MATRIX)
              if r["cell"] == "with_gap" and r["cohort"] == "new"}
    fig, axes = plt.subplots(2 * len(selected), 4, figsize=(9, 4.05 * len(selected)), layout="constrained",
                             gridspec_kw={"height_ratios": [1, .72] * len(selected)})
    for case, (tag, (gain, alias), contrast) in enumerate(selected):
        ref = load_mri(rq.hr_path_for(private[alias]), canonical=True).data
        z = ref.shape[2] // 2
        reference = ref[:, :, z]
        vmax = np.percentile(reference[reference > 0], 99)
        methods = ("sinc", "legacy", "matched")
        output = [(method, load_mri(rq.project_path(
            rq.read_json(result_path(matrix[alias, method]))["metrics"]["reconstruction_path"]),
            canonical=True).data[:, :, z]) for method in methods]
        for col, (label, image) in enumerate([("HR", reference), *output]):
            ax, err = axes[2 * case, col], axes[2 * case + 1, col]
            ax.imshow(image.T, cmap="gray", origin="lower", vmin=0, vmax=vmax)
            ax.set_title(label.capitalize())
            err.imshow((image - reference).T, cmap="RdBu_r", origin="lower", vmin=-0.15 * vmax, vmax=0.15 * vmax)
            for panel in (ax, err):
                panel.set_xticks([])
                panel.set_yticks([])
                for edge in panel.spines.values():
                    edge.set_visible(False)
        axes[2 * case, 0].set_ylabel(f"{tag} · {alias}\n{contrast}\n{gain:+.3f} dB", fontsize=8)
        axes[2 * case + 1, 0].set_ylabel("Signed error", fontsize=9)
    fig.suptitle("With Gap · Central axial reconstructions")
    finish(fig, "fig07_with_gap_cases", partial, ROOT / "qualitative")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    opts = parser.parse_args()
    partial = opts.partial
    suffix = "_partial" if partial else ""
    comparisons = read_csv(RESULTS / f"stage4_paired_statistics{suffix}.csv")
    sources = read_csv(RESULTS / f"stage4_source_statistics{suffix}.csv")
    spread_path = RESULTS / f"stage4_source_ranges{suffix}.csv"
    main_rows, _ = load_metrics()
    cohort_figure(partial)
    forest(comparisons, partial)
    losses_and_acquisition(comparisons, partial)
    if any(r["cohort"] == "new" for r in main_rows.values()):
        learning(main_rows, partial)
        efficiency(main_rows, partial)
        cases(main_rows, partial)
    if spread_path.exists():
        source_plot(sources, read_csv(spread_path), partial)


if __name__ == "__main__":
    main()
