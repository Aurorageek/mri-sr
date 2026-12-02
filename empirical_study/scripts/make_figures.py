"""Generate the seven RQ1 paper figures from the completed test results."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.ndimage import gaussian_filter

from src.dataset import load_mri
from empirical_study.scripts.eval_rq1 import LABELS, METHODS, table_path
from empirical_study.scripts.rq1_common import STUDY_ROOT, hr_path_for, project_path

FIGURES = STUDY_ROOT / "figures"
COLORS = dict(zip(METHODS, ("#59697a", "#33658a", "#00796b", "#b85e28")))
METRIC_LABELS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "hfen": "HFEN"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def short_id(subject):
    return subject.split("-", 1)[0]


def strategy_figure():
    fig, ax = plt.subplots(figsize=(10.0, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, width, text, color, text_color="white"):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, 0.57, boxstyle="round,pad=0.06,rounding_size=0.09",
            linewidth=0, facecolor=color,
        ))
        ax.text(x + width / 2, y + 0.285, text, ha="center", va="center",
                color=text_color, fontsize=9)

    def arrow(x, y, to_x, to_y):
        ax.annotate("", (to_x, to_y), xytext=(x, y),
                    arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#657583"})

    navy = "#33465b"
    soft = "#e8eff4"
    ax.text(0.15, 4.67, "Shared source model", color=navy, weight="bold")
    box(0.15, 3.92, 2.12, "Source MRI (LR)", navy)
    box(2.85, 3.92, 2.15, "Sinc interpolation", soft, navy)
    box(5.58, 3.92, 2.60, "Source self-supervised fit", soft, navy)
    box(8.75, 3.92, 1.02, r"$\theta_A$", navy)
    for start, end in ((2.32, 2.76), (5.05, 5.49), (8.23, 8.66)):
        arrow(start, 4.205, end, 4.205)
    ax.text(0.15, 3.35, "Each target MRI (LR)", color=navy, weight="bold")
    ax.text(4.02, 3.35, "Initialization", color=navy, ha="center", weight="bold")
    ax.text(6.38, 3.35, "Target fitting", color=navy, ha="center", weight="bold")
    ax.text(8.92, 3.35, "Reconstruction", color=navy, ha="center", weight="bold")
    box(0.15, 1.50, 2.02, "Sinc interpolation", navy)
    ax.plot([2.22, 2.54], [1.785, 1.785], color="#657583", lw=1.2)
    ax.plot([2.54, 2.54], [0.565, 2.875], color="#657583", lw=1.2)
    for y, key, initialization, update in (
        (2.59, "sinc", "None", "None"),
        (1.82, "frozen", r"Source $\theta_A$", "None"),
        (1.05, "adapted", r"Source $\theta_A$", "Self-supervised"),
        (0.28, "scratch", "Random", "Self-supervised"),
    ):
        center = y + 0.285
        box(3.04, y, 1.96, initialization, soft, navy)
        box(5.41, y, 1.94, update, soft, navy)
        box(8.10, y, 1.64, LABELS[key], COLORS[key])
        arrow(2.54, center, 2.95, center)
        arrow(5.05, center, 5.32, center)
        arrow(7.40, center, 8.01, center)
    ax.set_title("Four learning strategies", loc="left", weight="bold")
    save(fig, "fig01_four_learning_strategies")


def comparison_figure(by_subject):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
    rng = np.random.default_rng(42)
    x = np.arange(len(METHODS))
    jitters = rng.uniform(-0.07, 0.07, len(by_subject))
    for ax, metric in zip(axes, METRIC_LABELS):
        vals = np.array([[float(subject[method][metric]) for method in METHODS]
                         for subject in by_subject.values()])
        for row, offset in zip(vals, jitters):
            ax.plot(x + offset, row, color="#9ba9b6", alpha=0.55, lw=0.8, zorder=1)
        for index, method in enumerate(METHODS):
            ax.scatter(index + jitters, vals[:, index], color=COLORS[method], s=20, alpha=0.84, zorder=2)
            ax.scatter(index, np.median(vals[:, index]), marker="D", s=39,
                       color=COLORS[method], edgecolor="white", linewidth=0.8, zorder=3)
        ax.set(xticks=x, xticklabels=[LABELS[m] for m in METHODS], ylabel=METRIC_LABELS[metric])
        ax.set_xlim(-0.30, 3.30)
        ax.grid(axis="y", alpha=0.26)
    fig.suptitle("Reconstruction quality across the test cohort", weight="bold")
    save(fig, "fig02_quantitative_comparison")


def adaptation_figure(gains):
    ordered = sorted(gains, key=gains.get)
    values = [gains[s] for s in ordered]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    ax.axvline(0, color="#243948", lw=1)
    ax.barh([short_id(s) for s in ordered], values,
            color=[COLORS["adapted"] if gain >= 0 else "#aa493a" for gain in values], height=0.65)
    max_abs = max(abs(v) for v in values) or 0.01
    for index, value in enumerate(values):
        offset = max_abs * 0.026
        ax.text(value + (offset if value >= 0 else -offset), index, f"{value:+.3f}",
                ha="left" if value >= 0 else "right", va="center", fontsize=8)
    ax.set_xlim(min(0, *values) - max_abs * 0.20, max(0, *values) + max_abs * 0.22)
    ax.set_xlabel("PSNR change, Adapted − Frozen (dB)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("Subject-specific adaptation benefit", loc="left", weight="bold")
    save(fig, "fig03_subject_specific_adaptation")


def read_curves(row):
    log = STUDY_ROOT / "logs" / row["run_id"]
    return read_csv(log / "train.csv"), read_csv(log / "val.csv")


def convergence_figure(subject, values, *, representative=False):
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.3), layout="constrained")
    for method in ("adapted", "scratch"):
        train, val = read_curves(values[method])
        color, label = COLORS[method], LABELS[method]
        x = [int(row["global_step"]) for row in train]
        y = [float(row["train_l1"]) for row in train]
        axes[0].plot(x, y, color=color, alpha=0.25, lw=0.55)
        if len(y) >= 11:
            average = np.ones(11) / 11
            axes[0].plot(x[5:-5], np.convolve(y, average, "valid"), color=color, lw=1.4, label=label)
        else:
            axes[0].plot(x, y, color=color, label=label)
        l1 = [float(row["val_l1"]) for row in val]
        axes[1].plot([int(row["global_step"]) for row in val], l1,
                     "o-", color=color, ms=2.5, lw=1.25)
        axes[2].plot([float(row["wall_time_s"]) for row in val], l1,
                     "o-", color=color, ms=2.5, lw=1.25)
    for ax, xlabel, ylabel in zip(axes, ("Global step", "Global step", "Fit time (s)"),
                                  ("Training L1", "Validation L1", "Validation L1")):
        ax.set(xlabel=xlabel, ylabel=ylabel, yscale="log")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=0.23)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Internal self-supervised convergence · {short_id(subject)}", weight="bold")
    name = "fig04_convergence" if representative else f"convergence/{short_id(subject)}"
    (FIGURES / "convergence").mkdir(parents=True, exist_ok=True)
    save(fig, name)


def axial_case(subject, rows, methods=METHODS):
    hr = load_mri(hr_path_for(subject), canonical=True)
    r_spacing, a_spacing, _ = hr.voxel_spacing
    # Display the central axial plane, with the degraded R axis vertical.
    s = hr.data.shape[2] // 2
    ref = hr.data[:, :, s]
    ims = [ref, *(load_mri(project_path(rows[m]["reconstruction_path"]),
                          canonical=True).data[:, :, s] for m in methods)]
    errors = [np.abs(im - ref) for im in ims[1:]]
    height, width = ref.shape
    # Anatomical ROI is determined by the local HR edge density in the central brain region.
    gradient = np.hypot(*np.gradient(ref, r_spacing, a_spacing))
    edge_density = gaussian_filter(gradient, sigma=7)
    r0, r1 = int(0.34 * height), int(0.66 * height)
    a0, a1 = int(0.30 * width), int(0.70 * width)
    r_in, a_in = np.unravel_index(np.argmax(edge_density[r0:r1, a0:a1]), (r1 - r0, a1 - a0))
    r_center, a_center = r0 + r_in, a0 + a_in
    crop = (slice(r_center - 19, r_center + 19), slice(a_center - 25, a_center + 25))
    return ims, errors, crop, (r_spacing, a_spacing)


def qualitative_figure(subject, rows, name, title, gain):
    ims, errors, (roi_r, roi_a), (r_spacing, a_spacing) = axial_case(subject, rows)
    ref = ims[0]
    height, width = ref.shape
    extent = (0, width * a_spacing, 0, height * r_spacing)
    crop_extent = (roi_a.start * a_spacing, roi_a.stop * a_spacing,
                   roi_r.start * r_spacing, roi_r.stop * r_spacing)
    vmax = np.percentile(ref[ref > 0], 99.5)
    err_max = max(np.percentile(e[roi_r, roi_a], 99) for e in errors)
    fig, grid = plt.subplots(3, 5, figsize=(11.1, 6.1), layout="constrained")
    for index, title_text in enumerate(("HR reference", *(LABELS[m] for m in METHODS))):
        im = ims[index]
        full, crop, err = grid[:, index]
        full.imshow(im, cmap="gray", origin="lower", extent=extent, vmin=0, vmax=vmax)
        full.add_patch(Rectangle(
            (crop_extent[0], crop_extent[2]), crop_extent[1] - crop_extent[0],
            crop_extent[3] - crop_extent[2], fill=False, edgecolor="#f9a950", linewidth=0.9,
        ))
        full.set_title(title_text, fontsize=10)
        crop.imshow(im[roi_r, roi_a], cmap="gray", origin="lower", extent=crop_extent,
                    vmin=0, vmax=vmax)
        if index:
            image = err.imshow(errors[index - 1][roi_r, roi_a], cmap="magma", origin="lower",
                               extent=crop_extent, vmin=0, vmax=err_max)
        for ax in (full, crop, err):
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    grid[2, 0].axis("off")
    for ax, label in zip(grid[:, 0], ("Axial slice", "Shared ROI", "Absolute error")):
        ax.text(-0.06, 0.5, label, transform=ax.transAxes, rotation=90,
                ha="center", va="center", fontsize=9)
    grid[2, 0].text(0.5, 0.50, "Reference\nfor error maps", ha="center", va="center",
                    color="#536475", fontsize=9)
    fig.colorbar(image, ax=grid[2, 1:], fraction=0.025, pad=0.02, label="Absolute error (a.u.)")
    x0 = crop_extent[0] + 2.0
    y0 = crop_extent[2] + 3.0
    grid[1, 0].plot([x0, x0 + 10], [y0, y0], color="white", lw=1.6)
    grid[1, 0].text(x0 + 5, y0 + 1.4, "10 mm", color="white", ha="center", fontsize=6)
    fig.suptitle(f"{title} · {short_id(subject)} · ΔPSNR {gain:+.3f} dB",
                 weight="bold")
    save(fig, name)


def efficiency_figure(by_subject):
    fig, (scatter, bars) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    n = len(by_subject)
    for index, method in enumerate(METHODS):
        rows = [subject[method] for subject in by_subject.values()]

        def mean(key):
            return np.mean([float(row[key]) for row in rows])

        components = (mean("inference_time"), mean("target_training_time"),
                      mean("source_training_time") / n)
        cost = sum(components)
        accuracy = mean("psnr")
        scatter.scatter(cost, accuracy, color=COLORS[method], s=47)
        offsets = {"sinc": (5, -12), "frozen": (5, 7), "adapted": (-4, 8), "scratch": (-4, -15)}
        scatter.annotate(LABELS[method], (cost, accuracy), xytext=offsets[method],
                         textcoords="offset points", ha="right" if index > 1 else "left", fontsize=8)
        left = 0
        for part, color, label in zip(components, ("#506d88", "#69a692", "#d29a61"),
                                      ("Inference", "Target fit", f"Shared source / {n}")):
            bars.barh(index, part, left=left, color=color, height=0.59, label=label if index == 3 else None)
            left += part
    scatter.set(xscale="log", xlabel="Mean compute per target (s, log scale)", ylabel="Mean PSNR (dB)")
    scatter.margins(x=0.17, y=0.28)
    scatter.grid(alpha=0.24)
    bars.set(yticks=range(4), yticklabels=[LABELS[m] for m in METHODS], xlabel="Mean compute per target (s)")
    bars.invert_yaxis()
    bars.legend(frameon=False, fontsize=8, loc="upper right")
    bars.grid(axis="x", alpha=0.22)
    fig.suptitle("Reconstruction accuracy and compute", weight="bold")
    save(fig, "fig06_accuracy_efficiency")


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlepad": 9, "pdf.fonttype": 42,
        "axes.axisbelow": True, "savefig.facecolor": "white",
    })
    rows = read_csv(table_path("per_subject", "test"))
    by_subject = {}
    for row in rows:
        by_subject.setdefault(row["subject_id"], {})[row["method"]] = row
    if len(by_subject) != 8 or any(set(row) != set(METHODS) for row in by_subject.values()):
        raise ValueError("Paper figures require eight complete four-method subjects")
    gains = {s: float(row["adapted"]["psnr"]) - float(row["frozen"]["psnr"])
             for s, row in by_subject.items()}
    representative = next(iter(by_subject))
    typical = min(gains, key=lambda s: abs(gains[s] - np.median(list(gains.values()))))
    failure = min(gains, key=gains.get)
    strategy_figure()
    comparison_figure(by_subject)
    adaptation_figure(gains)
    convergence_figure(representative, by_subject[representative], representative=True)
    for subject, values in by_subject.items():
        convergence_figure(subject, values)
    qualitative_figure(typical, by_subject[typical], "fig05_qualitative_reconstruction",
                       "Reconstruction near the median adaptation gain", gains[typical])
    efficiency_figure(by_subject)
    qualitative_figure(failure, by_subject[failure], "fig07_failure_case",
                       "Lowest adaptation benefit", gains[failure])
    print("Wrote seven paper figures and eight subject convergence panels.")


if __name__ == "__main__":
    main()
