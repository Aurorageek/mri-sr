"""Generate the Stage 2 paper figures from frozen evaluation tables."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from empirical_study.scripts.make_figures import axial_case
from empirical_study.scripts.stage2_common import LABELS, LOGS, RESULTS, read_csv
from empirical_study.scripts.rq1_common import STUDY_ROOT

ROOT = STUDY_ROOT / "figures" / "stage2"
STRATEGIES = ("sinc", "frozen", "adapted", "scratch")
LOSSES = ("adapted", "wavelet", "fourier")
COLORS = {"hr": "#273749", "sinc": "#697b8e", "frozen": "#3274a1", "adapted": "#078472",
          "scratch": "#bb602c", "wavelet": "#8c60a8", "fourier": "#a1791d"}
AXIS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "hfen": "HFEN",
        "hf_complex_error": "Missing-band complex error"}


def save(fig, name, root=ROOT):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def lookup(rows):
    return {(int(row["scale"]), row["subject_id"], row["method"]): row for row in rows}


def scatter_interval(ax, x, values, color, jitter):
    values = np.array(values)
    ax.scatter(x + jitter, values, color=color, alpha=0.68, s=22, linewidth=0, zorder=2)
    ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), color=color,
                marker="D", markersize=5, capsize=4, linewidth=1.5, zorder=3)


def scale_performance(rows):
    data = lookup(rows)
    subjects = sorted({sid for _, sid, _ in data})
    scales = sorted({r for r, _, _ in data})
    rng = np.random.default_rng(12)
    jitter = rng.uniform(-0.095, 0.095, len(subjects))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5), layout="constrained")
    locations = [(index * 5.0 + k, r, m) for index, r in enumerate(scales)
                 for k, m in enumerate(STRATEGIES)]
    for ax, metric in zip(axes, ("psnr", "ssim")):
        for x, r, m in locations:
            values = [float(data[r, s, m][metric]) for s in subjects]
            scatter_interval(ax, x, values, COLORS[m], jitter)
        ax.set(xticks=[x for x, _, _ in locations],
               xticklabels=[LABELS[m] for _, _, m in locations], ylabel=AXIS[metric])
        ax.tick_params(axis="x", labelrotation=20)
        ax.axvline(4.0, color="#a7b3be", lw=0.8, alpha=0.75)
        for index, r in enumerate(scales):
            ax.text((index * 5.0 + 1.5), 1.015, f"r = {r}", ha="center", va="bottom",
                    transform=ax.get_xaxis_transform())
        ax.grid(axis="y", alpha=0.24)
    fig.suptitle("Scale-dependent reconstruction performance", weight="bold")
    fig.supxlabel("Dots are subjects. Diamonds and bars show mean ± sample SD.", fontsize=8.5)
    save(fig, "fig01_scale_dependent_performance")


def adaptation_gain(rows):
    data = lookup(rows)
    subjects = sorted({sid for _, sid, _ in data})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), layout="constrained")
    for ax, metric in zip(axes, ("psnr", "ssim")):
        values = np.array([[float(data[r, s, "adapted"][metric]) -
                            float(data[r, s, "frozen"][metric]) for r in (2, 4)] for s in subjects])
        ax.axhline(0, color="#667789", lw=0.85, ls="--")
        for i, (subject, line) in enumerate(zip(subjects, values)):
            ax.plot((2, 4), line, "o-", color=plt.cm.tab10(i), ms=4, lw=1.0,
                    alpha=0.8, label=subject.split("-")[0])
        ax.plot((2, 4), values.mean(axis=0), "D-", color="#273749", lw=2, ms=6, label="Mean")
        ax.set(xlim=(1.7, 4.3), xticks=(2, 4), xlabel="Additional simulated degradation factor",
               ylabel=f"Adapted − Frozen {AXIS[metric]}")
        ax.grid(axis="y", alpha=0.24)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    fig.suptitle("Subject-specific adaptation across scales", weight="bold")
    save(fig, "fig02_adaptation_across_scales")


def loss_comparison(rows, frequency):
    data = lookup(rows)
    freq = lookup(frequency)
    subjects = sorted({sid for _, sid, _ in data})
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.45), layout="constrained")
    metrics = ("psnr", "ssim", "hfen", "hf_complex_error")
    jitter = np.random.default_rng(12).uniform(-0.09, 0.09, len(subjects))
    for ax, metric in zip(axes, metrics):
        source = freq if metric == "hf_complex_error" else data
        for sid, offset in zip(subjects, jitter):
            ax.plot(np.arange(3) + offset, [float(source[2, sid, m][metric]) for m in LOSSES],
                    color="#8b9aa8", lw=0.7, alpha=0.45, zorder=1)
        for i, method in enumerate(LOSSES):
            values = [float(source[2, s, method][metric]) for s in subjects]
            scatter_interval(ax, i, values, COLORS[method], jitter)
        ax.set(xticks=range(3), xticklabels=("L1", "Haar", "FFT"), ylabel=AXIS[metric])
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", alpha=0.24)
    fig.suptitle("Effect of frequency-domain training losses, r = 2", weight="bold")
    fig.supxlabel("Dots are subjects. Diamonds and bars show mean ± sample SD.", fontsize=8.5)
    save(fig, "fig03_frequency_loss_comparison")


def spectral_recovery(profiles, metrics):
    series, cutoff = {}, {}
    data = lookup(metrics)
    for row in profiles:
        r, subject, method = int(row["scale"]), row["subject_id"], row["method"]
        series.setdefault((r, method), {}).setdefault(subject, []).append(
            (float(row["frequency_cycles_mm"]), float(row["rms_amplitude"])))
        cutoff[r] = float(row["cutoff_cycles_mm"])
    fig, ax = plt.subplots(2, 2, figsize=(11.2, 6.2), layout="constrained",
                           gridspec_kw={"width_ratios": (1.45, 1)})
    for ri, r in enumerate((2, 4)):
        spectrum, error = ax[ri]
        included = (*STRATEGIES, "wavelet", "fourier") if r == 2 else STRATEGIES
        endpoints = [max(seq)[0] for (scale, m), subjects in series.items() if scale == r and m == "hr"
                     for seq in subjects.values()]
        grid = np.linspace(0, min(endpoints), 150)
        for method in ("hr", *included):
            traces = []
            for vector in series[r, method].values():
                frequency, amplitude = np.array(sorted(vector)).T
                traces.append(np.interp(grid, frequency, amplitude))
            label = "HR reference" if method == "hr" else LABELS[method]
            spectrum.plot(grid, np.mean(traces, axis=0), lw=1.3, color=COLORS[method], label=label)
        spectrum.axvspan(cutoff[r], grid[-1], color="#8196a7", alpha=0.12)
        spectrum.axvline(cutoff[r], color="#4b6277", lw=0.8, ls="--")
        spectrum.set(xlim=(0, grid[-1]), yscale="log", xlabel="R-axis frequency (cycles/mm)",
                     ylabel="Mean RMS amplitude", title=f"r = {r} · cutoff {cutoff[r]:.3f} cycles/mm")
        spectrum.legend(ncol=2 if r == 4 else 3, frameon=False, fontsize=7.4)
        for i, method in enumerate(included):
            values = [float(row["hf_complex_error"]) for (scale, _, m), row in data.items()
                      if scale == r and m == method]
            scatter_interval(error, i, values, COLORS[method], np.linspace(-0.08, 0.08, len(values)))
        error.set(xticks=range(len(included)), xticklabels=[LABELS[m] for m in included],
                  ylabel=AXIS["hf_complex_error"], title=f"r = {r} · missing band")
        error.tick_params(axis="x", labelrotation=22)
        error.grid(axis="y", alpha=0.24)
    fig.suptitle("Spectral recovery along the simulated acquisition axis", weight="bold")
    save(fig, "fig04_spectral_recovery")


def qualitative(rows, frequency=None):
    data = lookup(rows)
    targets = sorted({sid for _, sid, _ in data})
    if frequency is None:
        gains = {sid: float(data[4, sid, "adapted"]["psnr"]) - float(data[4, sid, "frozen"]["psnr"])
                 for sid in targets}
        med = np.median(list(gains.values()))
        panels = [("median", min(targets, key=lambda s: abs(gains[s] - med))),
                  ("lowest", min(targets, key=gains.get))]
        methods = STRATEGIES
        for name, subject in panels:
            axial_figure(subject, {method: data[4, subject, method] for method in methods}, methods,
                         f"r = 4 · {name} adaptation gain · ΔPSNR {gains[subject]:+.3f} dB",
                         f"r4_{name}")
    else:
        freq = lookup(frequency)
        method, subject = max(
            ((m, s) for m in ("wavelet", "fourier") for s in targets),
            key=lambda pair: float(freq[2, pair[1], pair[0]]["hf_complex_error"]) -
                             float(freq[2, pair[1], "adapted"]["hf_complex_error"]),
        )
        methods = (*STRATEGIES, "wavelet", "fourier")
        axial_figure(subject, {m: data[2, subject, m] for m in methods}, methods,
                     f"r = 2 · least favorable missing-band change ({LABELS[method]})", "r2_frequency_loss_case")


def axial_figure(subject, rows, methods, title, name, *, root=ROOT, labels=LABELS):
    images, errors, crop, (r_mm, a_mm) = axial_case(subject, rows, methods)
    rr, aa = crop
    shape = images[0].shape
    extent = (0, shape[1] * a_mm, 0, shape[0] * r_mm)
    roi_extent = (aa.start * a_mm, aa.stop * a_mm, rr.start * r_mm, rr.stop * r_mm)
    vmax = np.percentile(images[0][images[0] > 0], 99.5)
    emax = max(np.percentile(err[crop], 99) for err in errors)
    fig, grid = plt.subplots(3, len(images), figsize=(2.05 * len(images), 5.95), layout="constrained")
    for i, (image, label) in enumerate(zip(images, ("HR reference", *(labels[m] for m in methods)))):
        full, zoom, err = grid[:, i]
        full.imshow(image, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=vmax)
        full.set_title(label)
        full.add_patch(Rectangle((roi_extent[0], roi_extent[2]), roi_extent[1] - roi_extent[0],
                                 roi_extent[3] - roi_extent[2], fill=False, color="#f6ae56", linewidth=1))
        zoom.imshow(image[crop], origin="lower", extent=roi_extent, cmap="gray",
                    vmin=0, vmax=vmax, interpolation="nearest")
        if i:
            error_img = err.imshow(errors[i - 1][crop], origin="lower", extent=roi_extent,
                                   cmap="magma", vmin=0, vmax=emax, interpolation="nearest")
        for axis in (full, zoom, err):
            axis.set(xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set_visible(False)
    x, y = roi_extent[0] + 3, roi_extent[2] + 3
    stroke = [mpe.withStroke(linewidth=2.7, foreground="#17232d")]
    grid[1, 0].plot([x, x + 10], [y, y], color="white", linewidth=1.5, path_effects=stroke)
    grid[1, 0].text(x + 5, y + 1.2, "10 mm", ha="center", color="white", fontsize=7,
                    path_effects=stroke)
    for axis, label in zip(grid[:, 0], ("Axial slice", "Shared crop", "Absolute error")):
        axis.set_ylabel(label)
    fig.colorbar(error_img, ax=grid[2, 1:], fraction=0.025, pad=0.02, label="Absolute error (a.u.)")
    fig.suptitle(f"{title} · {subject.split('-')[0]}", weight="bold")
    save(fig, f"qualitative/fig05_{name}", root)


def convergence_cost(rows):
    data = lookup(rows)
    subjects = sorted({sid for _, sid, _ in data})
    fig, (steps, time, cost) = plt.subplots(1, 3, figsize=(11.2, 3.55), layout="constrained")
    for i, method in enumerate(LOSSES):
        val = [read_csv(LOGS / data[2, subject, method]["run_id"] / "val.csv")
               for subject in subjects]
        xs = np.array([[int(row["global_step"]) for row in log] for log in val])
        times = np.array([[float(row["wall_time_s"]) for row in log] for log in val])
        losses = np.array([[float(row["val_l1"]) for row in log] for log in val])
        label = "Spatial L1" if method == "adapted" else LABELS[method]
        color = COLORS[method]
        for ax, xx in ((steps, xs[0]), (time, np.median(times, axis=0))):
            ax.plot(xx, np.median(losses, axis=0), color=color, marker="o", ms=2.8, lw=1.4, label=label)
        values = [float(data[2, s, method]["target_training_time"]) for s in subjects]
        cost.bar(i, np.mean(values), color=color, alpha=0.72, width=0.65)
        cost.scatter(i + np.linspace(-0.21, 0.21, len(values)), values, color="#24394c", s=11, zorder=3)
    for ax, xlabel in ((steps, "Global step"), (time, "Median fit time at each step (s)")):
        ax.set(xlabel=xlabel, ylabel="Median spatial validation L1")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=0.24)
    steps.legend(frameon=False, fontsize=8)
    cost.set(xticks=range(3), xticklabels=("L1", "Haar", "FFT"), ylabel="Target fit time (s)")
    cost.grid(axis="y", alpha=0.24)
    fig.suptitle("Convergence and target adaptation cost", weight="bold")
    save(fig, "fig06_convergence_and_cost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq2-only", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    rq2 = read_csv(RESULTS / "RQ2_per_subject.csv")
    scale_performance(rq2)
    adaptation_gain(rq2)
    qualitative(rq2)
    if not args.rq2_only:
        rq3 = read_csv(RESULTS / "RQ3_per_subject.csv")
        frequency = read_csv(RESULTS / "frequency_metrics.csv")
        loss_comparison(rq3, frequency)
        spectral_recovery(read_csv(RESULTS / "frequency_profiles.csv"), frequency)
        qualitative(rq2 + [row for row in rq3 if row["method"] in ("wavelet", "fourier")], frequency)
        convergence_cost(rq3)


if __name__ == "__main__":
    main()
