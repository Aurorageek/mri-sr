"""Build the Stage 3 paper figures from checked experiment artifacts."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.analyze_stage3 import CONDITIONS
from empirical_study.scripts.generate_stage2_figures import axial_figure, save
from empirical_study.scripts.prepare_stage3 import MANIFEST
from empirical_study.scripts.run_stage3 import LABELS
from empirical_study.scripts.stage2_common import LOGS, RESULTS, read_csv
from src.dataset import load_mri

ROOT = rq.STUDY_ROOT / "figures" / "stage3"
CONDITION_LABEL = {"no_gap": "No Gap", "with_gap": "With Gap"}
COLORS = {"sinc": "#687a8a", "legacy": "#33678c", "matched": "#007969", "wdsr": "#b35d2e"}
DISPLAY = {"psnr": "PSNR (dB)", "ssim": "SSIM", "hfen": "HFEN",
           "hf_complex_error": "Above-Nyquist complex error"}


def technical_history():
    fig, ax = plt.subplots(figsize=(10.7, 3.6), layout="constrained")
    ax.axis("off")
    titles = ("2021 · SMORE", "2023 · Slice Gap", "2024 · Pushing the Limits", "2026 · ECLARE")
    article = ("Internal cross-plane learning\nRect × Fermi and EDSR",
               "Separate thickness and spacing\nEstimated profile and WDSR-B",
               "Fourier and Haar losses\nFeature and regridding experiments",
               "Estimated slice profile\nFOV-aware grids and fractional WDSR")
    local = ("RQ1–2\nLearning strategy and scale",
             "RQ4\nKnown-profile model matching",
             "RQ3\nControlled loss components",
             "RQ4–5\nPhysical grids and controlled blocks")
    axes_x = np.linspace(.125, .875, 4)
    for i, x in enumerate(axes_x):
        ax.text(x, .73, titles[i], ha="center", weight="bold", fontsize=10, color="#244c68")
        ax.text(x, .54, article[i], ha="center", va="center", linespacing=1.65)
        ax.annotate("", (x, .315), xytext=(x, .45),
                    arrowprops={"arrowstyle": "->", "color": "#7890a1", "lw": 1.3})
        ax.text(x, .19, local[i], ha="center", va="center", linespacing=1.5,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#e6eff2", "edgecolor": "none"})
    ax.plot([.04, .96], [.83, .83], color="#bac7d0", lw=1.2)
    ax.scatter(axes_x, np.full(4, .83), color="#007969", s=34, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), title="SMORE follow-up studies and the controlled experiments")
    save(fig, "fig01_technical_history", ROOT)


def physics_axes(ax, entries):
    width = entries[0]["lr_spacing_mm"][0]
    x = np.linspace(-width, width, 401)
    for meta, color in zip(entries, ("#33678c", "#b35d2e")):
        thickness = meta["thickness_mm"]
        label = f"{CONDITION_LABEL[meta['condition']]} · FWHM {thickness:.2f} mm"
        curve = np.exp(-4 * np.log(2) * (x / thickness) ** 2)
        ax.plot(x, curve, color=color, lw=1.8, label=label)
        vals = np.array(meta["psf_samples"])
        pos = (np.arange(vals.size) - vals.size // 2) * meta["reference_spacing_mm"][0]
        ax.scatter(pos, vals / vals.max(), color=color, s=16, alpha=.8)
        ax.plot([-thickness / 2, thickness / 2], [.5, .5], color=color, lw=2)
        ax.axvline(width / 2, color="#a7b5bf", lw=.6)
        ax.axvline(-width / 2, color="#a7b5bf", lw=.6)
    ax.set(xlim=(-width, width), xlabel="Offset from slice center (mm)", ylabel="Relative sensitivity",
           title=f"Gaussian slice profiles · shared spacing {width:.2f} mm")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.22)


def acquisition_figure():
    manifest = rq.read_json(MANIFEST)["subjects"]
    lock = rq.read_json(rq.STUDY_ROOT / "configs/stage3_frozen.json")
    subject = lock["development"][0]
    entries = [manifest[subject][c] for c in CONDITIONS]
    fig, (psf, sampling) = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
    physics_axes(psf, entries)
    spacing = entries[0]["lr_spacing_mm"][0]
    for i, meta in enumerate(entries):
        centers = np.arange(-2, 3) * spacing
        for center in centers:
            sampling.broken_barh([(center - meta["thickness_mm"] / 2, meta["thickness_mm"])],
                                 (i - .19, .38), facecolors=("#33678c", "#b35d2e")[i], alpha=.65)
        sampling.scatter(centers, np.full_like(centers, i), color="#25374a", s=12)
    sampling.set(xlabel="Position along R (mm)", ylim=(-.55, 1.55), yticks=(0, 1),
                 yticklabels=("No Gap", "With Gap"), title="Common centers and nominal half-maximum spans")
    sampling.grid(axis="x", alpha=.2)
    save(fig, "fig02_sampling_and_psf", ROOT)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.45), layout="constrained")
    physics_axes(axes[0], entries)
    vols = [load_mri(rq.project_path(meta["lr_path"]), canonical=True) for meta in entries]
    planes = [v.data[:, :, v.data.shape[2] // 2] for v in vols]
    vmax = max(np.percentile(p[p > 0], 99.5) for p in planes)
    for ax, plane, vol, condition in zip(axes[1:], planes, vols, CONDITIONS):
        extent = (0, plane.shape[1] * vol.voxel_spacing[1],
                  0, plane.shape[0] * vol.voxel_spacing[0])
        ax.imshow(plane, origin="lower", extent=extent, interpolation="nearest", cmap="gray", vmin=0, vmax=vmax)
        ax.set(title=CONDITION_LABEL[condition], xlabel="A (mm)", ylabel="R (mm)")
    fig.suptitle("Observed coarse axial MRI · same gray range and sampling centers", weight="bold")
    save(fig, "qualitative/fig02_observed_coarse_lr", ROOT)


def profiles_by_condition(rows):
    return {(r["condition"], r["subject_id"], r["method"]): r for r in rows}


def metric_comparison(rows, paired):
    data = profiles_by_condition(rows)
    participants = sorted({r["subject_id"] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.1), layout="constrained")
    positions = [(i * 4 + j, c, m) for i, c in enumerate(CONDITIONS)
                 for j, m in enumerate(("sinc", "legacy", "matched"))]
    for ax, (metric, label) in zip(axes.flat, DISPLAY.items()):
        for x, condition, method in positions:
            val = [float(data[condition, s, method][metric]) for s in participants]
            ax.scatter(x + np.linspace(-.12, .12, len(val)), val, s=18,
                       color=COLORS[method], alpha=.65)
            ax.errorbar(x, np.mean(val), yerr=np.std(val, ddof=1), color=COLORS[method],
                        marker="D", capsize=3, lw=1.1)
        ax.axvline(3, color="#bcc8cf", lw=.8)
        ax.set(xticks=[x for x, _, _ in positions],
               xticklabels=["Sinc", "Legacy", "Matched", "Sinc", "Legacy", "Matched"], ylabel=label)
        for idx, condition in enumerate(CONDITIONS):
            ax.text(idx * 4 + 1, 1.01, CONDITION_LABEL[condition], ha="center", transform=ax.get_xaxis_transform())
        ax.grid(axis="y", alpha=.23)
    fig.suptitle("RQ4 · Reconstruction after model matching", weight="bold")
    save(fig, "fig03a_model_matching_performance", ROOT)
    fig, axes = plt.subplots(1, 4, figsize=(11.1, 3.45), layout="constrained")
    for ax, (metric, name) in zip(axes, DISPLAY.items()):
        matched = {(r["condition"], r["subject_id"]): float(r["signed_change"]) for r in paired
                   if r["contrast"] == "matched - legacy" and r["metric"] == metric}
        for i, subject in enumerate(participants):
            ax.plot([0, 1], [matched[c, subject] for c in CONDITIONS], "o-",
                    color=plt.cm.tab10(i), alpha=.75, lw=.95, ms=3.6)
        ax.plot([0, 1], [np.mean([matched[c, s] for s in participants]) for c in CONDITIONS],
                "D-", ms=5, color="#263845", lw=1.8)
        ax.axhline(0, ls="--", lw=.8, color="#929eaa")
        ax.set(xticks=[0, 1], xticklabels=["No Gap", "With Gap"], ylabel=name, xlim=(-.21, 1.21))
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("RQ4 · Paired benefit of matching (positive favors matched)", weight="bold")
    save(fig, "fig03b_model_matching_paired", ROOT)


def backbone_figure(rows):
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.1), layout="constrained")
    for cond, (step, elapsed, trade) in zip(CONDITIONS, axes):
        for method in ("matched", "wdsr"):
            group = [r for r in rows if r["method"] == method and r["condition"] == cond]
            logs = [read_csv(LOGS / row["run_id"] / "val.csv") for row in group]
            steps = [int(row["global_step"]) for row in logs[0]]
            losses = np.median([[float(row["val_l1"]) for row in log] for log in logs], axis=0)
            times = np.median([[float(row["wall_time_s"]) for row in log] for log in logs], axis=0)
            color = COLORS[method]
            step.plot(steps, losses, "o-", color=color, ms=3, label=LABELS[method])
            elapsed.plot(times, losses, "o-", color=color, ms=3)
            xp = [float(row["target_training_time"]) for row in group]
            yp = [float(row["psnr"]) for row in group]
            trade.scatter(xp, yp, color=color, s=18, alpha=.6)
            trade.scatter(np.mean(xp), np.mean(yp), color=color, marker="D", s=45,
                          label=f"{LABELS[method]} · {int(group[0]['parameter_count']):,} params")
        step.set(xlabel="Optimizer updates", ylabel="Median validation L1", title=CONDITION_LABEL[cond])
        elapsed.set(xlabel="Median elapsed fit time (s)", ylabel="Median validation L1")
        trade.set(xlabel="Target fit time (s)", ylabel="PSNR (dB)")
        step.legend(frameon=False, fontsize=7)
        trade.legend(frameon=False, fontsize=7)
        for ax in (step, elapsed, trade):
            ax.grid(alpha=.2)
    fig.suptitle("RQ5 · Matched-data convergence and measured efficiency", weight="bold")
    save(fig, "fig04_backbone_efficiency", ROOT)


def case_selection(rows, method, baseline):
    data = profiles_by_condition(rows)
    result = []
    for (condition, subject, arm), record in data.items():
        if arm == method:
            gain = float(record["psnr"]) - float(data[condition, subject, baseline]["psnr"])
            result.append((gain, condition, subject))
    result.sort()
    median_gain = np.median([r[0] for r in result])
    return min(result, key=lambda r: abs(r[0] - median_gain)), result[0]


def qualitative(rows, rq4_only):
    data = profiles_by_condition(rows)
    cases = [("matching_median", case_selection(rows, "matched", "legacy")[0]),
             ("matching_worst", case_selection(rows, "matched", "legacy")[1])]
    if not rq4_only:
        cases.append(("backbone_worst", case_selection(rows, "wdsr", "matched")[1]))
    for name, (gain, condition, subject) in cases:
        methods = ("sinc", "legacy", "matched") if rq4_only else ("sinc", "legacy", "matched", "wdsr")
        chosen = {m: data[condition, subject, m] for m in methods}
        title = f"{CONDITION_LABEL[condition]} · {name.replace('_', ' ')} · ΔPSNR {gain:+.3f} dB"
        axial_figure(subject, chosen, methods, title, name, root=ROOT, labels=LABELS)


def spectral_profile(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["condition"], row["method"]), {}).setdefault(row["subject_id"], []).append(
            (float(row["frequency_cycles_mm"]), float(row["rms_amplitude"])))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.45), layout="constrained")
    for ax, condition in zip(axes, CONDITIONS):
        keys = [m for m in ("hr", "sinc", "legacy", "matched", "wdsr") if (condition, m) in grouped]
        max_f = min(max(trace)[0] for trace in grouped[condition, "hr"].values())
        grid = np.linspace(0, max_f, 160)
        marker = np.mean([float(row["nyquist_cycles_mm"]) for row in rows if row["condition"] == condition])
        ax.axvspan(marker, max_f, color="#91a1ae", alpha=.16)
        ax.axvline(marker, color="#4d6b7f", lw=.8, ls="--")
        for m in keys:
            vectors = []
            for trace in grouped[condition, m].values():
                f, amp = np.array(sorted(trace)).T
                vectors.append(np.interp(grid, f, amp))
            ax.plot(grid, np.mean(vectors, axis=0), lw=1.25,
                    color=COLORS.get(m, "#25364a"), label=LABELS.get(m, "HR reference"))
        ax.set(yscale="log", xlim=(0, max_f), xlabel="R-axis frequency (cycles/mm)",
               ylabel="Mean RMS amplitude", title=f"{CONDITION_LABEL[condition]} · Nyquist {marker:.3f}")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Stage 3 spectral profiles and observed sampling Nyquist", weight="bold")
    save(fig, "fig07_spectral_profiles", ROOT)


def study_summary():
    def value(path, condition, contrast, metric, field, key):
        return next(float(row[field]) for row in read_csv(RESULTS / path)
                    if row["metric"] == metric and row["contrast" if key == "condition" else "comparison"] == contrast
                    and (condition is None or row[key] == condition))

    rq1 = value("RQ1_paired_comparison.csv", None, "Adapted - Frozen", "psnr", "mean_diff", "scale")
    rq2 = next(float(r["mean_improvement"]) for r in read_csv(RESULTS / "RQ2_paired_comparison.csv")
               if (r["metric"], r["contrast"], r["scale"]) == ("psnr", "adapted - frozen", "4"))
    rows = read_csv(RESULTS / "RQ3_paired_comparison.csv")
    rq3 = [float(r["mean_improvement"]) for m in ("wavelet", "fourier") for r in rows
           if (r["metric"], r["contrast"]) == ("psnr", f"{m} - adapted")]
    rq4 = [value("RQ4_paired_comparison.csv", c, "matched - legacy", "psnr", "mean_change", "condition")
           for c in CONDITIONS]
    rq5 = [value("RQ5_paired_comparison.csv", c, "wdsr - matched", "psnr", "mean_change", "condition")
           for c in CONDITIONS]
    fig, axes = plt.subplots(1, 5, figsize=(12.0, 3.55), layout="constrained")
    groups = (("Adaptation", [rq1], ["r=2"]), ("Scale", [rq1, rq2], ["r=2", "r=4"]),
              ("Added losses", rq3, ["Haar", "FFT"]), ("Model matching", rq4, ["No Gap", "With Gap"]),
              ("Backbone", rq5, ["No Gap", "With Gap"]))
    for i, (ax, (title, values, labels)) in enumerate(zip(axes, groups), 1):
        ax.axhline(0, color="#718392", lw=.8)
        scale = max(.04, max(abs(v) for v in values))
        ax.bar(range(len(values)), values, width=.5,
               color=["#007969" if v >= 0 else "#b35d2e" for v in values])
        ax.set(xticks=range(len(values)), xticklabels=labels, title=f"RQ{i} · {title}",
               ylim=(min(0, *values) - .40 * scale, max(0, *values) + .40 * scale))
        for k, val in enumerate(values):
            ax.text(k, val + (1 if val >= 0 else -1) * .09 * scale, f"{val:+.3f}", ha="center",
                    va="bottom" if val >= 0 else "top")
        ax.set_ylabel("Mean paired ΔPSNR (dB)")
        ax.grid(axis="y", alpha=.17)
    fig.suptitle("Five research questions on internal MRI super-resolution", weight="bold")
    fig.supxlabel("Panels show different prespecified contrasts and use separate vertical scales.", fontsize=8)
    save(fig, "fig06_five_research_questions", ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq4-only", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    technical_history()
    acquisition_figure()
    metric_comparison(read_csv(RESULTS / "RQ4_per_subject.csv"),
                      read_csv(RESULTS / "RQ4_paired_differences.csv"))
    qualitative(read_csv(RESULTS / "stage3_per_subject.csv"), args.rq4_only)
    spectral_profile(read_csv(RESULTS / "stage3_spectral_profiles.csv"))
    if not args.rq4_only:
        backbone_figure(read_csv(RESULTS / "RQ5_per_subject.csv"))
        study_summary()


if __name__ == "__main__":
    main()
