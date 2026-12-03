"""Generate the Stage 3 reports and final five-question empirical report."""

import argparse
from statistics import mean, median, stdev

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.figures_stage3 import CONDITION_LABEL, case_selection
from empirical_study.scripts.make_figures import axial_case
from empirical_study.scripts.prepare_stage3 import MANIFEST
from empirical_study.scripts.run_stage3 import LABELS
from empirical_study.scripts.stage2_common import LOGS, RESULTS, read_csv

REPORTS = rq.STUDY_ROOT / "reports"
CONDITIONS = ("no_gap", "with_gap")


def summary(rows, methods, metrics, condition):
    labels = {
        "psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "mae": "MAE ↓", "gradient_mae": "R-gradient MAE ↓",
        "hfen": "HFEN ↓", "hf_complex_error": "HF complex error ↓", "hf_energy_ratio": "HF energy ratio",
        "residual_cosine": "Residual cosine ↑", "target_training_time": "Fit (s)",
        "inference_time": "Inference incl. Sinc (s)", "peak_gpu_memory": "Peak GPU (MiB)",
        "training_peak_gpu_memory": "Fit GPU peak (MiB)", "inference_peak_gpu_memory": "Inference GPU peak (MiB)",
    }
    table = ["| Method | " + " | ".join(labels[m] for m in metrics) + " |",
             "|---|" + "---:|" * len(metrics)]
    for arm in methods:
        group = [row for row in rows if (row["method"], row["condition"]) == (arm, condition)]
        cells = []
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            digits = 4 if metric in ("ssim", "hfen", "hf_complex_error", "hf_energy_ratio", "residual_cosine") else 2
            cells.append(f"{mean(values):.{digits}f} ± {stdev(values):.{digits}f}")
        table.append(f"| {LABELS[arm]} | {' | '.join(cells)} |")
    return "\n".join(table)


def paired_table(pairs, contrast, fields):
    names = {"psnr": "PSNR (dB)", "ssim": "SSIM", "hfen": "HFEN reduction",
             "hf_complex_error": "HF complex error reduction", "target_training_time": "Fit time saved (s)",
             "residual_cosine": "Residual cosine"}
    table = ["| Metric | No Gap | With Gap | With Gap − No Gap |", "|---|---:|---:|---:|"]
    for metric in fields:
        cells = []
        for cond in (*CONDITIONS, "with_gap_minus_no_gap"):
            row = pairs[cond, contrast, metric]
            digits = 3 if metric in ("psnr", "target_training_time") else 5
            cells.append(f"{float(row['mean_change']):+.{digits}f} ({row['positive']}/8 positive)")
        table.append(f"| {names[metric]} | {' | '.join(cells)} |")
    return "\n".join(table)


def pairs_for(q):
    return {(row["condition"], row["contrast"], row["metric"]): row
            for row in read_csv(RESULTS / f"{q}_paired_comparison.csv")}


def gain(pairs, condition, contrast, metric="psnr"):
    return float(pairs[condition, contrast, metric]["mean_change"])


def cases(rows, method, baseline):
    typical, least = case_selection(rows, method, baseline)
    value, condition, subject = least
    subset = {row["method"]: row for row in rows if
              (row["condition"], row["subject_id"]) == (condition, subject)}
    _, errors, crop, _ = axial_case(subject, subset, (baseline, method))
    return typical, (value, condition, subject), tuple(float(error[crop].mean()) for error in errors)


def rq4_report():
    rows = read_csv(RESULTS / "RQ4_per_subject.csv")
    paired = pairs_for("RQ4")
    contrast = "matched - legacy"
    methods = ("sinc", "legacy", "matched")
    spatial = ("psnr", "ssim", "mae", "gradient_mae", "hfen")
    spectral = ("hf_complex_error", "hf_energy_ratio", "residual_cosine")
    sections = []
    for condition in CONDITIONS:
        sections.extend((f"### {CONDITION_LABEL[condition]}", summary(rows, methods, spatial, condition),
                         summary(rows, methods, spectral, condition)))
    tables = "\n\n".join(sections)
    effects = paired_table(paired, contrast, ("psnr", "ssim", "hfen", "hf_complex_error", "residual_cosine"))
    typical, (worst, condition, subject), local = cases(rows, "matched", "legacy")
    interaction = gain(paired, "with_gap_minus_no_gap", contrast)
    ss_interaction = gain(paired, "with_gap_minus_no_gap", contrast, "ssim")
    hf_interaction = gain(paired, "with_gap_minus_no_gap", contrast, "hf_complex_error")
    gap_legacy_to_sinc = gain(paired, "with_gap", "legacy - sinc")
    gap_matched_to_sinc = gain(paired, "with_gap", "matched - sinc")
    nominal = rq.read_json(MANIFEST)["subjects"][subject]
    report = f"""# RQ4 · Sensitivity to acquisition-model mismatch

Does matching the pseudo-acquisition operator to a simulated multislice
observation change self-supervised restoration? Both EDSR arms share
weights at initialization, target patches, optimizer, update count and
the observed LR-derived Sinc input. EDSR-Legacy uses the previous 3D
Rect × Fermi pseudo-blur. The matched arm uses Gaussian filtering,
centered sampling and Sinc regridding at the known physical settings.
The contrast tests the full assumed operator as a package.

For {subject}, coarse R spacing was
{nominal['no_gap']['lr_spacing_mm'][0]:.4f} mm in both conditions.
No Gap had {nominal['no_gap']['thickness_mm']:.4f} mm thickness. With Gap
had {nominal['with_gap']['thickness_mm']:.4f} mm thickness and a nominal
{nominal['with_gap']['gap_mm']:.4f} mm gap. Volume and spectral comparisons
use the same native reference positions and observation hash within
each subject-condition cell.

## Absolute results

Mean ± sample SD across eight subjects per acquisition. HF denotes
frequencies above the coarse sampling Nyquist in this analysis.

{tables}

## Paired effect of matching

{effects}

The PSNR interaction was **{interaction:+.3f} dB**. This is calculated by
subtracting each subject's No Gap matching effect from their With Gap
matching effect. In With Gap, Legacy changed mean PSNR versus Sinc by
{gap_legacy_to_sinc:+.3f} dB and Matched by {gap_matched_to_sinc:+.3f} dB.
The interaction in SSIM was {ss_interaction:+.5f}, and the interaction
in the reduction of complex error was {hf_interaction:+.5f}. These
metrics can give different answers to whether the gap magnifies
matching effects. The registry and paired tables record all participants,
sample SDs, medians and exploratory Wilcoxon p-values.

The median-nearest PSNR contrast came from {typical[2]}
({CONDITION_LABEL[typical[1]]}, {typical[0]:+.3f} dB).
The least favorable case was {subject}
({CONDITION_LABEL[condition]}, {worst:+.3f} dB). In that selected
axial crop the absolute error mean was {local[0]:.2f} for Legacy and
{local[1]:.2f} for Matched, in original intensity units. This is a
reconstruction comparison on simulated reference data.

[Per-subject results](../results/RQ4_per_subject.csv) ·
[Paired effects and interaction](../results/RQ4_paired_comparison.csv) ·
[Model-matching figure](../figures/stage3/fig03a_model_matching_performance.pdf) ·
[Paired figure](../figures/stage3/fig03b_model_matching_paired.pdf) ·
[Protocol](STAGE3_PROTOCOL.md)
"""
    (REPORTS / "RQ4_REPORT.md").write_text(report, encoding="utf-8")
    return paired


def rq5_report():
    rows = read_csv(RESULTS / "RQ5_per_subject.csv")
    paired = pairs_for("RQ5")
    contrast = "wdsr - matched"
    methods = ("sinc", "matched", "wdsr")
    sections = []
    for condition in CONDITIONS:
        sections.extend((f"### {CONDITION_LABEL[condition]}",
                         summary(rows, methods, ("psnr", "ssim", "hfen", "hf_complex_error"), condition),
                         summary(rows, methods, ("target_training_time", "inference_time",
                                                 "training_peak_gpu_memory", "inference_peak_gpu_memory"), condition)))
    tables = "\n\n".join(sections)
    effects = paired_table(paired, contrast, ("psnr", "ssim", "hfen", "hf_complex_error", "target_training_time"))
    learning = {}
    for condition in CONDITIONS:
        for method in methods[1:]:
            group = [row for row in rows if (row["condition"], row["method"]) == (condition, method)]
            logs = [read_csv(LOGS / row["run_id"] / "val.csv") for row in group]
            learning[condition, method] = (median(float(log[-1]["best_val_l1"]) for log in logs),
                                           median(int(row["best_step"]) for row in group))
    convergence = ["| Condition | EDSR best L1 | WDSR best L1 | EDSR step | WDSR step |",
                   "|---|---:|---:|---:|---:|"]
    for cond in CONDITIONS:
        a, b = learning[cond, "matched"], learning[cond, "wdsr"]
        convergence.append(f"| {CONDITION_LABEL[cond]} | {a[0]:.6f} | {b[0]:.6f} | {a[1]:g} | {b[1]:g} |")
    curves = "\n".join(convergence)
    _, (worst, condition, subject), local = cases(rows, "wdsr", "matched")
    network = {m: next(row for row in rows if row["method"] == m) for m in methods[1:]}
    def n(method, field):
        return f"{int(network[method][field]):,}"

    speed = [gain(paired, c, contrast, "target_training_time") for c in CONDITIONS]
    peak = [mean(float(row["training_peak_gpu_memory"]) for row in rows
                 if (row["condition"], row["method"]) == ("no_gap", m)) for m in ("matched", "wdsr")]
    no_gap_psnr, gap_psnr = (gain(paired, c, contrast) for c in CONDITIONS)

    report = f"""# RQ5 · Accuracy and efficiency of the wide-activation backbone

The WDSR-B-inspired model replaces the two-3×3 EDSR residual blocks with
wide-activation low-rank blocks. Both arms use the same Sinc target grid,
identity image skip, matched pseudo-pairs, 2,000 updates and spatial L1.
The entire Sinc and EDSR-Matched results are reused from RQ4. The
experiment evaluates the residual-block substitution within the local
single-direction architecture.

| Backbone | Parameters | Convolution MACs per spatial output pixel |
|---|---:|---:|
| EDSR | {n('matched', 'parameter_count')} | {n('matched', 'conv_macs_per_pixel')} |
| WDSR-B-inspired | {n('wdsr', 'parameter_count')} | {n('wdsr', 'conv_macs_per_pixel')} |

MACs exclude bias, activation, transfers and I/O. Fit time includes
validation and periodic resume snapshots. Inference includes the shared
Sinc interpolation and model forward pass. GPU values represent peak
PyTorch allocated memory for the named phase.

## Measured accuracy and cost

{tables}

## Paired WDSR effects

{effects}

Positive time effects mean WDSR fit faster. Approximate convolution
counts do not measure the size of the expanded intermediate activation,
GPU kernel scheduling or data movement. These hardware measurements
are specific to this network width, training batch and GPU.
WDSR was slower to fit by {-speed[0]:.2f} s in No Gap and {-speed[1]:.2f} s
in With Gap on average. In No Gap mean fit peak memory rose from
{peak[0]:.1f} to {peak[1]:.1f} MiB. The {no_gap_psnr:+.3f} dB No Gap gain
and {gap_psnr:+.3f} dB With Gap change show a small, condition-dependent
accuracy effect alongside the measured runtime and memory cost.

## Matched validation curves

Entries are subject medians of best validation L1 and selected updates.

{curves}

The least favorable WDSR PSNR case was {subject}
({CONDITION_LABEL[condition]}, {worst:+.3f} dB).
The displayed crop MAE was {local[0]:.2f} for EDSR-Matched
and {local[1]:.2f} for WDSR-Matched in original intensity units.
Both model outputs can be inspected against the same local reference.

[Measurements](../results/RQ5_per_subject.csv) ·
[Paired results](../results/RQ5_paired_comparison.csv) ·
[Convergence and cost](../figures/stage3/fig04_backbone_efficiency.pdf) ·
[Backbone implementation](../../src/wdsr.py)
"""
    (REPORTS / "RQ5_REPORT.md").write_text(report, encoding="utf-8")
    return paired


def stage_report(p4, p5):
    registry = read_csv(RESULTS / "stage3_experiment_registry.csv")
    fits = [r for r in registry if r["record"].startswith("fit") and r["status"] == "completed"]
    minutes = sum(float(r["target_training_time"]) for r in fits) / 60
    failures = [r for r in registry if r["record"] == "failure"]
    a, b = (gain(p4, c, "matched - legacy") for c in CONDITIONS)
    fa, fb = (gain(p4, c, "matched - legacy", "hf_complex_error") for c in CONDITIONS)
    delta = gain(p4, "with_gap_minus_no_gap", "matched - legacy")
    ds = gain(p4, "with_gap_minus_no_gap", "matched - legacy", "ssim")
    w1, w2 = (gain(p5, c, "wdsr - matched") for c in CONDITIONS)
    t1, t2 = (gain(p5, c, "wdsr - matched", "target_training_time") for c in CONDITIONS)
    report = f"""# Stage 3 · Acquisition modeling and backbone efficiency

## Findings

- **RQ4.** EDSR-Matched minus EDSR-Legacy mean paired PSNR was
  **{a:+.3f} dB** in No Gap and **{b:+.3f} dB** in With Gap. The
  within-subject interaction was **{delta:+.3f} dB**. Mean reductions in
  above-Nyquist complex error were {fa:+.5f} and {fb:+.5f}, respectively.
  The corresponding SSIM interaction was {ds:+.5f}, so the incremental
  matching benefit under a gap depends on the endpoint.
- **RQ5.** WDSR-Matched minus EDSR-Matched mean paired PSNR was
  **{w1:+.3f} dB** in No Gap and **{w2:+.3f} dB** in With Gap.
  The corresponding mean fit-time savings were {t1:+.2f} s and
  {t2:+.2f} s. Positive time values denote faster WDSR.
  WDSR's small No Gap PSNR increase came with longer fitting and
  higher peak GPU memory. With Gap, the mean PSNR change was negative.

These are controlled comparisons on the Stage 1/2 test cohort. The
Gaussian PSF with known parameters tests model matching under simulated
2D multislice acquisition. The WDSR-B-inspired block is compared on
the same output grid and at closely matched parameter and MAC budgets.
The full Slice Gap and ECLARE pipelines use additional components such
as blind profile estimation and native-grid fractional upsampling.

## Outputs and limitations

Completed {len(fits)} GPU fits including six development runs, with
{minutes:.1f} minutes of recorded GPU fit wall time on the RTX 2080 Ti.
There are {len(failures)} failed or interrupted attempts in the run
registry and 64 unique formal measurements. Nyquist indicates the
coarse sampling limit, and the analysis band above it can contain
aliased or leaked signal. Both energy and complex coefficient error
are reported. The anisotropic IXI reference and the deterministic
Gaussian-acquisition model limit generalization to clinical images.

[RQ4 report](RQ4_REPORT.md) · [RQ5 report](RQ5_REPORT.md) ·
[Literature audit](STAGE3_LITERATURE.md) · [Protocol](STAGE3_PROTOCOL.md) ·
[Unified measurements](../results/stage3_per_subject.csv) ·
[Spectral metrics](../results/stage3_spectral_metrics.csv) ·
[Run registry](../results/stage3_experiment_registry.csv) ·
[Figures and provenance](STAGE3_FIGURES.md) ·
[Final empirical report](EMPIRICAL_STUDY_FINAL_REPORT.md)
"""
    (REPORTS / "STAGE3_REPORT.md").write_text(report, encoding="utf-8")


def final_report(p4, p5):
    r1 = read_csv(RESULTS / "RQ1_paired_comparison.csv")
    r2 = read_csv(RESULTS / "RQ2_paired_comparison.csv")
    r3 = read_csv(RESULTS / "RQ3_paired_comparison.csv")
    prior1 = {r["comparison"]: float(r["mean_diff"]) for r in r1 if r["metric"] == "psnr"}
    prior2 = {(r["scale"], r["contrast"], r["metric"]): float(r["mean_improvement"]) for r in r2}
    prior3 = {(r["contrast"], r["metric"]): float(r["mean_improvement"]) for r in r3}
    u, v = "matched - legacy", "wdsr - matched"
    a, b = (gain(p4, c, u) for c in CONDITIONS)
    w1, w2 = (gain(p5, c, v) for c in CONDITIONS)
    narrow = gain(p4, "with_gap_minus_no_gap", u)
    t1, t2 = (gain(p5, c, v, "target_training_time") for c in CONDITIONS)
    text = f"""# Learning from the Image Itself
## An Empirical Study of Self-Supervised MRI Super-Resolution

### Abstract

Self-supervised MRI super-resolution can use the better resolved planes
of a single scan to construct internal training pairs. We studied the
conditions under which that strategy improves restoration on eight
IXI-T1 test scans. The experiments isolate learning strategy, simulated
degradation factor, frequency-domain loss, forward-model matching and
residual-block architecture. Target adaptation improved mean PSNR
by {prior1['Adapted - Frozen']:+.3f} dB over the frozen source model at
r=2 and {prior2['4','adapted - frozen','psnr']:+.3f} dB at r=4.
Haar and Fourier losses produced small, mixed changes. Under simulated
No Gap and With Gap slice acquisitions, matched versus legacy EDSR
changed mean PSNR by {a:+.3f} and {b:+.3f} dB, respectively.
Replacing matched EDSR residual blocks with WDSR-B-inspired blocks
changed mean PSNR by {w1:+.3f} and {w2:+.3f} dB.

### Introduction

Internal learning reduces dependence on paired external training data,
but its training and deployment distributions differ by anatomical
plane and acquisition process. SMORE makes this cross-plane relationship
explicit. Follow-up studies extended it to independently model slice
thickness and spacing, explored frequency supervision, and combined
physical profile estimation and geometry with wide-activation networks.
We test parts of these ideas in controlled comparisons with shared
subjects, output grids and evaluation. [Literature audit](STAGE3_LITERATURE.md)

### Data and methods

The reference data are IXI-T1 with native R spacing near 1.20 mm and
A/S spacing near 0.94 mm after orientation to RAS+. The fixed source,
development and eight target IDs are recorded in the split. RQ1–3 use
simulated 3D Rect × Fermi acquisition. RQ4–5 simulate physically spaced
multislice observations with two Gaussian FWHM settings on the same LR
grid. No Gap uses thickness equal to spacing, and With Gap uses three
quarters of the spacing. Methods share the native output affine.
Patches and internal validation come from the Sinc-interpolated
observation. HR is used for simulation and post-training evaluation.
Results are paired by subject. [Subject split](../configs/subject_split.yaml) ·
[Stage 2 protocol](STAGE2_PROTOCOL.md) · [Stage 3 protocol](STAGE3_PROTOCOL.md)

### Results

| Question | Controlled effect | Mean paired PSNR difference |
|---|---|---|
| RQ1 | Adapted − Frozen, r=2 | {prior1['Adapted - Frozen']:+.3f} dB |
| RQ2 | Adapted − Frozen, r=4 | {prior2['4','adapted - frozen','psnr']:+.3f} dB |
| RQ3 | Haar and Fourier versus spatial L1, r=2 | {prior3['wavelet - adapted','psnr']:+.3f} and {prior3['fourier - adapted','psnr']:+.3f} dB |
| RQ4 | Matched − Legacy, No Gap and With Gap | {a:+.3f} and {b:+.3f} dB |
| RQ5 | WDSR − matched EDSR, No Gap and With Gap | {w1:+.3f} and {w2:+.3f} dB |

**RQ1.** Scratch improved mean PSNR over Sinc by
{prior1['Scratch - Sinc']:+.3f} dB. Frozen improved it by
{prior1['Frozen - Sinc']:+.3f} dB. Target adaptation improved over Frozen
for all eight targets at r=2 and matched-budget pretraining improved
over Scratch. This distinguishes the value of target adaptation from
the improvement already delivered by a transferred network. [RQ1 results](RQ1_REPORT.md)

**RQ2.** Mean incremental adaptation PSNR decreased by
{abs(prior2['4-2','adapted - frozen','psnr']):.3f} dB, while SSIM gain
increased. A higher r changes which frequencies are available and
also changes the interpolation baseline. The paired gain and its
metric dependence are more informative than the absolute drop in
reconstruction quality across scales. [RQ2 results](RQ2_REPORT.md)

**RQ3.** Frequency-domain losses shifted mean spatial scores by small
amounts. Missing-band energy rose and complex error fell slightly on
average, with mixed participant-level changes. Amplitude alone cannot
establish correct recovery of reference detail. [RQ3 results](RQ3_REPORT.md)

**RQ4.** The PSNR interaction of matching with the presence of a gap was
{narrow:+.3f} dB. This compares the contrast between both EDSR arms in one
condition to the same contrast in the other. Profile choice, sampling and
regridding move together in the matched pseudo-acquisition, so attribution
to a single operation requires a separate factorial comparison. The other
metrics and paired case examples characterize the variability. [RQ4 results](RQ4_REPORT.md)

**RQ5.** At the same number of updates, an architecture comparison should
report accuracy alongside latency and memory. Mean WDSR fit-time savings
were {t1:+.2f} s in No Gap and {t2:+.2f} s in With Gap, with positive
values favoring WDSR. Closely matched theoretical MACs do not guarantee
similar wall-clock behavior when feature-map sizes differ. Validation
curves use identical held-slice matched pairs. [RQ5 results](RQ5_REPORT.md)

### Discussion

The controlled comparisons show why acquisition, fidelity metric and
network workload matter when judging SMORE follow-ups. Internal
adaptation has a measurable marginal benefit under the 3D simulation,
but its magnitude changes with degradation and metric. A spectral prior
can change coefficients without producing similar gains in spatial
criteria. Forward matching tests a different hypothesis: whether the
cross-plane inverse problem benefits from physically appropriate
pseudo-acquisition. The architecture test further separates the
importance of the learning data from the cost of processing them.
Published Slice Gap and ECLARE improvements combine multiple components
and broader data settings. The local known-profile experiment and
same-grid architecture ablation provide narrower evidence.

### Limitations and reproducibility

The eight targets are a small, reused research cohort. The IXI reference
is anisotropic, and the simulated Gaussian lacks the full slice
selection response of an actual scanner. The above-Nyquist spectral
region is an analysis band in the presence of aliasing and leakage.
The study uses one training budget, one hardware platform and
single-direction inference. It does not establish diagnostic safety.
Stage 3 preserves prior results and records the configurations, hashes,
logs and fit checkpoints needed to inspect every new run. [Experiment
commands](../README.md) · [Stage 3 report](STAGE3_REPORT.md) ·
[Summary figure](../figures/stage3/fig06_five_research_questions.pdf)
"""
    (REPORTS / "EMPIRICAL_STUDY_FINAL_REPORT.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq4-only", action="store_true")
    args = parser.parse_args()
    p4 = rq4_report()
    if not args.rq4_only:
        p5 = rq5_report()
        stage_report(p4, p5)
        final_report(p4, p5)


if __name__ == "__main__":
    main()
