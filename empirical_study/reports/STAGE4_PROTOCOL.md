# Stage 4 protocol · Independent IXI-T1 validation

Frozen before validation on 3 December 2026. Historical baseline
`484bb723803166364942b0f922d9a004dbbee10c`. The machine-readable lock
records SHA-256 digests of the cohort, historical tables, configuration,
source checkpoints and the experiment implementation.
[Frozen lock](../configs/stage4_frozen.json)

## Cohort and acquisition

The eight original test subjects retain their exploratory role. The primary
validation cohort comprises 24 previously unused subjects, eight each from
Hammersmith, Guy's and the Institute of Psychiatry. Place one subject in
one cohort by the numeric IXI identifier. Exclude subjects mentioned in
tracked historical experiment patches or present in pre-existing local
raw files, prepared images, results, checkpoints or logs. Excluding all
previously downloaded files also conservatively excludes two scans with
no recorded prior evaluation. The original source and three development
subjects retain their previous roles.

Index the complete IXI-T1 archive, accept unique filenames and identify
centers from the HH, Guys and IOP tags. The download used the MONAI
tutorial mirror after the official endpoint proved slow. The archive
length matches the official byte count. All 24 overlapping local original
files were verified byte-for-byte by SHA-256. Use the published IXI
attribution and CC BY-SA 3.0 terms.
[Official IXI dataset](https://brain-development.org/ixi-dataset/) ·
[MONAI download provenance](https://colab.research.google.com/github/Project-MONAI/tutorials/blob/main/modules/public_datasets.ipynb)

Sort names by numeric subject ID then shuffle each center with Python
`random.Random(20261203)`. Use its full shuffled order for replacements.
Require a readable 3D NIfTI, finite positive spacing, finite nonsingular
affine, canonical RAS+, an even R length, finite nonconstant voxels, and
at least 1,000 foreground voxels with nonzero intensity range. These tests
do not use any reconstruction or method score. Duplicate IDs and unknown
center tags are ineligible for the stratified draw. After exhausting a
stratum, allocate each shortfall to the eligible center with the fewest
selected subjects, breaking ties in HH, Guys, IOP order.
No quota reallocation was needed. Selected file hashes, QC, centers,
and pseudonyms are in the manifest. The local map and full candidate
order live under `data/stage4/cohort.json`.

Source A is the original Guy's scan. Choose B from HH and C from IOP
using their next QC-passing reserve candidates, keeping them out of
validation and development. Source targets are four per center, drawn
independently from the frozen validation cohort with seed 20261204.
The source fit uses 3,000 updates and seed 42, and the target fits keep
the historical seed derived from the original IXI filename and 2,000
updates. Each source provides one frozen inference and one adapted fit
per target. The locked matrix maps Source A and common Sinc/Scratch
back to their primary validation runs.

## Matrix and replication

| Question | New-cohort method evaluations | Unique additional fits | Shared evaluations | Estimated fit hours | Estimated output GB |
|---|---:|---:|---:|---:|---:|
| RQ1, r=2 | 96 | 48 | 0 | 0.41 | 3.43 |
| RQ2, r=2 and r=4 | 192 | 48 | 96 from RQ1 | 0.42 | 3.89 |
| RQ3, r=2 L1/Haar/Fourier | 72 | 48 | 24 from RQ1 | 0.51 | 2.31 |
| RQ4, each Gaussian acquisition | 144 | 96 | 0 | 0.87 | 6.19 |
| RQ5, each Gaussian acquisition | 144 | 48 | 96 from RQ4 | 0.55 | 2.30 |
| Total unique Task B | 432 | 288 | 216 | 2.76 | 18.12 |
| Source supplement | 72 | 26, including 2 source fits | 24 from RQ1 | 0.20 | ≈2 |

The main budget multiplies the eight-person observed fit times and
reconstruction/checkpoint bytes by three. It assigns shared methods
to their first question. The additional source estimate uses the
historical r=2 fit timings and artifact sizes. Storage totals are
planning figures and exclude the source tar, coarse LR and logs.

The historical RQ5 result table includes Sinc as a shared reference.
There are 144 unique original reconstructions. The plan reads actual
per-subject tables and cross-checks the method/condition keys, per-cell
configuration and shared run lineage. The Stage 1 RQ1 r=2 config and
Stage 2 r=4 config retain the historical source files. The frozen RQ3
weights, Stage 3 acquisition specs, reference handling and code are
verified before running. The source/target authorization list is scoped
to the frozen Stage 4 role for each run. All model and optimization fields
remain those of their corresponding historical recipe.

The historical report's scale-specific boundary handling, foreground
evaluation settings and spectral frequency normalization are carried
forward. RQ2 uses the r=2 Sinc foreground intensity scale for both
spectra. The two Stage 3 PSFs use the same slice center geometry per
subject. Legacy and Matched initialize from the same EDSR weights.
Frozen, Adapted, Haar and Fourier share the source weights within their
applicable observations. RQ4 and RQ5 keep the native reference affine.
The RQ1 acquisition routine records the derived Sinc file hash. Stages
2 and 3 additionally record their coarse LR NIfTI hashes.
[Stage 1 protocol](../EXPERIMENT_PROTOCOL.md) ·
[Stage 2 protocol](STAGE2_PROTOCOL.md) · [Stage 3 protocol](STAGE3_PROTOCOL.md)

Only the existing development subject is used for the 12-step smoke
grid. Its timing is a startup and memory check. The historical mean fit
times over the 12 unique fit arms total 413.9 seconds per target. The
24 targets therefore imply about 2.76 hours of fit time, excluding setup,
I/O, evaluation and the supplement. Allow approximately 25 GB for the source
archive, prepared images, reconstructions, checkpoints and logs.
Run validation sequentially or select a batch of frozen aliases in one
process. Logs and atomic artifacts support retries with unchanged inputs.
Report persistent failures and use available pairs without replacing
subjects. Device time uses the existing CUDA-synchronized inference
routine with batch size four, no explicit warm-up, timed transfers and
forward passes excluding NIfTI loading/writing. Fit timing includes
scheduled internal validation and checkpoint writes, and excludes initial
dataset materialization. GPU memory is peak allocated MiB. Time comparisons
are reported by cohort and environment.

### Timing incident

On 5 December at 14:01:05 Shanghai time, Windows recorded a system
resume event. The N14 With Gap Matched EDSR fit recorded 19.074 s at
step 1,200 and 147,806.611 s at step 1,400. Validation continued through
step 2,000. The raw 147,812.6 s fit duration is kept in the run log and
participant table. All accuracy, inference-time and memory values remain
eligible. The N14 Matched and WDSR fits are omitted together from the
With Gap fit-time summary and panel. There is no subtraction or guessed
replacement time. The statistics protocol for reconstruction outcomes
and the locked subject list are unaffected.

The N20 No Gap WDSR fit hit Windows error 5 while atomically replacing
`resume.pt` at step 1,600. The last durable checkpoint was verified at
step 1,400. The retry uses the original run ID and the same frozen
recipe, starting from that durable checkpoint. Keep the failure JSON
and original pipeline log. Omit this target's two No Gap fit durations
from timing summaries because the WDSR run was interrupted.
[Timing exclusions](../results/stage4_timing_exclusions.csv)

## Statistical plan

Primary PSNR family of ten paired contrasts includes two learning-strategy
effects at r=2, the r=4 minus r=2 adaptation interaction, two loss arms
versus L1, two Matched versus Legacy effects and their interaction, and the
two WDSR versus Matched EDSR effects. The matrix retains the exact members of
every contrast. Other comparisons and metrics are auxiliary. Show original
8, new 24 and combined 32 separately. Show center-specific descriptive
results for the new cohort.

One score per subject and contrast enters the primary statistics. Form
interactions per subject before inference. Report mean and median differences
with 95% percentile CIs from 10,000 subject bootstrap draws, seed 20261205.
For each cohort and metric report valid pairs, mean, sample SD, median and
quartiles. Use a two-sided SciPy Wilcoxon signed-rank test, dropping zero
differences after rounding to 12 decimal places and using average ranks
for ties. SciPy 1.17.1's `auto` rule selects exact when there are no ties
or zero differences at these sample sizes, permutation for small tied
samples, and asymptotic otherwise. Report two-sided exact binomial sign
tests as sensitivity checks.
Use Holm correction only for the ten new-cohort primary PSNR contrasts.
Positive raw differences indicate a larger metric value. Improvement counts
and rank-biserial signs reverse for HFEN and spectral errors. Prespecified
ties are absolute differences at most 10^-6 dB for PSNR and 10^-8 for the
other metrics. These thresholds describe numerical ties; no equivalence
claim or clinical threshold is implied.

Source summaries use the target for each paired value. Average applicable
effects within each target before pooled inference, and report the
within-target range across the three fixed sources.

## Run from the repository root

The lock hashes the actual file bytes from the Windows worktree. Git
can change newline encoding on checkout. For a fresh copy, check that
the frozen script, configuration and historical table bytes match the
lock. If newline conversion is the only difference, the following
restores the measured representation in the fresh copy. It only
writes a candidate if its SHA-256 already matches the recorded digest.

```powershell
@'
import hashlib
import json
from pathlib import Path

lock = json.loads(Path("empirical_study/configs/stage4_frozen.json").read_bytes())
files = {
    **lock["stage_code_sha256"],
    **{f"empirical_study/configs/{p}": h for p, h in lock["configuration_sha256"].items()},
    **{f"empirical_study/results/{p}": h for p, h in lock["historical_results_sha256"].items()},
}
for filename, expected in files.items():
    path = Path(filename)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        continue
    lf = raw.replace(b"\r\n", b"\n")
    for version in (lf, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(version).hexdigest() == expected:
            path.write_bytes(version)
            break
    else:
        raise ValueError(f"Frozen bytes differ beyond newline encoding: {filename}")
'@ | python -
```

Then run the experiment and verification entry points.

```powershell
python -m empirical_study.scripts.prepare_stage4 --archive data/stage4/IXI-T1-monai.tar
python -m empirical_study.scripts.run_stage4 --phase plan
python -m empirical_study.scripts.run_stage4 --phase pilot
python -m empirical_study.scripts.run_stage4 --phase validation
python -m empirical_study.scripts.analyze_stage4
python -m empirical_study.scripts.run_stage4 --phase supplement
python -m empirical_study.scripts.analyze_stage4
python -m empirical_study.scripts.figures_stage4
python -m empirical_study.scripts.report_stage4
python -m empirical_study.scripts.audit_stage4
```

Private cohort mapping, raw and derived MRI volumes and checkpoints stay
local. The manuscript should interpret the 24 new subjects as held-out
validation, the 32 as a combined description, and center results as
exploratory IXI site comparisons.
