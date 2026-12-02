"""Measure complex spectral recovery on the native physical R-frequency grid."""

import numpy as np
from scipy.signal.windows import tukey

from empirical_study.scripts import rq1_common as rq
from empirical_study.scripts.eval_rq1 import write_csv
from empirical_study.scripts.prepare_stage2 import R4_MANIFEST
from empirical_study.scripts.stage2_common import RESULTS, read_csv
from src.dataset import load_mri
from src.metrics import brain_mask
from src.self_supervised_dataset import _foreground_scale


def spectrum(volume, window, scale):
    length = volume.shape[0]
    signal = np.asarray(volume, dtype=np.float32) * (window / scale)[:, None, None]
    return np.fft.rfft(signal, axis=0, norm="forward").reshape(length // 2 + 1, -1)


def band_measures(reference, reconstruction, freq, cutoff, length):
    """One-sided FFT energy uses the corresponding two-sided multiplicity."""
    weights = np.full(len(freq), 2.0)
    weights[0] = 1
    if length % 2 == 0:
        weights[-1] = 1
    hf = freq > cutoff + 1e-10
    lo = ~hf
    ref_power = np.sum((reference.real ** 2 + reference.imag ** 2), axis=1, dtype=np.float64)
    pred_power = np.sum((reconstruction.real ** 2 + reconstruction.imag ** 2), axis=1, dtype=np.float64)
    difference = reconstruction - reference
    error = np.sum((difference.real ** 2 + difference.imag ** 2), axis=1, dtype=np.float64)
    magnitude_error = np.sum((np.abs(reconstruction) - np.abs(reference)) ** 2, axis=1, dtype=np.float64)

    def total(x, band):
        return float(np.dot(x[band], weights[band]))

    high_ref = max(total(ref_power, hf), 1e-20)
    high_pred = total(pred_power, hf)
    coherence = (high_pred + high_ref - total(error, hf)) / (
        2 * max(np.sqrt(high_pred * high_ref), 1e-20))
    return {
        "hf_complex_error": np.sqrt(total(error, hf) / high_ref),
        "hf_magnitude_error": np.sqrt(total(magnitude_error, hf) / high_ref),
        "hf_energy_ratio": high_pred / high_ref,
        "hf_energy_relative_error": abs(high_pred / high_ref - 1),
        "hf_real_coherence": coherence,
        "observed_complex_error": np.sqrt(total(error, lo) / max(total(ref_power, lo), 1e-20)),
    }


def residual_terms(ref, sinc, pred, mask):
    truth = ref[mask].astype(np.float64) - sinc[mask]
    residual = pred[mask].astype(np.float64) - sinc[mask]
    energy = np.mean(residual ** 2)
    alignment = np.mean(residual * truth)
    direct = np.mean((residual - truth) ** 2) - np.mean(truth ** 2)
    if not np.isclose(direct, energy - 2 * alignment, rtol=1e-10, atol=1e-10):
        raise ArithmeticError("Residual decomposition disagrees with direct MSE")
    return {
        "residual_energy": energy, "residual_alignment": alignment, "mse_delta_vs_sinc": direct,
        "residual_cosine": alignment / max(np.sqrt(energy * np.mean(truth ** 2)), 1e-20),
    }


def checked_volume(path, digest, hr):
    file = rq.project_path(path)
    if rq.sha256_file(file) != digest:
        raise ValueError(f"Spectral input changed: {path}")
    vol = load_mri(file, canonical=True)
    if vol.data.shape != hr.data.shape or not np.allclose(vol.affine, hr.affine, rtol=0, atol=1e-5):
        raise ValueError(f"Spectral grid differs from reference: {path}")
    return vol.data


def main():
    rq2 = read_csv(RESULTS / "RQ2_per_subject.csv")
    rq3 = read_csv(RESULTS / "RQ3_per_subject.csv")
    r2_manifest = rq.read_json(RESULTS / "lr_manifest.json")["subjects"]
    r4_manifest = rq.read_json(R4_MANIFEST)["subjects"]
    rows = rq2 + [row for row in rq3 if row["method"] in ("wavelet", "fourier")]
    grouped = {}
    for row in rows:
        grouped.setdefault((row["subject_id"], int(row["scale"])), {})[row["method"]] = row

    measures, profiles = [], []
    for (subject, scale), methods in sorted(grouped.items()):
        ref_path = rq.hr_path_for(subject)
        reference_source = r2_manifest[subject]["source_sha256"]
        if rq.sha256_file(ref_path) != reference_source:
            raise ValueError(f"Spectral reference hash differs: {subject}")
        hr = load_mri(ref_path, canonical=True)
        ref = hr.data
        r2meta = r2_manifest[subject]
        r2sinc = checked_volume(r2meta["g_path"], r2meta["g_sha256"], hr)
        normalizer = _foreground_scale(r2sinc)
        spacing = hr.voxel_spacing[0]
        manifest = r4_manifest[subject] if scale == 4 else r2meta
        cutoff = manifest.get("cutoff_cycles_mm", 1 / (2 * manifest["r"] * manifest["spacing_mm"][0])
                              if scale == 2 else 0)
        n = ref.shape[0]
        frequency = np.fft.rfftfreq(n, d=spacing)
        window = tukey(n, alpha=0.25).astype(np.float32)
        mask = brain_mask(ref)
        sinc_row = methods["sinc"]
        sinc = r2sinc if scale == 2 else checked_volume(
            sinc_row["reconstruction_path"], sinc_row["reconstruction_sha256"], hr,
        )
        reference = spectrum(ref, window, normalizer)
        print(f"[spectrum] {subject} r={scale}, cutoff {cutoff:.4f} cycles/mm", flush=True)
        for method, row in {"hr": {}, **methods}.items():
            image = ref if method == "hr" else sinc if method == "sinc" else checked_volume(
                row["reconstruction_path"], row["reconstruction_sha256"], hr,
            )
            transformed = reference if method == "hr" else spectrum(image, window, normalizer)
            geometry = {"subject_id": subject, "scale": scale, "method": method,
                        "r_spacing_mm": spacing, "cutoff_cycles_mm": cutoff,
                        "r_length": n, "tukey_alpha": 0.25, "intensity_scale_from_r2_lr": normalizer}
            measures.append({
                **geometry, "run_id": row.get("run_id", ""), "config_id": row.get("config_id", ""),
                **band_measures(reference, transformed, frequency, cutoff, n),
                **residual_terms(ref, sinc, image, mask),
            })
            amplitude = np.sqrt(np.mean(abs(transformed) ** 2, axis=1, dtype=np.float64))
            profiles.extend({"subject_id": subject, "scale": scale, "method": method,
                             "cutoff_cycles_mm": cutoff, "frequency_cycles_mm": f,
                             "rms_amplitude": a} for f, a in zip(frequency, amplitude))
    write_csv(RESULTS / "frequency_metrics.csv", measures)
    write_csv(RESULTS / "frequency_profiles.csv", profiles)


if __name__ == "__main__":
    main()
