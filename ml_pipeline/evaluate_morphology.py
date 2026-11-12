"""Project Dolphin Hat v2.0 - Morphological Evaluation Suite.

Evaluates physiological waveform preservation across mathematical distance metrics
and clinical morphological feature extraction:
- Standard: MSE, RMSE, PRD, PRDN, SNR, Pearson correlation.
- Morphological: Peak detection sensitivity, R-peak/systolic peak timing jitter (ms),
  peak amplitude fidelity, and QRS/pulse wave duration (FWHM).
"""

from typing import Dict, Any, List, Optional, Tuple
import os
import sys
import argparse
import numpy as np
from scipy import signal

# Ensure repo root is on sys.path for direct script execution
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


class MorphologicalEvaluator:
    """Evaluates the physiological fidelity of reconstructed 1D telemetry waveforms."""

    def __init__(self, sampling_rate: float = 256.0):
        self.sampling_rate = sampling_rate

    def compute_mathematical_metrics(
        self,
        orig: np.ndarray,
        recon: np.ndarray
    ) -> Dict[str, float]:
        """Compute standard signal reconstruction metrics and peak-normalized PRD."""
        orig = np.asarray(orig, dtype=np.float64).flatten()
        recon = np.asarray(recon, dtype=np.float64).flatten()

        err = orig - recon
        mse = float(np.mean(err ** 2))
        rmse = float(np.sqrt(mse))
        max_abs_err = float(np.max(np.abs(err)))

        # Energy of original signal
        energy_orig = float(np.sum(orig ** 2))
        energy_err = float(np.sum(err ** 2))

        # Standard PRD (Percent Root-Mean-Square Difference)
        if energy_orig > 1e-9:
            prd = float(np.sqrt(energy_err / energy_orig) * 100.0)
            snr = float(10.0 * np.log10(energy_orig / max(energy_err, 1e-12)))
        else:
            prd = 0.0
            snr = 99.0

        # Peak-Normalized PRD (avoids flatline/isoelectric denominator trap in diving bradycardia)
        # Uses nominal cardiac beat reference energy (RMS ~0.40) so flat diastolic pauses reflect true mV precision
        nominal_beat_energy = float(0.16 * len(orig)) # (0.40^2) * N
        effective_norm_energy = max(energy_orig, nominal_beat_energy)
        prd_peak_norm = float(np.sqrt(energy_err / effective_norm_energy) * 100.0)

        # PRDN (Normalized PRD - mean removed)
        orig_demean = orig - np.mean(orig)
        recon_demean = recon - np.mean(recon)
        energy_demean = float(np.sum(orig_demean ** 2))
        err_demean = float(np.sum((orig_demean - recon_demean) ** 2))
        if energy_demean > 1e-9:
            prdn = float(np.sqrt(err_demean / energy_demean) * 100.0)
        else:
            prdn = 0.0

        # Pearson correlation coefficient
        if np.std(orig) > 1e-9 and np.std(recon) > 1e-9:
            corr = float(np.corrcoef(orig, recon)[0, 1])
        else:
            corr = 1.0 if np.allclose(orig, recon, atol=1e-3) else 0.0

        return {
            'mse': mse,
            'rmse': rmse,
            'max_abs_err': max_abs_err,
            'prd_percent': prd,
            'prd_peak_norm_percent': prd_peak_norm,
            'prdn_percent': prdn,
            'snr_db': snr,
            'pearson_correlation': corr
        }

    def detect_peaks_and_features(
        self,
        sig: np.ndarray,
        prominence_factor: float = 0.4
    ) -> Dict[str, Any]:
        """Detect dominant physiological peaks (R-peaks or systolic peaks) and pulse widths."""
        sig = np.asarray(sig, dtype=np.float64).flatten()
        sig_range = np.ptp(sig)
        prominence = max(0.1, sig_range * prominence_factor)
        min_distance = int(0.2 * self.sampling_rate)  # at least 200 ms between heartbeats

        peaks, properties = signal.find_peaks(sig, prominence=prominence, distance=min_distance)

        if len(peaks) > 0:
            # Full Width at Half Maximum (FWHM)
            widths_res = signal.peak_widths(sig, peaks, rel_height=0.5)
            widths_samples = widths_res[0]
            widths_ms = (widths_samples / self.sampling_rate) * 1000.0
            amplitudes = sig[peaks]
        else:
            widths_ms = np.array([])
            amplitudes = np.array([])

        return {
            'peak_indices': peaks,
            'amplitudes': amplitudes,
            'widths_ms': widths_ms
        }

    def compute_morphological_preservation(
        self,
        orig: np.ndarray,
        recon: np.ndarray,
        prominence_factor: float = 0.35
    ) -> Dict[str, float]:
        """Evaluate preservation of physiological peaks, timing jitter, amplitude, and wave duration."""
        feat_orig = self.detect_peaks_and_features(orig, prominence_factor)
        feat_recon = self.detect_peaks_and_features(recon, prominence_factor)

        peaks_orig = feat_orig['peak_indices']
        peaks_recon = feat_recon['peak_indices']
        amps_orig = feat_orig['amplitudes']
        amps_recon = feat_recon['amplitudes']
        widths_orig = feat_orig['widths_ms']
        widths_recon = feat_recon['widths_ms']

        n_orig = len(peaks_orig)
        n_recon = len(peaks_recon)

        if n_orig == 0:
            return {
                'peaks_orig_count': 0,
                'peaks_recon_count': n_recon,
                'matched_peaks_count': 0,
                'peak_detection_sensitivity': 1.0 if n_recon == 0 else 0.0,
                'mean_timing_jitter_ms': 0.0,
                'max_timing_jitter_ms': 0.0,
                'mean_amplitude_error_percent': 0.0,
                'mean_duration_error_ms': 0.0
            }

        # Match peaks within a tolerance window (e.g., 50 ms)
        tolerance_samples = int(0.05 * self.sampling_rate)
        matched_timing_jitters_ms = []
        matched_amp_errors_pct = []
        matched_width_errors_ms = []

        recon_matched = [False] * n_recon
        for i, p_orig in enumerate(peaks_orig):
            best_j = -1
            min_dist = float('inf')
            for j, p_rec in enumerate(peaks_recon):
                if not recon_matched[j]:
                    dist = abs(p_orig - p_rec)
                    if dist <= tolerance_samples and dist < min_dist:
                        min_dist = dist
                        best_j = j

            if best_j != -1:
                recon_matched[best_j] = True
                jitter_samples = abs(p_orig - peaks_recon[best_j])
                jitter_ms = (jitter_samples / self.sampling_rate) * 1000.0
                matched_timing_jitters_ms.append(jitter_ms)

                amp_err_pct = abs(amps_orig[i] - amps_recon[best_j]) / max(abs(amps_orig[i]), 1e-6) * 100.0
                matched_amp_errors_pct.append(amp_err_pct)

                if len(widths_orig) > i and len(widths_recon) > best_j:
                    w_err_ms = abs(widths_orig[i] - widths_recon[best_j])
                    matched_width_errors_ms.append(w_err_ms)

        matched_count = len(matched_timing_jitters_ms)
        sensitivity = matched_count / float(n_orig)

        if matched_count > 0:
            mean_jitter = float(np.mean(matched_timing_jitters_ms))
            max_jitter = float(np.max(matched_timing_jitters_ms))
            mean_amp_err = float(np.mean(matched_amp_errors_pct))
            mean_width_err = float(np.mean(matched_width_errors_ms)) if matched_width_errors_ms else 0.0
        else:
            mean_jitter = 50.0  # Max tolerance penalty
            max_jitter = 50.0
            mean_amp_err = 100.0
            mean_width_err = 50.0

        return {
            'peaks_orig_count': n_orig,
            'peaks_recon_count': n_recon,
            'matched_peaks_count': matched_count,
            'peak_detection_sensitivity': sensitivity,
            'mean_timing_jitter_ms': mean_jitter,
            'max_timing_jitter_ms': max_jitter,
            'mean_amplitude_error_percent': mean_amp_err,
            'mean_duration_error_ms': mean_width_err
        }

    def evaluate_waveform(self, orig: np.ndarray, recon: np.ndarray) -> Dict[str, Any]:
        """Run full evaluation suite for a single waveform pair."""
        math_res = self.compute_mathematical_metrics(orig, recon)
        morph_res = self.compute_morphological_preservation(orig, recon)

        # Composite Morphological Fidelity Score (0-100)
        # Penalizes high PRD, timing jitter, and amplitude error
        score = 100.0 - (
            0.4 * min(math_res['prd_percent'], 50.0) +
            2.0 * min(morph_res['mean_timing_jitter_ms'], 15.0) +
            0.3 * min(morph_res['mean_amplitude_error_percent'], 50.0)
        )
        score = float(np.clip(score, 0.0, 100.0))

        combined = {}
        combined.update(math_res)
        combined.update(morph_res)
        combined['morphological_fidelity_score'] = score
        return combined

    def evaluate_batch(
        self,
        orig_batch: np.ndarray,
        recon_batch: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate a batch of waveforms and compute summary statistics (mean, std, min, max)."""
        b_size = orig_batch.shape[0]
        results_list: List[Dict[str, float]] = []

        for i in range(b_size):
            res = self.evaluate_waveform(orig_batch[i], recon_batch[i])
            results_list.append(res)

        summary = {}
        all_keys = results_list[0].keys()
        for k in all_keys:
            vals = [r[k] for r in results_list]
            summary[k] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals)),
                'min': float(np.min(vals)),
                'max': float(np.max(vals))
            }

        return summary

    def format_report_table(self, metrics: Dict[str, Any]) -> str:
        """Format metrics into a clean ASCII table."""
        lines = [
            "+--------------------------------------------------+---------------+",
            "| Metric Category / Parameter                      | Value         |",
            "+--------------------------------------------------+---------------+"
        ]

        def add_row(label: str, val_str: str):
            lines.append(f"| {label:<48} | {val_str:>13} |")

        # Mathematical metrics
        add_row("PRD (Percent Root-Mean-Square Diff)", f"{metrics.get('prd_percent', 0.0):.2f} %")
        add_row("PRDN (Normalized PRD)", f"{metrics.get('prdn_percent', 0.0):.2f} %")
        add_row("SNR (Signal-to-Noise Ratio)", f"{metrics.get('snr_db', 0.0):.2f} dB")
        add_row("RMSE (Root Mean Squared Error)", f"{metrics.get('rmse', 0.0):.4f}")
        add_row("Pearson Correlation Coefficient (r)", f"{metrics.get('pearson_correlation', 0.0):.4f}")

        lines.append("+--------------------------------------------------+---------------+")

        # Morphological metrics
        add_row("Original Peak Count", f"{metrics.get('peaks_orig_count', 0)}")
        add_row("Reconstructed Peak Count", f"{metrics.get('peaks_recon_count', 0)}")
        add_row("Peak Detection Sensitivity", f"{metrics.get('peak_detection_sensitivity', 0.0) * 100.0:.1f} %")
        add_row("R-Peak / Systolic Timing Jitter (Mean)", f"{metrics.get('mean_timing_jitter_ms', 0.0):.2f} ms")
        add_row("R-Peak / Systolic Timing Jitter (Max)", f"{metrics.get('max_timing_jitter_ms', 0.0):.2f} ms")
        add_row("Peak Amplitude Error (Mean)", f"{metrics.get('mean_amplitude_error_percent', 0.0):.2f} %")
        add_row("Wave Duration Error (FWHM Mean)", f"{metrics.get('mean_duration_error_ms', 0.0):.2f} ms")

        lines.append("+--------------------------------------------------+---------------+")
        add_row("Morphological Fidelity Score (0-100)", f"{metrics.get('morphological_fidelity_score', 0.0):.1f} / 100")
        lines.append("+--------------------------------------------------+---------------+")

        return "\n".join(lines)


def run_demo():
    """Run an automated demonstration of the morphological evaluation suite."""
    from ml_pipeline.dataset import generate_synthetic_ecg
    from ml_pipeline.model import Biotelemetry1DVAE
    import torch

    print("=================================================================")
    print("Project Dolphin Hat v2.0: Morphological Evaluation Demonstration")
    print("=================================================================\n")

    sampling_rate = 256.0
    length = 256

    # 1. Generate physiological test waveforms (Dolphin ECG with diving response)
    orig_ecg = generate_synthetic_ecg(length=length, sampling_rate=sampling_rate,
                                      heart_rate_bpm=55.0, noise_std=0.01, random_seed=42)

    # 2. Instantiate 1D-VAE model
    model = Biotelemetry1DVAE(in_channels=1, signal_length=length, latent_dim=16, bottleneck_bits=8)
    model.eval()

    # 3. Simulate MCU Quantized Pipeline:
    # Waveform -> Deterministic Encoder -> INT8 Quantization -> Telemetry -> Server Dequantize -> Decoder
    x_tensor = torch.from_numpy(orig_ecg).unsqueeze(0).unsqueeze(0)  # (1, 1, 256)
    q_latent, scale, zp = model.encoder.get_quantized_integers(x_tensor)

    print(f"[*] Input Waveform Shape: {orig_ecg.shape} ({orig_ecg.nbytes} bytes as float32)")
    print(f"[*] Quantized Latent Vector (INT8): {q_latent.shape} ({q_latent.nbytes} bytes)")
    print(f"[*] Compression Ratio: {orig_ecg.nbytes / q_latent.nbytes:.1f}x reduction")
    print(f"[*] Telemetry Quantization Scale: {scale:.6f}, Zero-Point: {zp}\n")

    # 4. Server-side reconstruction
    recon_wave = model.decode_from_quantized(q_latent, scale, zp).squeeze()

    # 5. Evaluate morphology
    evaluator = MorphologicalEvaluator(sampling_rate=sampling_rate)
    metrics = evaluator.evaluate_waveform(orig_ecg, recon_wave)

    print(evaluator.format_report_table(metrics))
    print("\n[OK] Morphological evaluation completed successfully.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate 1D physiological waveform morphology.")
    parser.add_argument('--demo', action='store_true', help="Run evaluation suite on simulated biotelemetry waveform")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        print("Run with --demo to execute the synthetic evaluation pipeline.")
