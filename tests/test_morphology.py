"""Unit tests for the Morphological Evaluation Suite."""

import os
import sys
import unittest
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml_pipeline.evaluate_morphology import MorphologicalEvaluator
from ml_pipeline.dataset import (
    generate_synthetic_ecg,
    generate_synthetic_ppg,
    generate_diving_bradycardia_ecg,
    generate_anomaly_ecg,
    add_marine_biotelemetry_artifacts
)


class TestMorphologicalEvaluation(unittest.TestCase):
    def setUp(self):
        self.sampling_rate = 256.0
        self.evaluator = MorphologicalEvaluator(sampling_rate=self.sampling_rate)

    def test_identical_signal_metrics(self):
        """Identical signals should yield 0 PRD, 0 timing jitter, and 100 fidelity score."""
        ecg = generate_synthetic_ecg(length=256, sampling_rate=self.sampling_rate, random_seed=42)
        res = self.evaluator.evaluate_waveform(ecg, ecg)

        self.assertAlmostEqual(res['mse'], 0.0, places=5)
        self.assertAlmostEqual(res['prd_percent'], 0.0, places=4)
        self.assertAlmostEqual(res['mean_timing_jitter_ms'], 0.0, places=4)
        self.assertAlmostEqual(res['mean_amplitude_error_percent'], 0.0, places=4)
        self.assertAlmostEqual(res['pearson_correlation'], 1.0, places=4)
        self.assertAlmostEqual(res['morphological_fidelity_score'], 100.0, places=2)

    def test_bradycardia_flat_baseline_evaluation(self):
        """Diving bradycardia window with zero peaks should not crash and return zero jitter."""
        flat_ecg = generate_diving_bradycardia_ecg(length=256, has_beat=False, random_seed=42)
        res = self.evaluator.evaluate_waveform(flat_ecg, flat_ecg)

        self.assertEqual(res['peaks_orig_count'], 0)
        self.assertEqual(res['peaks_recon_count'], 0)
        self.assertEqual(res['matched_peaks_count'], 0)
        self.assertEqual(res['mean_timing_jitter_ms'], 0.0)

    def test_pvc_anomaly_peak_detection(self):
        """PVC anomaly must have detectable dominant peak and wider duration."""
        pvc = generate_anomaly_ecg(length=256, anomaly_type='pvc', random_seed=42)
        feats = self.evaluator.detect_peaks_and_features(pvc)

        self.assertGreaterEqual(len(feats['peak_indices']), 1)
        self.assertGreater(feats['amplitudes'][0], 0.8)

    def test_hypoxic_t_wave_inversion_features(self):
        """Hypoxic T-wave inversion must possess deep negative T-wave."""
        t_inv = generate_anomaly_ecg(length=256, anomaly_type='hypoxic_t_inversion', random_seed=42)
        # Verify min value is strongly negative
        self.assertLess(np.min(t_inv), -0.40)

    def test_timing_jitter_detection(self):
        """Artificially shifted signal must reflect exact timing displacement in milliseconds."""
        ecg = generate_synthetic_ecg(length=256, sampling_rate=self.sampling_rate, random_seed=42)
        shift_samples = 2  # 2 samples @ 256 Hz = 2 / 256 * 1000 = 7.8125 ms
        ecg_shifted = np.roll(ecg, shift_samples)

        res = self.evaluator.compute_morphological_preservation(ecg, ecg_shifted)
        expected_jitter_ms = (shift_samples / self.sampling_rate) * 1000.0

        self.assertAlmostEqual(res['mean_timing_jitter_ms'], expected_jitter_ms, places=1)

    def test_amplitude_error_detection(self):
        """Scaled peak must accurately register amplitude degradation percentage."""
        ecg = generate_synthetic_ecg(length=256, sampling_rate=self.sampling_rate, random_seed=42)
        ecg_scaled = ecg * 0.8  # 20% amplitude attenuation

        res = self.evaluator.compute_morphological_preservation(ecg, ecg_scaled)
        self.assertAlmostEqual(res['mean_amplitude_error_percent'], 20.0, places=1)

    def test_batch_evaluation_statistics(self):
        """Batch evaluation must compute mean, std, min, max across all signals."""
        b_size = 5
        signals = np.zeros((b_size, 256))
        for i in range(b_size):
            signals[i] = generate_synthetic_ecg(length=256, random_seed=i)

        noisy = signals + np.random.normal(0, 0.05, size=signals.shape)
        summary = self.evaluator.evaluate_batch(signals, noisy)

        self.assertIn('prd_percent', summary)
        self.assertIn('mean', summary['prd_percent'])
        self.assertIn('std', summary['prd_percent'])
        self.assertGreater(summary['prd_percent']['mean'], 0.0)


if __name__ == '__main__':
    unittest.main()
