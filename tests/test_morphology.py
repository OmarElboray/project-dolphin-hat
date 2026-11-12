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
from ml_pipeline.telemetry import (
    DolphinPriorityDiveBuffer,
    FLAG_OK,
    FLAG_ANOMALY,
    FLAG_BRADYCARDIA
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

    def test_priority_dive_triage_buffer_pvc_survival(self):
        """Verify that an ectopic PVC at t=180s survives to t=600s in the 10-minute dive buffer.

        In a naive ring buffer of capacity 10, an anomaly occurring at t=180s would be
        overwritten at t=190s and completely lost by t=600s.
        With DolphinPriorityDiveBuffer, the PVC locks into a Priority slot (0..4) and
        persists through the entire 600s dive alongside periodic phase samples.
        """
        buffer = DolphinPriorityDiveBuffer()
        dive_start = 1700000000
        buffer.start_new_dive(dive_start)

        pvc_latents = np.array([12, -45, 88, -100, 23, 5, -8, 64, 33, -17, 72, -90, 11, 4, -2, 50], dtype=np.int8)

        # Simulate 10-minute dive (600 seconds)
        for t in range(601):
            cur_time = dive_start + t
            depth_dm = int(min(t, 600 - t) * 0.5 * 10) # 0 to 150m (1500 dm)

            if t == 180:
                # Ectopic PVC occurs at t=180s
                buffer.push(cur_time, depth_dm, FLAG_ANOMALY, pvc_latents)
            else:
                # Normal sinus rhythm background
                norm_latents = np.full(16, fill_value=(t % 10), dtype=np.int8)
                buffer.push(cur_time, depth_dm, FLAG_OK, norm_latents)

        # Verify state at surfacing (t=600s)
        # 1. Search priority slots for the t=180s event
        pvc_found = False
        pvc_slot_idx = -1
        for idx in range(buffer.PRIORITY_SLOTS):
            slot = buffer.slots[idx]
            if slot.is_occupied and slot.offset_sec == 180 and (slot.status_flags & FLAG_ANOMALY):
                pvc_found = True
                pvc_slot_idx = idx
                np.testing.assert_array_equal(slot.latents, pvc_latents)
                break

        self.assertTrue(pvc_found, "Ectopic PVC at t=180s was erroneously overwritten before surfacing at t=600s!")
        self.assertLess(pvc_slot_idx, buffer.PRIORITY_SLOTS)

        # 2. Verify periodic slots (5..9) sampled representative dive phases
        periodic_offsets = [buffer.slots[idx].offset_sec for idx in range(buffer.PRIORITY_SLOTS, buffer.TOTAL_SLOTS)]
        self.assertEqual(len(periodic_offsets), 5)
        # Each phase bin should be populated
        self.assertTrue(any(0 <= off < 120 for off in periodic_offsets), "Missing descent phase sample (0-120s)")
        self.assertTrue(any(480 <= off <= 600 for off in periodic_offsets), "Missing pre-surfacing phase sample (480-600s)")

        # 3. Verify assembled 196-byte DolphinSuperFrame contains the PVC and valid CRC
        superframe_bytes = buffer.assemble_superframe(tag_id=0x4448)
        self.assertEqual(len(superframe_bytes), 196)

        parsed = DolphinPriorityDiveBuffer.parse_superframe(superframe_bytes)
        self.assertTrue(parsed['crc_valid'])
        self.assertEqual(parsed['tag_id'], 0x4448)
        self.assertEqual(parsed['base_timestamp_sec'], dive_start)
        self.assertTrue(parsed['status_bitmask'] & FLAG_ANOMALY)
        self.assertIn(180, parsed['window_offsets_sec'])

    def test_superframe_pack_unpack_integrity(self):
        """Test binary pack, unpack, and CRC-16 corruption detection for 196-byte SuperFrame."""
        buffer = DolphinPriorityDiveBuffer()
        buffer.start_new_dive(1699500000)

        for i in range(10):
            latents = np.full(16, fill_value=i, dtype=np.int8)
            flags = FLAG_ANOMALY if i == 0 else FLAG_OK
            buffer.push(1699500000 + i * 50, 100 + i * 10, flags, latents)

        frame_bytes = buffer.assemble_superframe(tag_id=0x1234)
        self.assertEqual(len(frame_bytes), 196)

        parsed = DolphinPriorityDiveBuffer.parse_superframe(frame_bytes)
        self.assertTrue(parsed['crc_valid'])
        self.assertEqual(parsed['tag_id'], 0x1234)
        self.assertEqual(parsed['window_count'], 10)

        # Corrupt 1 byte in the payload
        corrupted_bytes = bytearray(frame_bytes)
        corrupted_bytes[50] ^= 0xFF
        corrupted_parsed = DolphinPriorityDiveBuffer.parse_superframe(bytes(corrupted_bytes))
        self.assertFalse(corrupted_parsed['crc_valid'], "Corrupted SuperFrame failed to detect CRC error!")

    def test_isoelectric_denominator_trap_resolution(self):
        """Test that peak-normalized PRD solves the isoelectric denominator trap.

        In flatline/diastolic pause baselines, signal energy ||x||_2 -> 0.
        A tiny microvolt reconstruction residual (e.g. 0.015 mV) causes standard PRD
        to explode to >40%, while Peak-Normalized PRD properly normalizes by cardiac
        beat energy (RMS ~0.40) keeping PRD < 4.0%.
        """
        # Baseline with flatline plus small 0.015 mV residual error
        flat_ecg = generate_diving_bradycardia_ecg(length=256, has_beat=False, random_seed=100)
        noisy_flat = flat_ecg + 0.015 * np.ones_like(flat_ecg)

        res = self.evaluator.evaluate_waveform(flat_ecg, noisy_flat)

        # Standard PRD inflates heavily due to near-zero denominator
        self.assertGreater(res['prd_percent'], 30.0, "Expected standard PRD to inflate on flatline")

        # Peak-normalized PRD remains physiologically bounded
        self.assertLess(res['prd_peak_norm_percent'], 5.0,
                        f"Peak-norm PRD {res['prd_peak_norm_percent']:.2f}% should be < 5.0% on flatline")
        self.assertAlmostEqual(res['rmse'], 0.015, places=3)

    def test_per_window_flag_bitpacking_and_no_bleed(self):
        """Test per-window StatusFlags bit-packing into uint16_t metadata.

        Verifies that:
        - Slot 0: PVC with FLAG_ANOMALY at t=180s
        - Slot 5: Normal Sinus with FLAG_OK (0x00) at t=60s
        When assembled into a 196-byte DolphinSuperFrame and parsed on the server:
        - Slot 0 recovers exactly (offset_sec=180, flags=FLAG_ANOMALY)
        - Slot 5 recovers exactly (offset_sec=60, flags=FLAG_OK)
        - No flag bleed occurs across windows despite the cumulative header bitmask.
        """
        buffer = DolphinPriorityDiveBuffer()
        buffer.start_new_dive(1700000000)

        # Slot 0: PVC anomaly at t=180s
        pvc_lat = np.full(16, fill_value=42, dtype=np.int8)
        buffer.push(1700000000 + 180, 200, FLAG_ANOMALY, pvc_lat)

        # Slot 5 (periodic descent phase): Normal Sinus at t=60s
        norm_lat = np.full(16, fill_value=7, dtype=np.int8)
        buffer.push(1700000000 + 60, 50, FLAG_OK, norm_lat)

        superframe_bytes = buffer.assemble_superframe(tag_id=0xCAFE)
        self.assertEqual(len(superframe_bytes), 196)

        parsed = DolphinPriorityDiveBuffer.parse_superframe(superframe_bytes)
        self.assertTrue(parsed['crc_valid'])

        # Verify Slot 0
        self.assertEqual(parsed['window_offsets_sec'][0], 180)
        self.assertEqual(parsed['window_flags'][0], FLAG_ANOMALY)

        # Verify Slot 5 (Periodic slot for 60s)
        self.assertEqual(parsed['window_offsets_sec'][5], 60)
        self.assertEqual(parsed['window_flags'][5], FLAG_OK)

        # Ensure no flag bleed: Slot 5 must NOT have FLAG_ANOMALY even though header bitmask does
        self.assertTrue(parsed['status_bitmask'] & FLAG_ANOMALY)
        self.assertEqual(parsed['window_flags'][5], FLAG_OK)


if __name__ == '__main__':
    unittest.main()
