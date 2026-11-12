"""Physiological waveform dataset and synthetic generator for Project Dolphin Hat v2.0.

Generates realistic 1D physiological time-series:
- Electrocardiogram (ECG) with P-Q-R-S-T complexes.
- Photoplethysmogram (PPG) with systolic peak, dicrotic notch, and diastolic wave.
- Marine dive physiology waveforms (bradycardia, surface recovery tachycardia).
- Real-world marine biotelemetry noise stress-testing:
    * Low-frequency respiratory/hydrodynamic baseline wander (0.2 - 0.5 Hz).
    * High-frequency saltwater electrode impedance and muscle EMG noise.
    * Transient motion spikes (fluke thrust motion artifacts).
"""

from typing import Tuple, Optional
import math
import numpy as np
import torch
from torch.utils.data import Dataset


def generate_synthetic_ecg(
    length: int = 256,
    sampling_rate: float = 256.0,
    heart_rate_bpm: float = 60.0,
    noise_std: float = 0.02,
    random_seed: Optional[int] = None
) -> np.ndarray:
    """Generate a realistic 1D ECG waveform window with P, Q, R, S, T complexes."""
    if random_seed is not None:
        np.random.seed(random_seed)

    t = np.arange(length) / sampling_rate
    rr_interval = 60.0 / heart_rate_bpm

    t0 = 0.40 * (length / sampling_rate)
    ecg = np.zeros(length, dtype=np.float32)

    # Superposition of Gaussian waves for P, Q, R, S, T
    ecg += 0.20 * np.exp(-((t - (t0 - 0.16)) ** 2) / (2 * (0.025 ** 2)))
    ecg -= 0.15 * np.exp(-((t - (t0 - 0.04)) ** 2) / (2 * (0.012 ** 2)))
    ecg += 1.00 * np.exp(-((t - t0) ** 2) / (2 * (0.015 ** 2)))
    ecg -= 0.25 * np.exp(-((t - (t0 + 0.04)) ** 2) / (2 * (0.015 ** 2)))
    ecg += 0.35 * np.exp(-((t - (t0 + 0.22)) ** 2) / (2 * (0.045 ** 2)))

    # Secondary beat if window spans multiple RR intervals
    if t0 + rr_interval < (length / sampling_rate):
        t1 = t0 + rr_interval
        ecg += 0.20 * np.exp(-((t - (t1 - 0.16)) ** 2) / (2 * (0.025 ** 2)))
        ecg -= 0.15 * np.exp(-((t - (t1 - 0.04)) ** 2) / (2 * (0.012 ** 2)))
        ecg += 1.00 * np.exp(-((t - t1) ** 2) / (2 * (0.015 ** 2)))
        ecg -= 0.25 * np.exp(-((t - (t1 + 0.04)) ** 2) / (2 * (0.015 ** 2)))
        ecg += 0.35 * np.exp(-((t - (t1 + 0.22)) ** 2) / (2 * (0.045 ** 2)))

    # Subtle baseline wander
    ecg += 0.05 * np.sin(2 * np.pi * 0.25 * t)

    # Clean signal noise
    if noise_std > 0:
        ecg += np.random.normal(0, noise_std, size=length).astype(np.float32)

    return ecg.astype(np.float32)


def generate_synthetic_ppg(
    length: int = 256,
    sampling_rate: float = 256.0,
    heart_rate_bpm: float = 65.0,
    noise_std: float = 0.015,
    random_seed: Optional[int] = None
) -> np.ndarray:
    """Generate a realistic 1D PPG pulse waveform with systolic peak & dicrotic notch."""
    if random_seed is not None:
        np.random.seed(random_seed)

    t = np.arange(length) / sampling_rate
    t0 = 0.30 * (length / sampling_rate)
    ppg = np.zeros(length, dtype=np.float32)

    ppg += 1.0 * np.exp(-((t - t0) ** 2) / (2 * (0.06 ** 2)))
    ppg += 0.4 * np.exp(-((t - (t0 + 0.15)) ** 2) / (2 * (0.05 ** 2)))

    rr_interval = 60.0 / heart_rate_bpm
    if t0 + rr_interval < (length / sampling_rate):
        t1 = t0 + rr_interval
        ppg += 1.0 * np.exp(-((t - t1) ** 2) / (2 * (0.06 ** 2)))
        ppg += 0.4 * np.exp(-((t - (t1 + 0.15)) ** 2) / (2 * (0.05 ** 2)))

    if noise_std > 0:
        ppg += np.random.normal(0, noise_std, size=length).astype(np.float32)

    return ppg.astype(np.float32)


def add_marine_biotelemetry_artifacts(
    clean_signal: np.ndarray,
    sampling_rate: float = 256.0,
    wander_amp: float = 0.25,
    wander_freq_hz: float = 0.35,
    emg_noise_std: float = 0.06,
    motion_spike_amp: float = 0.4,
    random_seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject realistic marine biotelemetry artifacts into a clean physiological waveform.

    Models:
    1. Low-frequency respiratory blowhole exhalation / dive hydrostatic pressure drift (0.2-0.5 Hz).
    2. High-frequency saltwater electrode impedance turbulence / muscle EMG activity.
    3. Transient fluke-stroke motion spikes.

    Returns:
        (corrupted_signal, clean_reference_signal)
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    length = len(clean_signal)
    t = np.arange(length) / sampling_rate
    corrupted = clean_signal.copy()

    # 1. Low-frequency hydrodynamic / respiratory baseline wander (0.2 - 0.5 Hz)
    phase = np.random.uniform(0, 2 * np.pi)
    wander = wander_amp * np.sin(2 * np.pi * wander_freq_hz * t + phase)
    corrupted += wander

    # 2. High-frequency saltwater electrode turbulence & muscle EMG
    emg = np.random.normal(0, emg_noise_std, size=length).astype(np.float32)
    corrupted += emg

    # 3. Occasional motion spike (fluke thrust mechanical impact)
    if np.random.rand() < 0.4:
        spike_idx = np.random.randint(int(0.2 * length), int(0.8 * length))
        spike_width = int(0.04 * sampling_rate) # ~40 ms transient
        spike_t = np.arange(length)
        spike = motion_spike_amp * np.exp(-((spike_t - spike_idx) ** 2) / (2 * (spike_width ** 2)))
        corrupted += spike

    return corrupted.astype(np.float32), clean_signal.astype(np.float32)


class PhysiologicalDataset(Dataset):
    """Dataset for training, validating, and noise-stress-testing the 1D-VAE."""

    def __init__(
        self,
        num_samples: int = 1000,
        length: int = 256,
        signal_type: str = 'ecg',
        sampling_rate: float = 256.0,
        noise_level: str = 'clean', # 'clean', 'mild_artifacts', 'severe_artifacts'
        seed: Optional[int] = None
    ):
        self.num_samples = num_samples
        self.length = length
        self.signal_type = signal_type
        self.sampling_rate = sampling_rate
        self.noise_level = noise_level

        if seed is not None:
            np.random.seed(seed)

        self.clean_data = np.zeros((num_samples, 1, length), dtype=np.float32)
        self.noisy_data = np.zeros((num_samples, 1, length), dtype=np.float32)

        for i in range(num_samples):
            hr = np.random.uniform(35.0, 95.0)
            noise_std = 0.01 if noise_level == 'clean' else 0.02
            if signal_type == 'ecg':
                wave = generate_synthetic_ecg(length, sampling_rate, hr, noise_std=noise_std)
            else:
                wave = generate_synthetic_ppg(length, sampling_rate, hr, noise_std=noise_std)

            self.clean_data[i, 0, :] = wave

            if noise_level == 'mild_artifacts':
                corrupted, _ = add_marine_biotelemetry_artifacts(
                    wave, sampling_rate, wander_amp=0.15, wander_freq_hz=0.30,
                    emg_noise_std=0.03, motion_spike_amp=0.25
                )
                self.noisy_data[i, 0, :] = corrupted
            elif noise_level == 'severe_artifacts':
                corrupted, _ = add_marine_biotelemetry_artifacts(
                    wave, sampling_rate, wander_amp=0.30, wander_freq_hz=0.40,
                    emg_noise_std=0.07, motion_spike_amp=0.45
                )
                self.noisy_data[i, 0, :] = corrupted
            else:
                self.noisy_data[i, 0, :] = wave

        self.data = self.noisy_data

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.data[idx])

    def get_clean(self, idx: int) -> np.ndarray:
        """Get ground-truth clean waveform for denoising evaluation."""
        return self.clean_data[idx, 0, :]
