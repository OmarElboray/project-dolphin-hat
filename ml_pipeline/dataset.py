"""Physiological waveform dataset and synthetic generator for Project Dolphin Hat v2.0.

Generates realistic 1D physiological time-series:
- Electrocardiogram (ECG) with P-Q-R-S-T complexes.
- Photoplethysmogram (PPG) with systolic peak, dicrotic notch, and diastolic wave.
- Marine dive physiology waveforms (bradycardia, surface recovery tachycardia).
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
    """Generate a realistic 1D ECG waveform window with P, Q, R, S, T complexes.

    Args:
        length: Number of samples in the window.
        sampling_rate: Sampling frequency in Hz.
        heart_rate_bpm: Heart rate in beats per minute.
        noise_std: Gaussian noise level.
        random_seed: Optional seed for reproducibility.

    Returns:
        1D float32 numpy array of length `length`.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    t = np.arange(length) / sampling_rate
    rr_interval = 60.0 / heart_rate_bpm

    # Center the primary R-peak at ~40% of the window
    t0 = 0.40 * (length / sampling_rate)
    ecg = np.zeros(length, dtype=np.float32)

    # Superposition of Gaussian waves for P, Q, R, S, T
    # P wave: small positive deflection
    ecg += 0.20 * np.exp(-((t - (t0 - 0.16)) ** 2) / (2 * (0.025 ** 2)))
    # Q wave: small negative deflection
    ecg -= 0.15 * np.exp(-((t - (t0 - 0.04)) ** 2) / (2 * (0.012 ** 2)))
    # R peak: sharp dominant positive spike
    ecg += 1.00 * np.exp(-((t - t0) ** 2) / (2 * (0.015 ** 2)))
    # S wave: sharp negative dip
    ecg -= 0.25 * np.exp(-((t - (t0 + 0.04)) ** 2) / (2 * (0.015 ** 2)))
    # T wave: broader positive deflection
    ecg += 0.35 * np.exp(-((t - (t0 + 0.22)) ** 2) / (2 * (0.045 ** 2)))

    # Secondary beat if window spans multiple RR intervals
    if t0 + rr_interval < (length / sampling_rate):
        t1 = t0 + rr_interval
        ecg += 0.20 * np.exp(-((t - (t1 - 0.16)) ** 2) / (2 * (0.025 ** 2)))
        ecg -= 0.15 * np.exp(-((t - (t1 - 0.04)) ** 2) / (2 * (0.012 ** 2)))
        ecg += 1.00 * np.exp(-((t - t1) ** 2) / (2 * (0.015 ** 2)))
        ecg -= 0.25 * np.exp(-((t - (t1 + 0.04)) ** 2) / (2 * (0.015 ** 2)))
        ecg += 0.35 * np.exp(-((t - (t1 + 0.22)) ** 2) / (2 * (0.045 ** 2)))

    # Subtle baseline wander (respiratory modulation)
    ecg += 0.05 * np.sin(2 * np.pi * 0.25 * t)

    # High frequency noise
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

    # Systolic component (large peak)
    ppg += 1.0 * np.exp(-((t - t0) ** 2) / (2 * (0.06 ** 2)))
    # Dicrotic notch + diastolic peak
    ppg += 0.4 * np.exp(-((t - (t0 + 0.15)) ** 2) / (2 * (0.05 ** 2)))

    # Repeat for second cycle if applicable
    rr_interval = 60.0 / heart_rate_bpm
    if t0 + rr_interval < (length / sampling_rate):
        t1 = t0 + rr_interval
        ppg += 1.0 * np.exp(-((t - t1) ** 2) / (2 * (0.06 ** 2)))
        ppg += 0.4 * np.exp(-((t - (t1 + 0.15)) ** 2) / (2 * (0.05 ** 2)))

    if noise_std > 0:
        ppg += np.random.normal(0, noise_std, size=length).astype(np.float32)

    return ppg.astype(np.float32)


class PhysiologicalDataset(Dataset):
    """Synthetic/Real dataset for training and validating the 1D-VAE."""

    def __init__(self, num_samples: int = 1000, length: int = 256,
                 signal_type: str = 'ecg', sampling_rate: float = 256.0):
        self.num_samples = num_samples
        self.length = length
        self.signal_type = signal_type
        self.sampling_rate = sampling_rate

        self.data = np.zeros((num_samples, 1, length), dtype=np.float32)
        for i in range(num_samples):
            # Vary heart rates to represent dive physiology
            # Dolphins / seals: 30 bpm (dive) up to 110 bpm (surface breathing)
            hr = np.random.uniform(35.0, 95.0)
            noise = np.random.uniform(0.01, 0.03)
            if signal_type == 'ecg':
                wave = generate_synthetic_ecg(length, sampling_rate, hr, noise, random_seed=None)
            else:
                wave = generate_synthetic_ppg(length, sampling_rate, hr, noise, random_seed=None)
            self.data[i, 0, :] = wave

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.data[idx])
