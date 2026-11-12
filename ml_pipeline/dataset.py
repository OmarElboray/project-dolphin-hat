"""Physiological waveform dataset and synthetic generator for Project Dolphin Hat v2.0.

Generates realistic 1D physiological time-series across 3 distinct regimes:
1. Normal Sinus Rhythm (60 - 90 BPM).
2. Severe Diving Bradycardia (12 - 25 BPM with elongated diastolic baselines).
3. Ectopic Premature Ventricular Contractions (PVCs) & Hypoxic T-Wave Inversion anomalies.

Includes real-world marine biotelemetry noise modeling:
- Low-frequency hydrodynamic/respiratory baseline wander (0.2 - 0.5 Hz).
- High-frequency saltwater electrode impedance and muscle EMG turbulence.
- Fluke-thrust mechanical motion spikes.
"""

from typing import Tuple, Optional, List, Dict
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
    """Generate a standard normal sinus rhythm ECG window."""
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

    ecg += 0.04 * np.sin(2 * np.pi * 0.25 * t)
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


def generate_diving_bradycardia_ecg(
    length: int = 256,
    sampling_rate: float = 256.0,
    heart_rate_bpm: float = 16.0, # 12 - 25 BPM
    has_beat: bool = True,
    noise_std: float = 0.015,
    random_seed: Optional[int] = None
) -> np.ndarray:
    """Generate severe marine dive bradycardia with elongated diastolic baseline.
    At 12-25 BPM, an RR interval is 2.4 - 5.0 seconds. Many 1-second windows contain
    either an isolated beat with long baseline or pure isoelectric baseline.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    t = np.arange(length) / sampling_rate
    ecg = np.zeros(length, dtype=np.float32)

    if has_beat:
        t0 = np.random.uniform(0.30, 0.70) * (length / sampling_rate)
        # P-wave
        ecg += 0.15 * np.exp(-((t - (t0 - 0.18)) ** 2) / (2 * (0.030 ** 2)))
        # Q-dip
        ecg -= 0.12 * np.exp(-((t - (t0 - 0.04)) ** 2) / (2 * (0.012 ** 2)))
        # R-peak (prominent)
        ecg += 1.05 * np.exp(-((t - t0) ** 2) / (2 * (0.015 ** 2)))
        # S-dip
        ecg -= 0.28 * np.exp(-((t - (t0 + 0.04)) ** 2) / (2 * (0.016 ** 2)))
        # T-wave
        ecg += 0.32 * np.exp(-((t - (t0 + 0.24)) ** 2) / (2 * (0.050 ** 2)))

    # Slow respiratory sinus modulation on extended baseline
    ecg += 0.03 * np.sin(2 * np.pi * 0.15 * t)
    if noise_std > 0:
        ecg += np.random.normal(0, noise_std, size=length).astype(np.float32)

    return ecg.astype(np.float32)


def generate_anomaly_ecg(
    length: int = 256,
    sampling_rate: float = 256.0,
    anomaly_type: str = 'pvc', # 'pvc' or 'hypoxic_t_inversion'
    noise_std: float = 0.02,
    random_seed: Optional[int] = None
) -> np.ndarray:
    """Generate clinical/physiological anomaly waveforms:
    1. Premature Ventricular Contraction (PVC):
       - No preceding P-wave.
       - Wide, bizarre, aberrant QRS (>120 ms).
       - Inverted / discordant T-wave.
    2. Hypoxic T-Wave Inversion:
       - Deep symmetric inverted T-wave caused by extreme diving hypoxia.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    t = np.arange(length) / sampling_rate
    ecg = np.zeros(length, dtype=np.float32)
    t0 = 0.45 * (length / sampling_rate)

    if anomaly_type == 'pvc':
        # Wide, bizarre notched QRS without P wave
        # Dominant wide negative deflection followed by tall notched peak
        ecg -= 0.70 * np.exp(-((t - (t0 - 0.03)) ** 2) / (2 * (0.035 ** 2)))
        ecg += 1.10 * np.exp(-((t - (t0 + 0.02)) ** 2) / (2 * (0.038 ** 2)))
        # Broad discordant inverted T-wave
        ecg -= 0.50 * np.exp(-((t - (t0 + 0.20)) ** 2) / (2 * (0.065 ** 2)))
    elif anomaly_type == 'hypoxic_t_inversion':
        # Normal sinus P-Q-R-S
        ecg += 0.18 * np.exp(-((t - (t0 - 0.16)) ** 2) / (2 * (0.025 ** 2)))
        ecg -= 0.15 * np.exp(-((t - (t0 - 0.04)) ** 2) / (2 * (0.012 ** 2)))
        ecg += 1.00 * np.exp(-((t - t0) ** 2) / (2 * (0.015 ** 2)))
        ecg -= 0.25 * np.exp(-((t - (t0 + 0.04)) ** 2) / (2 * (0.015 ** 2)))
        # Deep symmetric inverted T-wave (characteristic of myocardial hypoxia)
        ecg -= 0.48 * np.exp(-((t - (t0 + 0.22)) ** 2) / (2 * (0.042 ** 2)))

    ecg += 0.04 * np.sin(2 * np.pi * 0.25 * t)
    if noise_std > 0:
        ecg += np.random.normal(0, noise_std, size=length).astype(np.float32)

    return ecg.astype(np.float32)


def add_marine_biotelemetry_artifacts(
    clean_signal: np.ndarray,
    sampling_rate: float = 256.0,
    wander_amp: float = 0.25,
    wander_freq_hz: float = 0.35,
    emg_noise_std: float = 0.06,
    motion_spike_amp: float = 0.4,
    random_seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject realistic marine biotelemetry artifacts into a clean physiological waveform."""
    if random_seed is not None:
        np.random.seed(random_seed)

    length = len(clean_signal)
    t = np.arange(length) / sampling_rate
    corrupted = clean_signal.copy()

    # 1. Low-frequency hydrodynamic / respiratory baseline wander
    phase = np.random.uniform(0, 2 * np.pi)
    wander = wander_amp * np.sin(2 * np.pi * wander_freq_hz * t + phase)
    corrupted += wander

    # 2. High-frequency saltwater electrode turbulence & muscle EMG
    emg = np.random.normal(0, emg_noise_std, size=length).astype(np.float32)
    corrupted += emg

    # 3. Occasional motion spike (fluke thrust mechanical impact)
    if np.random.rand() < 0.4:
        spike_idx = np.random.randint(int(0.2 * length), int(0.8 * length))
        spike_width = int(0.04 * sampling_rate)
        spike_t = np.arange(length)
        spike = motion_spike_amp * np.exp(-((spike_t - spike_idx) ** 2) / (2 * (spike_width ** 2)))
        corrupted += spike

    return corrupted.astype(np.float32), clean_signal.astype(np.float32)


class PhysiologicalDataset(Dataset):
    """Multi-regime physiological dataset for training, validation, and anomaly testing."""

    def __init__(
        self,
        num_samples: int = 1000,
        length: int = 256,
        sampling_rate: float = 256.0,
        regime_weights: Optional[Dict[str, float]] = None,
        noise_level: str = 'clean',
        signal_type: Optional[str] = None,
        seed: Optional[int] = None
    ):
        self.num_samples = num_samples
        self.length = length
        self.sampling_rate = sampling_rate
        self.noise_level = noise_level
        self.signal_type = signal_type

        if seed is not None:
            np.random.seed(seed)

        if regime_weights is None:
            regime_weights = {
                'normal': 0.50,
                'bradycardia': 0.25,
                'pvc': 0.15,
                'hypoxic_t_inversion': 0.10
            }

        self.clean_data = np.zeros((num_samples, 1, length), dtype=np.float32)
        self.noisy_data = np.zeros((num_samples, 1, length), dtype=np.float32)
        self.regimes: List[str] = []

        types = list(regime_weights.keys())
        probs = np.array(list(regime_weights.values()))
        probs = probs / np.sum(probs)

        for i in range(num_samples):
            chosen_regime = np.random.choice(types, p=probs)
            self.regimes.append(chosen_regime)

            if chosen_regime == 'normal':
                hr = np.random.uniform(60.0, 90.0)
                wave = generate_synthetic_ecg(length, sampling_rate, hr, noise_std=0.01)
            elif chosen_regime == 'bradycardia':
                hr = np.random.uniform(12.0, 25.0)
                has_beat = (np.random.rand() < 0.65) # 65% of 1s windows contain a beat
                wave = generate_diving_bradycardia_ecg(length, sampling_rate, hr, has_beat=has_beat, noise_std=0.01)
            elif chosen_regime == 'pvc':
                wave = generate_anomaly_ecg(length, sampling_rate, anomaly_type='pvc', noise_std=0.01)
            elif chosen_regime == 'hypoxic_t_inversion':
                wave = generate_anomaly_ecg(length, sampling_rate, anomaly_type='hypoxic_t_inversion', noise_std=0.01)
            else:
                wave = generate_synthetic_ecg(length, sampling_rate, 65.0, noise_std=0.01)

            self.clean_data[i, 0, :] = wave

            if noise_level == 'mild_artifacts':
                corrupted, _ = add_marine_biotelemetry_artifacts(
                    wave, sampling_rate, wander_amp=0.15, wander_freq_hz=0.30,
                    emg_noise_std=0.03, motion_spike_amp=0.20
                )
                self.noisy_data[i, 0, :] = corrupted
            elif noise_level == 'severe_artifacts':
                corrupted, _ = add_marine_biotelemetry_artifacts(
                    wave, sampling_rate, wander_amp=0.30, wander_freq_hz=0.40,
                    emg_noise_std=0.06, motion_spike_amp=0.40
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
        return self.clean_data[idx, 0, :]

    def get_regime(self, idx: int) -> str:
        return self.regimes[idx]
