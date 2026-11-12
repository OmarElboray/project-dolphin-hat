"""Project Dolphin Hat v2.0 - Morphological Ablation Benchmark Experiment (Phase 3).

Comprehensive evaluation suite incorporating:
1. Strict Train/Test split hygiene.
2. Fair baseline comparison:
   - a1) Float32 Naive VAE baseline (unquantized continuous mu, stochastic decoder).
   - a2) Deterministic Float32 Fine-Tuned baseline (unquantized mu, derivative-weighted decoder).
   - b)  PTQ INT8 (Naive Decoder).
   - c)  PTQ INT16 (Naive Decoder).
   - d1) INT8 + Latent-Shift Fine-Tuned with Derivative-Weighted Morphological Loss.
   - d2) INT16 + Latent-Shift Fine-Tuned with Derivative-Weighted Morphological Loss.
3. Real-world marine biotelemetry noise stress-test:
   - Low-frequency hydrodynamic/respiratory baseline wander (0.2-0.5 Hz).
   - Saltwater electrode impedance turbulence & locomotor EMG noise.
   - Transient fluke-stroke motion spikes.
4. Morphological fidelity metrics:
   - PRD (%), SNR (dB), R-peak timing jitter (ms), peak amplitude error (%), FWHM duration error (ms).
"""

from typing import Dict, Any, List, Tuple
import os
import sys
import copy
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml_pipeline.model import Biotelemetry1DVAE
from ml_pipeline.dataset import PhysiologicalDataset, add_marine_biotelemetry_artifacts
from ml_pipeline.quantization import (
    compute_quantization_params,
    quantize_to_int,
    dequantize_from_int
)
from ml_pipeline.evaluate_morphology import MorphologicalEvaluator


def train_base_vae(
    model: Biotelemetry1DVAE,
    train_loader: DataLoader,
    epochs: int = 25,
    lr: float = 1e-3,
    beta: float = 1e-4,
    device: torch.device = torch.device('cpu')
) -> List[float]:
    """Train the base 1D-VAE on physiological waveforms using strictly the training split."""
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"[*] Training Base 1D-VAE on {device} ({epochs} epochs, beta={beta})...")
    history = []

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_recon = 0.0
        total_kld = 0.0
        count = 0

        for batch in train_loader:
            x = batch.to(device)
            optimizer.zero_grad()
            recon_x, mu, log_var = model(x, deterministic=False)
            loss_dict = model.loss_function(recon_x, x, mu, log_var, beta=beta)
            loss = loss_dict['loss']
            loss.backward()
            optimizer.step()

            batch_sz = x.size(0)
            total_loss += loss.item() * batch_sz
            total_recon += loss_dict['recon_loss'].item() * batch_sz
            total_kld += loss_dict['kld_loss'].item() * batch_sz
            count += batch_sz

        scheduler.step()
        epoch_loss = total_loss / count
        epoch_recon = total_recon / count
        epoch_kld = total_kld / count
        history.append(epoch_loss)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"    Epoch {epoch:2d}/{epochs:2d} | Loss: {epoch_loss:.6f} | Recon(MSE): {epoch_recon:.6f} | KLD: {epoch_kld:.4f}")

    return history


def evaluate_model_configuration(
    model: Biotelemetry1DVAE,
    test_signals: np.ndarray,
    mode: str,
    scale: float,
    zp: int,
    bottleneck_bits: int,
    sampling_rate: float = 256.0,
    device: torch.device = torch.device('cpu')
) -> Dict[str, Any]:
    """Reconstruct test signals under a specific quantization configuration on held-out test split."""
    model.eval()
    model.to(device)
    evaluator = MorphologicalEvaluator(sampling_rate=sampling_rate)

    test_tensor = torch.from_numpy(test_signals).unsqueeze(1).to(device)
    num_samples = len(test_signals)
    recon_signals = np.zeros_like(test_signals)

    dtype = np.int8 if bottleneck_bits == 8 else np.int16

    with torch.no_grad():
        for i in range(num_samples):
            x = test_tensor[i:i+1]
            mu = model.encoder.deterministic_encode(x, quantize=False)

            if mode == 'float32':
                z = mu
            else:
                mu_np = mu.cpu().numpy().flatten()
                q_int = quantize_to_int(mu_np, scale, zp, dtype=dtype)
                deq_float = dequantize_from_int(q_int, scale, zp)
                z = torch.from_numpy(deq_float).unsqueeze(0).to(device)

            recon_x = model.decoder(z)
            recon_signals[i] = recon_x.squeeze().cpu().numpy()

    batch_summary = evaluator.evaluate_batch(test_signals, recon_signals)

    return {
        'prd_mean': batch_summary['prd_percent']['mean'],
        'prd_std': batch_summary['prd_percent']['std'],
        'snr_mean': batch_summary['snr_db']['mean'],
        'snr_std': batch_summary['snr_db']['std'],
        'timing_jitter_mean': batch_summary['mean_timing_jitter_ms']['mean'],
        'timing_jitter_max': batch_summary['max_timing_jitter_ms']['max'],
        'amp_error_mean': batch_summary['mean_amplitude_error_percent']['mean'],
        'duration_error_mean': batch_summary['mean_duration_error_ms']['mean'],
        'score_mean': batch_summary['morphological_fidelity_score']['mean']
    }


def run_noise_stress_test(
    model: Biotelemetry1DVAE,
    test_clean_signals: np.ndarray,
    scale: float,
    zp: int,
    sampling_rate: float = 256.0,
    device: torch.device = torch.device('cpu')
) -> Dict[str, Any]:
    """Evaluate performance when inputs are corrupted by real-world marine biotelemetry noise."""
    model.eval()
    model.to(device)
    evaluator = MorphologicalEvaluator(sampling_rate=sampling_rate)

    num_samples = len(test_clean_signals)
    noisy_inputs = np.zeros_like(test_clean_signals)
    recon_signals = np.zeros_like(test_clean_signals)

    for i in range(num_samples):
        corrupted, _ = add_marine_biotelemetry_artifacts(
            test_clean_signals[i],
            sampling_rate=sampling_rate,
            wander_amp=0.25,
            wander_freq_hz=0.35,
            emg_noise_std=0.05,
            motion_spike_amp=0.35,
            random_seed=1000 + i
        )
        noisy_inputs[i] = corrupted

    # Pass noisy waveforms through INT8 quantized encoder & fine-tuned decoder
    test_tensor = torch.from_numpy(noisy_inputs).unsqueeze(1).to(device)
    with torch.no_grad():
        for i in range(num_samples):
            x = test_tensor[i:i+1]
            mu = model.encoder.deterministic_encode(x, quantize=False)
            mu_np = mu.cpu().numpy().flatten()
            q_int = quantize_to_int(mu_np, scale, zp, dtype=np.int8)
            deq_float = dequantize_from_int(q_int, scale, zp)
            z = torch.from_numpy(deq_float).unsqueeze(0).to(device)
            recon_x = model.decoder(z)
            recon_signals[i] = recon_x.squeeze().cpu().numpy()

    # Compare noisy input vs ground truth clean signal
    input_metrics = evaluator.evaluate_batch(test_clean_signals, noisy_inputs)
    # Compare reconstructed signal vs ground truth clean signal
    recon_metrics = evaluator.evaluate_batch(test_clean_signals, recon_signals)

    return {
        'input_snr_db': input_metrics['snr_db']['mean'],
        'output_snr_db': recon_metrics['snr_db']['mean'],
        'snr_improvement_db': recon_metrics['snr_db']['mean'] - input_metrics['snr_db']['mean'],
        'input_prd': input_metrics['prd_percent']['mean'],
        'recon_prd': recon_metrics['prd_percent']['mean'],
        'timing_jitter_ms': recon_metrics['mean_timing_jitter_ms']['mean'],
        'sensitivity': recon_metrics['peak_detection_sensitivity']['mean'] * 100.0,
        'amp_error': recon_metrics['mean_amplitude_error_percent']['mean']
    }


def run_full_ablation_and_stress_test(
    epochs_base: int = 25,
    epochs_finetune: int = 8,
    num_train: int = 600,
    num_test: int = 150,
    signal_length: int = 256,
    latent_dim: int = 16,
    lambda_deriv: float = 0.25,
    sampling_rate: float = 256.0,
    device_name: str = 'cpu'
):
    """Run Phase 3 benchmark suite with train/test hygiene, derivative loss & noise stress-testing."""
    device = torch.device(device_name if torch.cuda.is_available() and 'cuda' in device_name else 'cpu')
    print("=========================================================================================")
    print(" PROJECT DOLPHIN HAT v2.0 — PHASE 3 MORPHOLOGICAL BENCHMARK & NOISE STRESS-TEST")
    print(" Incorporating Derivative-Weighted Morphological Loss and Real Marine Artifacts")
    print("=========================================================================================\n")

    # 1. Dataset Generation with Strict Train/Test Separation
    print(f"[*] Generating physiological datasets (Train: {num_train}, Test: {num_test}, L={signal_length})...")
    train_dataset = PhysiologicalDataset(num_samples=num_train, length=signal_length,
                                         signal_type='ecg', sampling_rate=sampling_rate, seed=42)
    test_dataset = PhysiologicalDataset(num_samples=num_test, length=signal_length,
                                        signal_type='ecg', sampling_rate=sampling_rate, seed=999)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_clean_signals = test_dataset.clean_data.squeeze(1) # Ground-truth held-out signals

    # 2. Base VAE Training (Strictly on Training Set)
    model_base = Biotelemetry1DVAE(in_channels=1, signal_length=signal_length,
                                   latent_dim=latent_dim, bottleneck_bits=8)
    train_base_vae(model_base, train_loader, epochs=epochs_base, lr=1e-3, beta=1e-4, device=device)

    # 3. Calibration on Training Distribution
    print("\n[*] Calibrating integer quantization parameters on training set...")
    model_base.eval()
    all_mus = []
    with torch.no_grad():
        for batch in train_loader:
            x = batch.to(device)
            mu = model_base.encoder.deterministic_encode(x, quantize=False)
            all_mus.append(mu.cpu().numpy())
    all_mus = np.concatenate(all_mus, axis=0)
    mu_min, mu_max = float(all_mus.min()), float(all_mus.max())

    s8, zp8 = compute_quantization_params(mu_min, mu_max, -128, 127)
    s16, zp16 = compute_quantization_params(mu_min, mu_max, -32768, 32767)

    model_base.encoder.latent_scale.fill_(s8)
    model_base.encoder.latent_zero_point.fill_(zp8)

    # 4. Prepare Fine-Tuned Models (Strictly Trained on Training Split)
    # Config a2: Deterministic Float32 Fine-Tuned Baseline
    print("\n[*] Fine-Tuning Deterministic Float32 Decoder (Baseline comparison)...")
    model_float_ft = copy.deepcopy(model_base)
    model_float_ft.fine_tune_latent_shift(train_loader, epochs=epochs_finetune, lr=3e-4,
                                          lambda_deriv=lambda_deriv, mode='float32', device=device)

    # Config d1: INT8 Latent-Shift Fine-Tuned with Derivative Loss
    print("[*] Fine-Tuning INT8 Decoder with Derivative-Weighted Morphological Loss...")
    model_int8_ft = copy.deepcopy(model_base)
    model_int8_ft.bottleneck_bits = 8
    model_int8_ft.encoder.bottleneck_bits = 8
    model_int8_ft.encoder.latent_scale.fill_(s8)
    model_int8_ft.encoder.latent_zero_point.fill_(zp8)
    model_int8_ft.fine_tune_latent_shift(train_loader, epochs=epochs_finetune, lr=3e-4,
                                         lambda_deriv=lambda_deriv, mode='int8', device=device)

    # Config d2: INT16 Latent-Shift Fine-Tuned with Derivative Loss
    print("[*] Fine-Tuning INT16 Decoder with Derivative-Weighted Morphological Loss...")
    model_int16_ft = copy.deepcopy(model_base)
    model_int16_ft.bottleneck_bits = 16
    model_int16_ft.encoder.bottleneck_bits = 16
    model_int16_ft.encoder.latent_scale.fill_(s16)
    model_int16_ft.encoder.latent_zero_point.fill_(zp16)
    model_int16_ft.fine_tune_latent_shift(train_loader, epochs=epochs_finetune, lr=3e-4,
                                          lambda_deriv=lambda_deriv, mode='int16', device=device)

    # 5. Evaluate on Completely Held-Out Test Set
    print("\n[*] Evaluating on completely held-out test split (150 waveforms)...")

    configs = [
        ("a1) Naive VAE Float32 (Stochastic Dec)", model_base, 'float32', s8, zp8, 8, "1024 B (1x)"),
        ("a2) Deterministic Float32 (Fine-Tuned)", model_float_ft, 'float32', s8, zp8, 8, "1024 B (1x)"),
        ("b)  PTQ INT8 (Naive Decoder)", model_base, 'int8', s8, zp8, 8, "16 B (64x)"),
        ("c)  PTQ INT16 (Naive Decoder)", model_base, 'int16', s16, zp16, 16, "32 B (32x)"),
        ("d1) INT8 + Latent-Shift + Deriv Loss", model_int8_ft, 'int8', s8, zp8, 8, "16 B (64x)"),
        ("d2) INT16 + Latent-Shift + Deriv Loss", model_int16_ft, 'int16', s16, zp16, 16, "32 B (32x)")
    ]

    results = []
    for label, mdl, mode, sc, zp, bits, payload_info in configs:
        res = evaluate_model_configuration(mdl, test_clean_signals, mode, sc, zp, bits, sampling_rate, device)
        res['label'] = label
        res['payload'] = payload_info
        results.append(res)

    # Print Ablation Table
    print("\n" + "=" * 120)
    print(" TABLE 1: MORPHOLOGICAL COMPRESSION BENCHMARK ON HELD-OUT TEST DATA")
    print("=" * 120)

    headers = [
        "Architecture Configuration",
        "Payload (Comp)",
        "PRD (%)",
        "SNR (dB)",
        "Timing Jitter (ms)",
        "Amp Error (%)",
        "Duration Err (ms)"
    ]

    sep = "+-----------------------------------------+---------------+---------------+---------------+--------------------+---------------+-------------------+"
    printf_fmt = "| %-39s | %-13s | %-13s | %-13s | %-18s | %-13s | %-17s |"
    print(sep)
    print(printf_fmt % tuple(headers))
    print(sep)
    for r in results:
        prd_str = f"{r['prd_mean']:.2f} ± {r['prd_std']:.2f} %"
        snr_str = f"{r['snr_mean']:.2f} dB"
        jit_str = f"{r['timing_jitter_mean']:.2f} ms"
        amp_str = f"{r['amp_error_mean']:.2f} %"
        dur_str = f"{r['duration_error_mean']:.2f} ms"
        print(printf_fmt % (r['label'], r['payload'], prd_str, snr_str, jit_str, amp_str, dur_str))
    print(sep)

    # 6. Noise Stress-Test Benchmark
    print("\n" + "=" * 120)
    print(" TABLE 2: REAL-WORLD MARINE BIOTELEMETRY NOISE STRESS-TEST (INT8 VAE)")
    print(" (0.35 Hz Hydrodynamic Wander + Saltwater EMG Turbulence + Motion Spikes)")
    print("=" * 120)

    stress_res = run_noise_stress_test(model_int8_ft, test_clean_signals, s8, zp8, sampling_rate, device)

    print(f"  - Corrupted Input Signal SNR (Raw Sensor) : {stress_res['input_snr_db']:.2f} dB  (Input PRD: {stress_res['input_prd']:.2f}%)")
    print(f"  - Reconstructed Output SNR (Denoised)     : {stress_res['output_snr_db']:.2f} dB  (Output PRD: {stress_res['recon_prd']:.2f}%)")
    print(f"  - Manifold Denoising Gain (Delta SNR)     : +{stress_res['snr_improvement_db']:.2f} dB")
    print(f"  - R-Peak Detection Sensitivity Under Noise: {stress_res['sensitivity']:.1f}%")
    print(f"  - R-Peak Timing Jitter Under Noise        : {stress_res['timing_jitter_ms']:.2f} ms")
    print(f"  - Peak Amplitude Preservation Error       : {stress_res['amp_error']:.2f}%")
    print("=" * 120 + "\n")

    return results, stress_res


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Phase 3 Morphological Benchmark & Stress-Test")
    parser.add_argument('--epochs-base', type=int, default=20, help="Epochs for base VAE")
    parser.add_argument('--epochs-finetune', type=int, default=8, help="Epochs for fine-tuning")
    parser.add_argument('--num-train', type=int, default=600, help="Train samples")
    parser.add_argument('--num-test', type=int, default=150, help="Test samples")
    parser.add_argument('--lambda-deriv', type=float, default=0.35, help="Derivative loss weight")
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    run_full_ablation_and_stress_test(
        epochs_base=args.epochs_base,
        epochs_finetune=args.epochs_finetune,
        num_train=args.num_train,
        num_test=args.num_test,
        lambda_deriv=args.lambda_deriv,
        device_name=args.device
    )
