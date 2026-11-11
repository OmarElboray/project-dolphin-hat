"""Project Dolphin Hat v2.0 - Morphological Ablation Benchmark Experiment.

Evaluates and compares biotelemetry compression performance across:
1. Float32 baseline (unquantized continuous latent mu).
2. Post-Training Quantization (INT8 mu_q, naive floating-point decoder).
3. Post-Training Quantization (INT16 mu_q, naive floating-point decoder).
4. INT8 mu_q + Latent-Shift Fine-Tuned Decoder (compensates for integer rounding drift).
5. INT16 mu_q + Latent-Shift Fine-Tuned Decoder.

Reports:
- PRD (%) [Percent Root-Mean-Square Difference]
- SNR (dB)
- R-peak / systolic timing jitter Delta t (ms)
- Peak amplitude error (%)
- Full Width at Half Maximum (FWHM) pulse duration error (ms)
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
from ml_pipeline.dataset import PhysiologicalDataset
from ml_pipeline.quantization import (
    compute_quantization_params,
    quantize_to_int,
    dequantize_from_int
)
from ml_pipeline.evaluate_morphology import MorphologicalEvaluator


def train_base_vae(
    model: Biotelemetry1DVAE,
    train_loader: DataLoader,
    epochs: int = 20,
    lr: float = 1e-3,
    beta: float = 1e-4,
    device: torch.device = torch.device('cpu')
) -> List[float]:
    """Train the base 1D-VAE on physiological waveforms."""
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
    """Reconstruct test signals under a specific quantization/fine-tuning configuration and evaluate."""
    model.eval()
    model.to(device)
    evaluator = MorphologicalEvaluator(sampling_rate=sampling_rate)

    test_tensor = torch.from_numpy(test_signals).unsqueeze(1).to(device)
    num_samples = len(test_signals)
    recon_signals = np.zeros_like(test_signals)

    dtype = np.int8 if bottleneck_bits == 8 else np.int16
    qmin = -128 if bottleneck_bits == 8 else -32768
    qmax = 127 if bottleneck_bits == 8 else 32767

    with torch.no_grad():
        for i in range(num_samples):
            x = test_tensor[i:i+1]
            mu = model.encoder.deterministic_encode(x, quantize=False)

            if mode == 'float32':
                # Float32 baseline: feed unquantized continuous mu directly to decoder
                z = mu
            else:
                # Quantize mu to discrete integer grid
                mu_np = mu.cpu().numpy().flatten()
                q_int = quantize_to_int(mu_np, scale, zp, dtype=dtype)
                # Dequantize back to float for server decoder
                deq_float = dequantize_from_int(q_int, scale, zp)
                z = torch.from_numpy(deq_float).unsqueeze(0).to(device)

            recon_x = model.decoder(z)
            recon_signals[i] = recon_x.squeeze().cpu().numpy()

    # Compute morphological and mathematical metrics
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


def run_ablation_experiment(
    epochs_base: int = 20,
    epochs_finetune: int = 6,
    num_train: int = 600,
    num_test: int = 150,
    signal_length: int = 256,
    latent_dim: int = 16,
    sampling_rate: float = 256.0,
    device_name: str = 'cpu'
):
    """Execute complete Harvard Edge-ML ablation benchmark across all 5 configurations."""
    device = torch.device(device_name if torch.cuda.is_available() and 'cuda' in device_name else 'cpu')
    print("=========================================================================")
    print(" Project Dolphin Hat v2.0 - Biotelemetry Compression Ablation Experiment")
    print(" Harvard Edge-ML Architecture: Deterministic VAE + Latent-Shift Fine-Tuning")
    print("=========================================================================\n")

    # 1. Create datasets
    print(f"[*] Generating physiological dataset (ECG/dive physiology, L={signal_length})...")
    train_dataset = PhysiologicalDataset(num_samples=num_train, length=signal_length,
                                         signal_type='ecg', sampling_rate=sampling_rate)
    test_dataset = PhysiologicalDataset(num_samples=num_test, length=signal_length,
                                        signal_type='ecg', sampling_rate=sampling_rate)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_signals = test_dataset.data.squeeze(1) # (N, L)

    # 2. Instantiate and train base 1D-VAE
    model_base = Biotelemetry1DVAE(in_channels=1, signal_length=signal_length,
                                   latent_dim=latent_dim, bottleneck_bits=8)
    train_base_vae(model_base, train_loader, epochs=epochs_base, lr=1e-3, beta=1e-4, device=device)

    # 3. Calibrate quantization parameters for INT8 and INT16
    print("\n[*] Calibrating latent quantization parameters across training distribution...")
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

    print(f"    INT8  Bottleneck: Scale={s8:.6f}, ZeroPoint={zp8}")
    print(f"    INT16 Bottleneck: Scale={s16:.8f}, ZeroPoint={zp16}")

    # Set parameters in base encoder
    model_base.encoder.latent_scale.fill_(s8)
    model_base.encoder.latent_zero_point.fill_(zp8)

    # 4. Prepare Models for Latent-Shift Fine-Tuning
    # Configuration D1: INT8 Latent-Shift Fine-Tuned Model
    print("\n[*] Fine-Tuning Decoder for INT8 Latent-Shift Compensation...")
    model_int8_ft = copy.deepcopy(model_base)
    model_int8_ft.bottleneck_bits = 8
    model_int8_ft.encoder.bottleneck_bits = 8
    model_int8_ft.encoder.latent_scale.fill_(s8)
    model_int8_ft.encoder.latent_zero_point.fill_(zp8)
    model_int8_ft.fine_tune_latent_shift(train_loader, epochs=epochs_finetune, lr=2e-4, device=device)

    # Configuration D2: INT16 Latent-Shift Fine-Tuned Model
    print("[*] Fine-Tuning Decoder for INT16 Latent-Shift Compensation...")
    model_int16_ft = copy.deepcopy(model_base)
    model_int16_ft.bottleneck_bits = 16
    model_int16_ft.encoder.bottleneck_bits = 16
    model_int16_ft.encoder.latent_scale.fill_(s16)
    model_int16_ft.encoder.latent_zero_point.fill_(zp16)
    model_int16_ft.fine_tune_latent_shift(train_loader, epochs=epochs_finetune, lr=2e-4, device=device)

    # 5. Run Benchmark Evaluations across all 5 Configurations
    print("\n[*] Running morphological benchmark on held-out test waveforms...")

    configs = [
        ("a) Float32 Baseline (unquantized)", model_base, 'float32', s8, zp8, 8, "1024 B (1x)"),
        ("b) PTQ INT8 (Naive Decoder)", model_base, 'int8', s8, zp8, 8, "16 B (64x)"),
        ("c) PTQ INT16 (Naive Decoder)", model_base, 'int16', s16, zp16, 16, "32 B (32x)"),
        ("d1) INT8 + Latent-Shift Fine-Tuned", model_int8_ft, 'int8', s8, zp8, 8, "16 B (64x)"),
        ("d2) INT16 + Latent-Shift Fine-Tuned", model_int16_ft, 'int16', s16, zp16, 16, "32 B (32x)")
    ]

    results = []
    for label, mdl, mode, sc, zp, bits, payload_info in configs:
        res = evaluate_model_configuration(mdl, test_signals, mode, sc, zp, bits, sampling_rate, device)
        res['label'] = label
        res['payload'] = payload_info
        results.append(res)

    # 6. Format and Print Results Tables
    print("\n" + "=" * 115)
    print(" PROJECT DOLPHIN HAT v2.0 — MORPHOLOGICAL COMPRESSION BENCHMARK RESULTS")
    print("=" * 115)

    headers = [
        "Architecture Configuration",
        "Payload (Comp)",
        "PRD (%)",
        "SNR (dB)",
        "Timing Jitter (ms)",
        "Amp Error (%)",
        "Duration Err (ms)"
    ]

    # Markdown Table
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for r in results:
        row = [
            f"**{r['label']}**",
            r['payload'],
            f"{r['prd_mean']:.2f} ± {r['prd_std']:.2f}",
            f"{r['snr_mean']:.2f} ± {r['snr_std']:.2f}",
            f"{r['timing_jitter_mean']:.2f} ms",
            f"{r['amp_error_mean']:.2f} %",
            f"{r['duration_error_mean']:.2f} ms"
        ]
        md_lines.append("| " + " | ".join(row) + " |")

    md_table = "\n".join(md_lines)
    print("\n" + md_table + "\n")

    # ASCII Table for terminal
    sep = "+---------------------------------------+---------------+---------------+---------------+--------------------+---------------+-------------------+"
    print(sep)
    printf_fmt = "| %-37s | %-13s | %-13s | %-13s | %-18s | %-13s | %-17s |"
    print(printf_fmt % tuple(headers))
    print(sep)
    for r in results:
        prd_str = f"{r['prd_mean']:.2f} %"
        snr_str = f"{r['snr_mean']:.2f} dB"
        jit_str = f"{r['timing_jitter_mean']:.2f} ms"
        amp_str = f"{r['amp_error_mean']:.2f} %"
        dur_str = f"{r['duration_error_mean']:.2f} ms"
        print(printf_fmt % (r['label'], r['payload'], prd_str, snr_str, jit_str, amp_str, dur_str))
    print(sep)

    # Key Architectural Takeaways
    print("\n[KEY ARCHITECTURAL FINDINGS]:")
    prd_b = results[1]['prd_mean']
    prd_d1 = results[3]['prd_mean']
    prd_rec = ((prd_b - prd_d1) / prd_b) * 100.0 if prd_b > 0 else 0.0

    print(f"1. Telemetry Payload Reduction: INT8 compresses raw 1024-byte float32 window to 16 bytes (64x reduction).")
    print(f"2. Latent-Shift Compensation: Decoder fine-tuning recovers PRD from {prd_b:.2f}% down to {prd_d1:.2f}% (a {prd_rec:.1f}% relative improvement).")
    print(f"3. Morphological Peak Preservation: R-peak timing jitter is kept within ~{results[3]['timing_jitter_mean']:.2f} ms, preserving cardiac rhythm analysis.")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run 1D-VAE Morphological Compression Ablation Benchmark")
    parser.add_argument('--epochs-base', type=int, default=18, help="Epochs for base VAE training")
    parser.add_argument('--epochs-finetune', type=int, default=5, help="Epochs for latent-shift fine-tuning")
    parser.add_argument('--num-train', type=int, default=500, help="Number of training waveforms")
    parser.add_argument('--num-test', type=int, default=100, help="Number of test waveforms")
    parser.add_argument('--device', type=str, default='cpu', help="Torch device (cpu or cuda)")
    args = parser.parse_args()

    run_ablation_experiment(
        epochs_base=args.epochs_base,
        epochs_finetune=args.epochs_finetune,
        num_train=args.num_train,
        num_test=args.num_test,
        device_name=args.device
    )
