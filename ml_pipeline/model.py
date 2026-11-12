"""Project Dolphin Hat v2.0 - 1D Physiological Waveform VAE.

Architectural highlights:
- Strided 1D convolutions (strictly NO destructive global pooling).
- Deterministic edge encoder mode: strips out Gaussian stochastic sampling (eps ~ N(0, I))
  and skips log_var computation for MCU firmware parity.
- Quantization-Aware Training (QAT) support with INT8 / INT16 bottleneck options.
- Latent-Shift Fine-Tuning: freezes quantized encoder and fine-tunes the floating-point
  server decoder directly on discrete quantized latent outputs to eliminate fixed-point rounding drift.
"""

from typing import Tuple, Dict, Any, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from ml_pipeline.quantization import (
    compute_quantization_params,
    quantize_to_int,
    dequantize_from_int,
    FakeQuantizeSTE,
)


class Conv1DBlock(nn.Module):
    """1D Strided Convolutional block with LeakyReLU activation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int, padding: int):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True
        )
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class TransposeConv1DBlock(nn.Module):
    """1D Transposed Convolutional block for morphological upsampling."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int, padding: int, output_padding: int = 1):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=True
        )
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.deconv(x))


class Biotelemetry1DEncoder(nn.Module):
    """Deterministic Edge-compatible 1D Convolutional Encoder.

    Downsamples input time-series waveforms via 4 progressive stride-2 stages
    (total downsampling factor = 16x) without global pooling to preserve phase and
    spatial/temporal localized peak features.
    """

    def __init__(self, in_channels: int = 1, input_length: int = 256,
                 latent_dim: int = 16, bottleneck_bits: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.input_length = input_length
        self.latent_dim = latent_dim
        self.bottleneck_bits = bottleneck_bits  # 8 for INT8, 16 for INT16

        # Feature extraction layers (Strided 1D Convolutions)
        # 256 -> 128 -> 64 -> 32 -> 16
        self.stage1 = Conv1DBlock(in_channels, 16, kernel_size=7, stride=2, padding=3)
        self.stage2 = Conv1DBlock(16, 32, kernel_size=5, stride=2, padding=2)
        self.stage3 = Conv1DBlock(32, 64, kernel_size=5, stride=2, padding=2)
        self.stage4 = Conv1DBlock(64, 64, kernel_size=5, stride=2, padding=2)

        self.flattened_dim = 64 * (input_length // 16)

        # Projection heads
        # mu head is used on both server & MCU
        self.fc_mu = nn.Linear(self.flattened_dim, latent_dim)
        # log_var head is used ONLY during server-side VAE training; never invoked on MCU
        self.fc_log_var = nn.Linear(self.flattened_dim, latent_dim)

        # Quantization state
        self.qat_enabled = False
        self.register_buffer('latent_scale', torch.tensor(1.0))
        self.register_buffer('latent_zero_point', torch.tensor(0.0))

        if bottleneck_bits == 8:
            self.qmin, self.qmax = -128, 127
        elif bottleneck_bits == 16:
            self.qmin, self.qmax = -32768, 32767
        else:
            raise ValueError(f"Unsupported bottleneck_bits: {bottleneck_bits}. Choose 8 or 16.")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map hierarchy."""
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full stochastic forward pass (server-side training only)."""
        feat = self.forward_features(x)
        mu = self.fc_mu(feat)
        log_var = self.fc_log_var(feat)
        return mu, log_var

    def deterministic_encode(self, x: torch.Tensor, quantize: bool = False) -> torch.Tensor:
        """Deterministic Edge Encoder execution (matches ESP32-S3 firmware).

        Strips out all Gaussian sampling (eps ~ N(0, I)) and bypasses the log_var head entirely.
        """
        feat = self.forward_features(x)
        mu = self.fc_mu(feat)
        if quantize:
            # Simulate or apply exact integer quantization grid
            if self.qat_enabled:
                mu = FakeQuantizeSTE.apply(mu, self.latent_scale, self.latent_zero_point,
                                           self.qmin, self.qmax)
            else:
                scale = self.latent_scale.item()
                zp = int(self.latent_zero_point.item())
                q = torch.clamp(torch.round(mu / scale) + zp, self.qmin, self.qmax)
                mu = (q - zp) * scale
        return mu

    def get_quantized_integers(self, x: torch.Tensor) -> Tuple[np.ndarray, float, int]:
        """Extract exact integer array for MCU telemetry payload."""
        self.eval()
        with torch.no_grad():
            feat = self.forward_features(x)
            mu = self.fc_mu(feat).cpu().numpy()

        scale = self.latent_scale.item()
        zp = int(self.latent_zero_point.item())
        dtype = np.int8 if self.bottleneck_bits == 8 else np.int16
        q_int = quantize_to_int(mu, scale, zp, dtype=dtype)
        return q_int, scale, zp

    def calibrate_quantization(self, dataloader, device: torch.device, num_batches: int = 20):
        """Calibrate latent scale and zero-point parameters across dataset batches."""
        self.eval()
        min_vals = []
        max_vals = []
        with torch.no_grad():
            for idx, batch in enumerate(dataloader):
                if idx >= num_batches:
                    break
                if isinstance(batch, (list, tuple)):
                    x = batch[0]
                else:
                    x = batch
                x = x.to(device)
                feat = self.forward_features(x)
                mu = self.fc_mu(feat)
                min_vals.append(mu.min().item())
                max_vals.append(mu.max().item())

        overall_min = min(min_vals) if min_vals else -3.0
        overall_max = max(max_vals) if max_vals else 3.0
        scale, zp = compute_quantization_params(overall_min, overall_max, self.qmin, self.qmax)
        self.latent_scale.fill_(scale)
        self.latent_zero_point.fill_(zp)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (FiLM) layer.
    Computes scale (gamma) and shift (beta) from the conditioning flag vector:
        h_modulated = (1 + gamma) * h + beta
    Weights and biases are initialized to zero so unconditioned or initial modulation is identity.
    """

    def __init__(self, num_flags: int, num_channels: int):
        super().__init__()
        self.fc = nn.Linear(num_flags, num_channels * 2)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, h: torch.Tensor, flags: Optional[torch.Tensor] = None) -> torch.Tensor:
        if flags is None:
            return h
        if flags.dtype != torch.float32:
            flags = flags.float()
        if flags.dim() == 1 and h.dim() == 3:
            flags = flags.unsqueeze(0).expand(h.size(0), -1)

        params = self.fc(flags)
        gamma, beta = torch.chunk(params, 2, dim=-1)
        gamma = gamma.unsqueeze(-1)  # (B, C, 1)
        beta = beta.unsqueeze(-1)    # (B, C, 1)
        return (1.0 + gamma) * h + beta


class Biotelemetry1DDecoder(nn.Module):
    """Server-side Morphological Reconstruction Decoder.

    Reconstructs the original 1D physiological time-series from the latent vector.
    Supports Feature-wise Linear Modulation (FiLM) conditioning: accepts the MCU's
    4-bit physiological status bitmask (FLAG_LEAD_OFF, FLAG_HIGH_ARTIFACT,
    FLAG_BRADYCARDIA, FLAG_ANOMALY) via scale and shift parameters across transposed
    convolutional layers. This costs 0 extra MACs on the MCU and 0 extra telemetry
    bytes while allowing the server decoder to specialize across cardiac regimes.
    """

    def __init__(self, out_channels: int = 1, output_length: int = 256,
                 latent_dim: int = 16, num_flags: int = 4):
        super().__init__()
        self.out_channels = out_channels
        self.output_length = output_length
        self.latent_dim = latent_dim
        self.num_flags = num_flags

        # Conditioning projection from 4-bit status flags to latent space
        self.flag_proj = nn.Linear(num_flags, latent_dim, bias=False)
        nn.init.zeros_(self.flag_proj.weight)

        self.initial_length = output_length // 16
        self.initial_channels = 64
        self.fc_project = nn.Linear(latent_dim, self.initial_channels * self.initial_length)

        # Transposed Convolutional stages with FiLM modulation
        # 16 -> 32 -> 64 -> 128 -> 256
        self.film0 = FiLMLayer(num_flags, 64)
        self.stage1 = TransposeConv1DBlock(64, 64, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.film1 = FiLMLayer(num_flags, 64)
        self.stage2 = TransposeConv1DBlock(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.film2 = FiLMLayer(num_flags, 32)
        self.stage3 = TransposeConv1DBlock(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.film3 = FiLMLayer(num_flags, 16)

        # Final projection to raw signal amplitude
        self.final_conv = nn.ConvTranspose1d(
            16,
            out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            output_padding=1,
            bias=True
        )

    def forward(self, z: torch.Tensor, flags: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Decode latent vector z -> reconstructed waveform, conditioned on status flags."""
        if flags is not None:
            if flags.dtype != torch.float32:
                flags = flags.float()
            if flags.dim() == 1 and z.dim() == 2:
                flags = flags.unsqueeze(0).expand(z.size(0), -1)
            z = z + self.flag_proj(flags)

        x = self.fc_project(z)
        x = x.view(-1, self.initial_channels, self.initial_length)
        x = self.film0(x, flags)
        x = self.stage1(x)
        x = self.film1(x, flags)
        x = self.stage2(x)
        x = self.film2(x, flags)
        x = self.stage3(x)
        x = self.film3(x, flags)
        x = self.final_conv(x)
        return x


def extract_physiological_flags(x_batch: torch.Tensor) -> torch.Tensor:
    """Extracts 4-bit status flags matching MCU O(N) integer analysis:
    Bits: [FLAG_LEAD_OFF, FLAG_HIGH_ARTIFACT, FLAG_BRADYCARDIA, FLAG_ANOMALY].
    Returns shape: (batch_size, 4).
    """
    b_sz = x_batch.size(0)
    flags = torch.zeros(b_sz, 4, device=x_batch.device, dtype=torch.float32)
    x_np = x_batch.detach().cpu().numpy()

    for i in range(b_sz):
        sig = x_np[i].flatten()
        val_range = float(np.ptp(sig))
        slew = float(np.mean(np.abs(np.diff(sig)))) if len(sig) > 1 else 0.0

        peaks = (sig > 0.45)
        p_count = int(np.sum((peaks[1:] & ~peaks[:-1])))

        if val_range < 0.05:
            flags[i, 0] = 1.0 # FLAG_LEAD_OFF
        if slew > 0.15:
            flags[i, 1] = 1.0 # FLAG_HIGH_ARTIFACT
        if p_count <= 1 and val_range >= 0.20:
            flags[i, 2] = 1.0 # FLAG_BRADYCARDIA
        if float(np.min(sig)) < -0.40:
            flags[i, 3] = 1.0 # FLAG_ANOMALY

    return flags


class Biotelemetry1DVAE(nn.Module):
    """Full 1D-VAE system for Project Dolphin Hat."""

    def __init__(self, in_channels: int = 1, signal_length: int = 256,
                 latent_dim: int = 16, bottleneck_bits: int = 8, num_flags: int = 4):
        super().__init__()
        self.signal_length = signal_length
        self.latent_dim = latent_dim
        self.bottleneck_bits = bottleneck_bits
        self.num_flags = num_flags

        self.encoder = Biotelemetry1DEncoder(
            in_channels=in_channels,
            input_length=signal_length,
            latent_dim=latent_dim,
            bottleneck_bits=bottleneck_bits
        )
        self.decoder = Biotelemetry1DDecoder(
            out_channels=in_channels,
            output_length=signal_length,
            latent_dim=latent_dim,
            num_flags=num_flags
        )

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Gaussian stochastic sampling (training only)."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor, flags: Optional[torch.Tensor] = None,
                deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass conditioned on physiological flags."""
        mu, log_var = self.encoder(x)
        if deterministic or not self.training:
            z = mu
        else:
            z = self.reparameterize(mu, log_var)

        if flags is None and self.num_flags > 0:
            flags = extract_physiological_flags(x)

        recon_x = self.decoder(z, flags=flags)
        return recon_x, mu, log_var

    def loss_function(self, recon_x: torch.Tensor, x: torch.Tensor,
                      mu: torch.Tensor, log_var: torch.Tensor,
                      beta: float = 1.0, alpha_focal: float = 0.0) -> Dict[str, torch.Tensor]:
        """Beta-VAE loss with MSE/Focal reconstruction + KL divergence."""
        if alpha_focal > 0.0:
            w_t = 1.0 + alpha_focal * (x ** 2)
            recon_loss = torch.mean(w_t * ((recon_x - x) ** 2))
        else:
            recon_loss = F.mse_loss(recon_x, x, reduction='mean')

        # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kld_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        total_loss = recon_loss + beta * kld_loss
        return {
            'loss': total_loss,
            'recon_loss': recon_loss,
            'kld_loss': kld_loss
        }

    def decode_from_quantized(self, q_int: np.ndarray, scale: float, zero_point: int,
                              flags: Optional[np.ndarray] = None,
                              device: Optional[torch.device] = None) -> np.ndarray:
        """Server-side decoding from received telemetry integer payload and status flags."""
        deq_float = dequantize_from_int(q_int, scale, zero_point)
        z = torch.from_numpy(deq_float)
        if device is not None:
            z = z.to(device)

        flags_t = None
        if flags is not None:
            flags_t = torch.from_numpy(np.asarray(flags, dtype=np.float32))
            if device is not None:
                flags_t = flags_t.to(device)

        self.decoder.eval()
        with torch.no_grad():
            recon = self.decoder(z, flags=flags_t).cpu().numpy()
        return recon

    def calibrate_quantization(self, dataloader, device: torch.device,
                               num_batches: int = 30, percentile_clip: float = 99.5):
        """Calibrate latent scale and zero-point parameters using robust percentile clipping.
        Protects against extreme PVC spikes diluting the dynamic range of Normal Sinus Rhythm.
        """
        self.eval()
        all_mus = []
        with torch.no_grad():
            for idx, batch in enumerate(dataloader):
                if idx >= num_batches:
                    break
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x = x.to(device)
                feat = self.encoder.forward_features(x)
                mu = self.encoder.fc_mu(feat)
                all_mus.append(mu.cpu().numpy().flatten())

        if all_mus:
            all_mus_arr = np.concatenate(all_mus)
            p_low = float(np.percentile(all_mus_arr, 100.0 - percentile_clip))
            p_high = float(np.percentile(all_mus_arr, percentile_clip))
        else:
            p_low, p_high = -3.0, 3.0

        scale, zp = compute_quantization_params(p_low, p_high, self.encoder.qmin, self.encoder.qmax)
        self.encoder.latent_scale.fill_(scale)
        self.encoder.latent_zero_point.fill_(zp)

    def fine_tune_latent_shift(
        self,
        dataloader,
        epochs: int = 6,
        lr: float = 3e-4,
        lambda_deriv: float = 0.25,
        alpha_focal: float = 4.0,
        mode: str = 'int8',
        use_flags: bool = True,
        device: torch.device = torch.device('cpu')
    ) -> list:
        """Phase 2: Latent-Shift Fine-Tuning with FiLM Conditioning, Derivative Loss & Focal QRS Weighting."""
        self.to(device)
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

        for param in self.decoder.parameters():
            param.requires_grad = True
        self.decoder.train()

        optimizer = torch.optim.Adam(self.decoder.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        history = []

        scale = self.encoder.latent_scale.item()
        zp = int(self.encoder.latent_zero_point.item())
        dtype = np.int8 if mode == 'int8' else np.int16

        for epoch in range(epochs):
            total_loss = 0.0
            count = 0

            for batch in dataloader:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x = x.to(device)

                flags_t = extract_physiological_flags(x) if use_flags else None

                with torch.no_grad():
                    mu = self.encoder.deterministic_encode(x, quantize=False)
                    if mode == 'float32':
                        z_in = mu
                    else:
                        mu_np = mu.cpu().numpy()
                        q_int = quantize_to_int(mu_np, scale, zp, dtype=dtype)
                        deq_np = dequantize_from_int(q_int, scale, zp)
                        z_in = torch.from_numpy(deq_np).to(device)

                optimizer.zero_grad()
                recon_x = self.decoder(z_in, flags=flags_t)

                if alpha_focal > 0.0:
                    w_t = 1.0 + alpha_focal * (x ** 2)
                    loss_mse = torch.mean(w_t * ((recon_x - x) ** 2))
                    w_diff = 0.5 * (w_t[:, :, 1:] + w_t[:, :, :-1])
                    diff_recon = recon_x[:, :, 1:] - recon_x[:, :, :-1]
                    diff_target = x[:, :, 1:] - x[:, :, :-1]
                    loss_deriv = torch.mean(w_diff * ((diff_recon - diff_target) ** 2))
                else:
                    loss_mse = F.mse_loss(recon_x, x)
                    diff_recon = recon_x[:, :, 1:] - recon_x[:, :, :-1]
                    diff_target = x[:, :, 1:] - x[:, :, :-1]
                    loss_deriv = F.mse_loss(diff_recon, diff_target)

                loss = loss_mse + lambda_deriv * loss_deriv
                loss.backward()
                optimizer.step()

                b_sz = x.size(0)
                total_loss += loss.item() * b_sz
                count += b_sz

            scheduler.step()
            history.append(total_loss / max(1, count))

        return history
