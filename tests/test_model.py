"""Unit tests for 1D-VAE, Deterministic Encoder, and Latent-Shift Fine-Tuning."""

import os
import sys
import unittest
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml_pipeline.model import Biotelemetry1DVAE, Biotelemetry1DEncoder, Biotelemetry1DDecoder
from ml_pipeline.dataset import PhysiologicalDataset
from ml_pipeline.quantization import compute_quantization_params, quantize_to_int, dequantize_from_int


class Test1DVAEArchitecture(unittest.TestCase):
    def setUp(self):
        self.signal_length = 256
        self.latent_dim = 16
        self.model = Biotelemetry1DVAE(
            in_channels=1,
            signal_length=self.signal_length,
            latent_dim=self.latent_dim,
            bottleneck_bits=8
        )

    def test_forward_dimensions(self):
        """Verify encoder downsampling and decoder upsampling dimension preservation."""
        x = torch.randn(4, 1, self.signal_length)
        recon_x, mu, log_var = self.model(x, deterministic=False)

        self.assertEqual(recon_x.shape, (4, 1, self.signal_length))
        self.assertEqual(mu.shape, (4, self.latent_dim))
        self.assertEqual(log_var.shape, (4, self.latent_dim))

    def test_deterministic_edge_encoding_no_sampling(self):
        """Verify deterministic mode yields bit-exact identical latents (no stochastic noise)."""
        x = torch.randn(2, 1, self.signal_length)
        self.model.eval()

        # Two consecutive deterministic forward passes must be identical
        mu1 = self.model.encoder.deterministic_encode(x)
        mu2 = self.model.encoder.deterministic_encode(x)

        self.assertTrue(torch.equal(mu1, mu2), "Deterministic encoder must produce identical outputs without noise!")

    def test_quantized_latent_conversion(self):
        """Verify integer quantization (INT8) of encoder outputs."""
        x = torch.randn(1, 1, self.signal_length)
        q_int, scale, zp = self.model.encoder.get_quantized_integers(x)

        self.assertEqual(q_int.dtype, np.int8)
        self.assertEqual(q_int.shape, (1, self.latent_dim))
        self.assertTrue(np.all(q_int >= -128) and np.all(q_int <= 127))

        # Reconstruct on server from quantized integer payload
        recon = self.model.decode_from_quantized(q_int, scale, zp)
        self.assertEqual(recon.shape, (1, 1, self.signal_length))

    def test_int16_bottleneck_option(self):
        """Verify INT16 high-resolution bottleneck support."""
        model_int16 = Biotelemetry1DVAE(
            in_channels=1,
            signal_length=self.signal_length,
            latent_dim=self.latent_dim,
            bottleneck_bits=16
        )
        x = torch.randn(1, 1, self.signal_length)
        q_int, scale, zp = model_int16.encoder.get_quantized_integers(x)

        self.assertEqual(q_int.dtype, np.int16)
        self.assertTrue(np.all(q_int >= -32768) and np.all(q_int <= 32767))

    def test_latent_shift_fine_tuning_loop(self):
        """Verify latent-shift fine-tuning freezes encoder and updates decoder."""
        dataset = PhysiologicalDataset(num_samples=20, length=self.signal_length)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4)

        # Record initial weights of encoder and decoder
        initial_enc_weight = self.model.encoder.stage1.conv.weight.clone()
        initial_dec_weight = self.model.decoder.final_conv.weight.clone()

        # Run 2 epochs of latent-shift fine-tuning
        history = self.model.fine_tune_latent_shift(loader, epochs=2, lr=1e-3)

        self.assertEqual(len(history), 2)
        # Encoder weights MUST be frozen (identical)
        self.assertTrue(torch.equal(self.model.encoder.stage1.conv.weight, initial_enc_weight),
                        "Encoder weights must remain frozen during latent-shift fine-tuning!")
        # Decoder weights MUST be updated
        self.assertFalse(torch.equal(self.model.decoder.final_conv.weight, initial_dec_weight),
                         "Decoder weights must be updated to adapt to the quantization grid!")

    def test_film_conditioning_modulation(self):
        """Verify FiLM conditioning behavior in Biotelemetry1DDecoder.
        - Zero flags (FLAG_OK) / None produce identical output (identity modulation).
        - Non-zero flags modulate layer features.
        """
        decoder = Biotelemetry1DDecoder(out_channels=1, output_length=self.signal_length,
                                       latent_dim=self.latent_dim, num_flags=4)
        decoder.eval()
        z = torch.randn(2, self.latent_dim)

        # 1. Unconditioned vs Zero flags:
        out_none = decoder(z, flags=None)
        out_zeros = decoder(z, flags=torch.zeros(2, 4))
        self.assertTrue(torch.allclose(out_none, out_zeros, atol=1e-5),
                        "Zero-flag modulation must match unconditioned identity pass!")

        # 2. Modify FiLM weights to simulate trained parameters
        torch.manual_seed(42)
        with torch.no_grad():
            decoder.film1.fc.weight.copy_(torch.randn_like(decoder.film1.fc.weight))
            decoder.film1.fc.bias.copy_(torch.randn_like(decoder.film1.fc.bias))

        flags_pvc = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]) # FLAG_ANOMALY
        flags_brady = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]) # FLAG_BRADYCARDIA

        out_pvc = decoder(z, flags=flags_pvc)
        out_brady = decoder(z, flags=flags_brady)

        self.assertFalse(torch.allclose(out_pvc, out_brady, atol=1e-3),
                         "Different flag conditionings must produce specialized waveform modulations!")


if __name__ == '__main__':
    unittest.main()
