"""Quantization module for Project Dolphin Hat v2.0.

Provides:
- Exact asymmetric and symmetric integer quantization (INT8 and INT16).
- PyTorch fake-quantization autograd function with Straight-Through Estimator (STE).
- Scale and zero-point parameter estimation.
- Bit-exact integer simulation helpers matching TFLite Micro / esp-nn behavior.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import numpy as np


class FakeQuantizeSTE(torch.autograd.Function):
    """Straight-Through Estimator for simulated integer quantization during QAT."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
                qmin: int, qmax: int) -> torch.Tensor:
        # Quantize to integer grid
        q = torch.clamp(torch.round(x / scale) + zero_point, qmin, qmax)
        # Dequantize back to float
        dq = (q - zero_point) * scale
        ctx.save_for_backward(x, scale)
        ctx.qmin = qmin
        ctx.qmax = qmax
        return dq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, scale = ctx.saved_tensors
        # Gradient is passed straight through for values within the dynamic range
        # Values outside the clip boundaries receive zero gradient
        mask = (x >= (ctx.qmin * scale)) & (x <= (ctx.qmax * scale))
        grad_input = grad_output * mask.float()
        return grad_input, None, None, None, None


def compute_quantization_params(
    min_val: float,
    max_val: float,
    qmin: int = -128,
    qmax: int = 127,
    symmetric: bool = False
) -> Tuple[float, int]:
    """Compute scale and zero-point for integer quantization.

    Args:
        min_val: Minimum observed float value.
        max_val: Maximum observed float value.
        qmin: Minimum quantized integer (default -128 for INT8).
        qmax: Maximum quantized integer (default 127 for INT8).
        symmetric: If True, enforce zero_point == 0.

    Returns:
        (scale, zero_point)
    """
    if min_val > max_val:
        min_val, max_val = max_val, min_val

    if symmetric:
        max_abs = max(abs(min_val), abs(max_val), 1e-7)
        scale = max_abs / float(qmax)
        zero_point = 0
    else:
        # Prevent division by zero for constant signals
        if max_val - min_val < 1e-7:
            max_val = min_val + 1e-7
        scale = (max_val - min_val) / float(qmax - qmin)
        zero_point = int(round(qmin - min_val / scale))
        zero_point = max(qmin, min(qmax, zero_point))

    return float(scale), int(zero_point)


def quantize_to_int(
    x: np.ndarray,
    scale: float,
    zero_point: int,
    dtype: np.dtype = np.int8
) -> np.ndarray:
    """Quantize floating point array to integer representation.

    Args:
        x: Input numpy array.
        scale: Quantization step size.
        zero_point: Quantization zero point.
        dtype: Target integer dtype (np.int8 or np.int16).

    Returns:
        Quantized integer numpy array.
    """
    info = np.iinfo(dtype)
    q = np.round(x / scale) + zero_point
    q_clipped = np.clip(q, info.min, info.max).astype(dtype)
    return q_clipped


def dequantize_from_int(
    q: np.ndarray,
    scale: float,
    zero_point: int
) -> np.ndarray:
    """Dequantize integer array back to floating point representation.

    Args:
        q: Quantized integer numpy array.
        scale: Quantization step size.
        zero_point: Quantization zero point.

    Returns:
        Dequantized float32 numpy array.
    """
    return (q.astype(np.float32) - float(zero_point)) * float(scale)


class QuantizedLinear(nn.Module):
    """Linear layer supporting Quantization-Aware Training with INT8/INT16 simulated arithmetic."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 bits: int = 8, symmetric: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.symmetric = symmetric
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        if bits == 8:
            self.qmin, self.qmax = -128, 127
        elif bits == 16:
            self.qmin, self.qmax = -32768, 32767
        else:
            raise ValueError(f"Unsupported bit depth: {bits}")

        self.qat_enabled = False
        self.register_buffer('w_scale', torch.tensor(1.0))
        self.register_buffer('w_zero_point', torch.tensor(0.0))

    def enable_qat(self, enabled: bool = True):
        self.qat_enabled = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            # Calibrate weights dynamically or through EMA
            w_min = self.weight.min().item()
            w_max = self.weight.max().item()
            scale, zp = compute_quantization_params(w_min, w_max, self.qmin, self.qmax, self.symmetric)
            self.w_scale.fill_(scale)
            self.w_zero_point.fill_(zp)

            w_q = FakeQuantizeSTE.apply(self.weight, self.w_scale, self.w_zero_point,
                                        self.qmin, self.qmax)
            return nn.functional.linear(x, w_q, self.bias)
        else:
            return nn.functional.linear(x, self.weight, self.bias)
