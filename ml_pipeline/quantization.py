"""Quantization module for Project Dolphin Hat v2.0.

Provides:
- Exact asymmetric and symmetric integer quantization (INT8 and INT16).
- Bit-exact fixed-point multiplier math (MultiplyByQuantizedMultiplier)
  matching TFLite Micro, esp-nn, and CMSIS-NN arithmetic.
- Layer calibration and parameter extraction for end-to-end integer Conv1D execution.
- Straight-Through Estimator (STE) for Quantization-Aware Training.
"""

from typing import Tuple, Dict, Any, List, Optional
import math
import numpy as np
import torch
import torch.nn as nn


def saturating_rounding_doubling_high_mul(a: int, b: int) -> int:
    """Bit-exact match to gemmlowp / TFLite Micro SaturatingRoundingDoublingHighMul.
    Multiplies two 32-bit signed ints, doubles the result, and takes top 32 bits with rounding.
    """
    if a == -2147483648 and b == -2147483648:
        return 2147483647
    a64 = int(a)
    b64 = int(b)
    ab = a64 * b64
    nudge = (1 << 30) if ab >= 0 else (1 - (1 << 30))
    res = (ab + nudge) // (1 << 31)
    if res > 2147483647:
        return 2147483647
    if res < -2147483648:
        return -2147483648
    return int(res)


def rounding_divide_by_pot(x: int, exponent: int) -> int:
    """Bit-exact match to TFLite Micro RoundingDivideByPOT.
    Divides signed int32 by 2^exponent with symmetric rounding (round half away from zero).
    """
    if exponent <= 0:
        return int(x)
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return int((x >> exponent) + (1 if remainder > threshold else 0))


def multiply_by_quantized_multiplier(val: int, multiplier: int, shift: int) -> int:
    """Bit-exact match to TFLite Micro / esp-nn MultiplyByQuantizedMultiplier."""
    if shift < 0:
        return saturating_rounding_doubling_high_mul(val * (1 << (-shift)), multiplier)
    return rounding_divide_by_pot(saturating_rounding_doubling_high_mul(val, multiplier), shift)


def quantize_multiplier(real_multiplier: float) -> Tuple[int, int]:
    """Decompose float multiplier into integer multiplier M0 and right shift.
    real_multiplier = M0 * 2^(-31) * 2^(-shift).
    Returns (multiplier_int32, shift_right).
    """
    if real_multiplier <= 0.0:
        return 0, 0
    significand, exponent = math.frexp(real_multiplier)
    s64 = int(round(significand * (1 << 31)))
    if s64 == (1 << 31):
        s64 //= 2
        exponent += 1
    # TFLite Micro uses right shift convention: exponent <= 0 -> shift >= 0
    shift = -exponent
    if shift < -31:
        return 0, 0
    return int(s64), int(shift)


def compute_quantization_params(
    min_val: float,
    max_val: float,
    qmin: int = -128,
    qmax: int = 127,
    symmetric: bool = False
) -> Tuple[float, int]:
    """Compute scale and zero-point for integer quantization."""
    if min_val > max_val:
        min_val, max_val = max_val, min_val

    if symmetric:
        max_abs = max(abs(min_val), abs(max_val), 1e-7)
        scale = max_abs / float(qmax)
        zero_point = 0
    else:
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
    """Quantize floating point array to integer representation."""
    info = np.iinfo(dtype)
    q = np.round(x / scale) + zero_point
    return np.clip(q, info.min, info.max).astype(dtype)


def dequantize_from_int(
    q: np.ndarray,
    scale: float,
    zero_point: int
) -> np.ndarray:
    """Dequantize integer array back to floating point representation."""
    return (q.astype(np.float32) - float(zero_point)) * float(scale)


class FakeQuantizeSTE(torch.autograd.Function):
    """Straight-Through Estimator for simulated integer quantization during QAT."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
                qmin: int, qmax: int) -> torch.Tensor:
        q = torch.clamp(torch.round(x / scale) + zero_point, qmin, qmax)
        dq = (q - zero_point) * scale
        ctx.save_for_backward(x, scale)
        ctx.qmin = qmin
        ctx.qmax = qmax
        return dq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, scale = ctx.saved_tensors
        mask = (x >= (ctx.qmin * scale)) & (x <= (ctx.qmax * scale))
        return grad_output * mask.float(), None, None, None, None


class IntegerConv1DLayer:
    """True Integer Fixed-Point Conv1D execution matching esp-nn / TFLM."""

    def __init__(
        self,
        weights_int8: np.ndarray,      # (out_ch, in_ch, kernel_size)
        biases_int32: np.ndarray,      # (out_ch,)
        stride: int,
        padding: int,
        input_zero_point: int,
        output_zero_point: int,
        multiplier: int,
        shift: int,
        alpha_multiplier: int = 214748365, # ~0.1 for LeakyReLU
        alpha_shift: int = 0
    ):
        self.weights = weights_int8.astype(np.int8)
        self.biases = biases_int32.astype(np.int32)
        self.stride = stride
        self.padding = padding
        self.in_zp = int(input_zero_point)
        self.out_zp = int(output_zero_point)
        self.multiplier = int(multiplier)
        self.shift = int(shift)
        self.alpha_multiplier = int(alpha_multiplier)
        self.alpha_shift = int(alpha_shift)

        self.out_channels, self.in_channels, self.kernel_size = self.weights.shape

    def forward(self, in_act: np.ndarray) -> np.ndarray:
        """Execute true integer 1D convolution on int8 input activation."""
        # in_act shape: (in_channels, in_len)
        in_len = in_act.shape[1]
        out_len = (in_len + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_act = np.zeros((self.out_channels, out_len), dtype=np.int8)

        half_k = self.kernel_size // 2

        for oc in range(self.out_channels):
            bias = int(self.biases[oc])
            w_oc = self.weights[oc]  # (in_channels, kernel_size)

            for ol in range(out_len):
                in_center = ol * self.stride - self.padding + half_k
                acc = bias

                for ic in range(self.in_channels):
                    in_ch_data = in_act[ic]
                    w_ic = w_oc[ic]

                    for k in range(self.kernel_size):
                        in_pos = in_center - half_k + k
                        if 0 <= in_pos < in_len:
                            # int32 accumulation: (val - in_zp) * w
                            x_val = int(in_ch_data[in_pos]) - self.in_zp
                            acc += x_val * int(w_ic[k])

                # Fixed-point requantization
                scaled = multiply_by_quantized_multiplier(acc, self.multiplier, self.shift)

                # LeakyReLU(0.1) in fixed point
                if scaled < 0:
                    scaled = multiply_by_quantized_multiplier(scaled, self.alpha_multiplier, self.alpha_shift)

                # Add output zero point and clamp to int8
                out_val = scaled + self.out_zp
                if out_val < -128:
                    out_val = -128
                elif out_val > 127:
                    out_val = 127

                out_act[oc, ol] = np.int8(out_val)

        return out_act


class IntegerDenseLayer:
    """True Integer Fixed-Point Dense / Linear projection matching esp-nn / TFLM."""

    def __init__(
        self,
        weights_int8: np.ndarray,      # (out_features, in_features)
        biases_int32: np.ndarray,      # (out_features,)
        input_zero_point: int,
        output_zero_point: int,
        multiplier: int,
        shift: int,
        output_bits: int = 8
    ):
        self.weights = weights_int8.astype(np.int8)
        self.biases = biases_int32.astype(np.int32)
        self.in_zp = int(input_zero_point)
        self.out_zp = int(output_zero_point)
        self.multiplier = int(multiplier)
        self.shift = int(shift)
        self.output_bits = output_bits
        self.out_features, self.in_features = self.weights.shape

    def forward(self, in_act: np.ndarray) -> np.ndarray:
        """Execute true integer dense layer."""
        in_flat = in_act.flatten()
        out_dtype = np.int8 if self.output_bits == 8 else np.int16
        qmin = -128 if self.output_bits == 8 else -32768
        qmax = 127 if self.output_bits == 8 else 32767

        out = np.zeros(self.out_features, dtype=out_dtype)

        for oc in range(self.out_features):
            acc = int(self.biases[oc])
            w_row = self.weights[oc]

            for ic in range(self.in_features):
                x_val = int(in_flat[ic]) - self.in_zp
                acc += x_val * int(w_row[ic])

            scaled = multiply_by_quantized_multiplier(acc, self.multiplier, self.shift)
            out_val = scaled + self.out_zp
            if out_val < qmin:
                out_val = qmin
            elif out_val > qmax:
                out_val = qmax
            out[oc] = out_dtype(out_val)

        return out
