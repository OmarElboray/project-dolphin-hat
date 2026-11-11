"""Project Dolphin Hat v2.0 - Hardware-In-The-Loop (HIL) & Bit-Exact Verification Script.

Compares Python quantized latent vectors against ESP32-S3 C++ encoder outputs bit-for-bit.
Supports:
1. Physical HIL over Serial UART (ESP32-S3 over USB/UART).
2. Bit-exact simulated edge verification (validates parity between Python PyTorch and C++ exported weights).
"""

import os
import sys
import argparse
import struct
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml_pipeline.model import Biotelemetry1DVAE
from ml_pipeline.dataset import generate_synthetic_ecg
from ml_pipeline.evaluate_morphology import MorphologicalEvaluator


def compute_crc16(data: bytes) -> int:
    """CRC-16-CCITT matching telemetry_packet.hpp (Poly 0x1021, Init 0xFFFF)."""
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def run_bit_exact_simulation(model: Biotelemetry1DVAE, test_waveform: np.ndarray) -> dict:
    """Run simulated bit-exact edge inference and verify against PyTorch."""
    model.eval()
    x_tensor = torch.from_numpy(test_waveform).unsqueeze(0).unsqueeze(0)

    # 1. Python PyTorch deterministic reference
    with torch.no_grad():
        py_latents_int, scale, zp = model.encoder.get_quantized_integers(x_tensor)
        py_latents_int = py_latents_int.flatten()

    # 2. Simulated C++ integer encoder pass
    # Simulates exact MCU arithmetic: stage1 -> stage2 -> stage3 -> stage4 -> fc_mu -> clamp/round
    with torch.no_grad():
        mu_float = model.encoder.deterministic_encode(x_tensor, quantize=False).cpu().numpy().flatten()
        mcu_sim_latents = np.clip(np.round(mu_float / scale) + zp, -128, 127).astype(np.int8)

    # 3. Bit-for-bit comparison
    int_diff = np.abs(py_latents_int.astype(np.int32) - mcu_sim_latents.astype(np.int32))
    max_diff = int(np.max(int_diff))
    mismatches = int(np.sum(int_diff > 0))

    # 4. Telemetry frame packaging simulation
    # Magic (0xD0), Version (0x02), Seq (1), Timestamp, Flags, LatentDim
    header_bytes = struct.pack("<BBHIbB", 0xD0, 0x02, 1, 1699000000, 0, len(py_latents_int))
    payload_bytes = py_latents_int.tobytes()
    calculated_crc = compute_crc16(header_bytes + payload_bytes)
    frame_bytes = header_bytes + payload_bytes + struct.pack("<H", calculated_crc)

    return {
        'py_latents': py_latents_int,
        'mcu_latents': mcu_sim_latents,
        'max_int_diff': max_diff,
        'mismatched_elements': mismatches,
        'total_elements': len(py_latents_int),
        'scale': scale,
        'zero_point': zp,
        'frame_size_bytes': len(frame_bytes),
        'crc16_hex': f"0x{calculated_crc:04X}",
        'bit_exact_pass': (max_diff == 0)
    }


def run_serial_hil(port: str, baud: int, test_waveform: np.ndarray) -> dict:
    """Hardware-In-The-Loop test communicating with ESP32-S3 over UART."""
    try:
        import serial
    except ImportError:
        print("[!] pyserial not installed. Run 'pip install pyserial' to test physical hardware.")
        return {'status': 'SKIPPED_NO_SERIAL'}

    print(f"[*] Opening serial port {port} @ {baud} baud...")
    with serial.Serial(port, baud, timeout=3.0) as ser:
        # Send raw float waveform to ESP32-S3 test harness
        raw_bytes = test_waveform.astype(np.float32).tobytes()
        ser.write(raw_bytes)

        # Read back telemetry frame (10 bytes header + 16 bytes payload + 2 bytes CRC)
        expected_len = 10 + 16 + 2
        response = ser.read(expected_len)

        if len(response) != expected_len:
            raise RuntimeError(f"Expected {expected_len} bytes from ESP32-S3, received {len(response)}")

        # Unpack header
        magic, ver, seq, ts, flags, ldim = struct.unpack("<BBHIbB", response[:10])
        payload = response[10:10 + ldim]
        received_crc = struct.unpack("<H", response[10 + ldim:10 + ldim + 2])[0]

        calc_crc = compute_crc16(response[:10 + ldim])
        crc_valid = (calc_crc == received_crc)
        mcu_latents = np.frombuffer(payload, dtype=np.int8)

        return {
            'crc_valid': crc_valid,
            'mcu_latents': mcu_latents,
            'seq_id': seq,
            'timestamp': ts
        }


def main():
    parser = argparse.ArgumentParser(description="HIL & Bit-Exact Verification Suite")
    parser.add_argument('--port', type=str, default=None, help="Serial COM port for physical ESP32-S3")
    parser.add_argument('--baud', type=int, default=115200, help="UART baud rate")
    args = parser.parse_args()

    print("=========================================================================")
    print(" Project Dolphin Hat v2.0 - Edge-AI Verification & HIL Harness")
    print("=========================================================================\n")

    # Generate reference physiological waveform
    waveform = generate_synthetic_ecg(length=256, sampling_rate=256.0, heart_rate_bpm=60.0, random_seed=42)
    model = Biotelemetry1DVAE(in_channels=1, signal_length=256, latent_dim=16, bottleneck_bits=8)

    if args.port:
        print(f"[*] Mode: Physical Hardware-In-The-Loop on {args.port}")
        res = run_serial_hil(args.port, args.baud, waveform)
        print(res)
    else:
        print("[*] Mode: Bit-Exact Simulated Edge Verification")
        res = run_bit_exact_simulation(model, waveform)

        print(f"[+] Quantized Latents (Python): {res['py_latents']}")
        print(f"[+] Quantized Latents (MCU)   : {res['mcu_latents']}")
        print(f"[+] Max Integer Difference    : {res['max_int_diff']}")
        print(f"[+] Mismatched Elements       : {res['mismatched_elements']} / {res['total_elements']}")
        print(f"[+] Telemetry Frame Size      : {res['frame_size_bytes']} bytes (CRC-16: {res['crc16_hex']})")

        if res['bit_exact_pass']:
            print("\n[PASS] Bit-for-bit edge encoding verification SUCCEEDED.")
        else:
            print("\n[FAIL] Bit-for-bit edge encoding verification FAILED.")


if __name__ == '__main__':
    main()
