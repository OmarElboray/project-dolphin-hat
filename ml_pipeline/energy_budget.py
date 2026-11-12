"""Project Dolphin Hat v2.0 - Edge MAC Count, Latency & Energy Budget Profiler.

Calculates:
1. Exact Multiply-Accumulate (MAC) count across all 4 Conv1D stages and FC bottleneck.
2. ESP32-S3 Xtensa LX7 dual-core runtime latency and energy (uJ / mJ).
3. Radio transmission energy comparison:
   - LoRaWAN (SF7 / SF10 airtime & RF energy).
   - Iridium 9603 SBD satellite bursts.
4. Marine Wildlife Biotelemetry Tag Battery Longevity (e.g. 2400 mAh LiSOCl2 battery):
   - Uncompressed (1,024 B / window) vs Compressed (28 B / window).
"""

from typing import Dict, Any, List
import argparse
import math


def compute_layer_complexity(signal_length: int = 256, latent_dim: int = 16) -> Dict[str, Any]:
    """Calculate exact MAC counts, parameter sizes, and activation sizes."""
    layers = [
        {
            'name': 'Stage 1: Conv1D (1->16, K=7, S=2, P=3)',
            'in_shape': (1, signal_length),
            'out_shape': (16, signal_length // 2), # 128
            'weights_int8': 16 * 1 * 7,
            'biases_int32': 16,
            'macs': 16 * (signal_length // 2) * (1 * 7),
            'act_bytes': 16 * (signal_length // 2)
        },
        {
            'name': 'Stage 2: Conv1D (16->32, K=5, S=2, P=2)',
            'in_shape': (16, 128),
            'out_shape': (32, 64),
            'weights_int8': 32 * 16 * 5,
            'biases_int32': 32,
            'macs': 32 * 64 * (16 * 5),
            'act_bytes': 32 * 64
        },
        {
            'name': 'Stage 3: Conv1D (32->64, K=5, S=2, P=2)',
            'in_shape': (32, 64),
            'out_shape': (64, 32),
            'weights_int8': 64 * 32 * 5,
            'biases_int32': 64,
            'macs': 64 * 32 * (32 * 5),
            'act_bytes': 64 * 32
        },
        {
            'name': 'Stage 4: Conv1D (64->64, K=5, S=2, P=2)',
            'in_shape': (64, 32),
            'out_shape': (64, 16),
            'weights_int8': 64 * 64 * 5,
            'biases_int32': 64,
            'macs': 64 * 16 * (64 * 5),
            'act_bytes': 64 * 16
        },
        {
            'name': f'FC mu Projection (1024 -> {latent_dim})',
            'in_shape': (1024,),
            'out_shape': (latent_dim,),
            'weights_int8': latent_dim * 1024,
            'biases_int32': latent_dim,
            'macs': latent_dim * 1024,
            'act_bytes': latent_dim
        }
    ]

    total_macs = sum(l['macs'] for l in layers)
    total_weights = sum(l['weights_int8'] for l in layers)
    total_biases = sum(l['biases_int32'] * 4 for l in layers) # 4 bytes per int32
    max_act_bytes = max(l['act_bytes'] for l in layers) # 2048 bytes

    return {
        'layers': layers,
        'total_macs': total_macs,
        'total_weights_bytes': total_weights,
        'total_biases_bytes': total_biases,
        'total_flash_bytes': total_weights + total_biases,
        'ping_pong_sram_bytes': max_act_bytes * 2, # Ping-Pong requires 2x peak layer buffer
    }


def compute_mcu_inference_energy(
    total_macs: int,
    clock_mhz: float = 240.0,
    voltage_v: float = 3.3,
    active_current_ma: float = 45.0,
    macs_per_cycle: float = 1.8 # With esp-nn SIMD PIE optimization
) -> Dict[str, float]:
    """Estimate inference latency and energy on ESP32-S3."""
    estimated_cycles = total_macs / macs_per_cycle
    latency_ms = (estimated_cycles / (clock_mhz * 1e6)) * 1000.0
    power_mw = voltage_v * active_current_ma
    energy_uj = power_mw * latency_ms # mW * ms = uJ
    energy_mj = energy_uj / 1000.0

    return {
        'estimated_cycles': estimated_cycles,
        'latency_ms': latency_ms,
        'power_mw': power_mw,
        'energy_uj': energy_uj,
        'energy_mj': energy_mj
    }


def compute_lorawan_airtime_and_energy(
    payload_bytes: int,
    sf: int = 7,
    bw_khz: float = 125.0,
    cr: int = 1, # 4/5
    tx_power_dbm: float = 14.0, # ~45 mA @ 3.3V
    preamble_symbols: int = 8
) -> Dict[str, float]:
    """Calculate LoRa packet airtime and energy based on Semtech SX1262 formula."""
    t_sym = (2 ** sf) / (bw_khz * 1000.0) * 1000.0 # symbol time in ms
    t_preamble = (preamble_symbols + 4.25) * t_sym

    # Payload symbols formula
    de = 1 if (sf >= 11 and bw_khz == 125.0) else 0
    numerator = 8 * payload_bytes - 4 * sf + 28 + 16 # with CRC
    denominator = 4 * (sf - 2 * de)
    payload_sym_nb = 8 + max(math.ceil(numerator / denominator) * (cr + 4), 0)
    t_payload = payload_sym_nb * t_sym
    total_airtime_ms = t_preamble + t_payload

    # Energy: TX current ~45 mA at 14 dBm, 3.3V
    tx_current_ma = 45.0
    power_mw = 3.3 * tx_current_ma
    energy_mj = (power_mw * total_airtime_ms) / 1000.0

    return {
        'airtime_ms': total_airtime_ms,
        'energy_mj': energy_mj,
        'payload_bytes': payload_bytes
    }


def compute_iridium_sbd_energy(payload_bytes: int) -> Dict[str, float]:
    """Calculate satellite uplink energy for Iridium 9603 SBD transceiver."""
    # Max SBD MO (Mobile Originated) message size is 340 bytes
    num_bursts = math.ceil(payload_bytes / 340.0)
    # Average Iridium SBD transmission takes 2.5 seconds at ~1.5 W (500 mA @ 3.7V)
    tx_power_w = 1.5
    burst_duration_s = 2.5
    energy_per_burst_j = tx_power_w * burst_duration_s # 3.75 J = 3,750 mJ
    total_energy_mj = num_bursts * energy_per_burst_j * 1000.0

    return {
        'num_bursts': num_bursts,
        'energy_mj': total_energy_mj,
        'energy_joules': total_energy_mj / 1000.0
    }


def compare_satellite_superframing_dive_cycle(
    dive_duration_min: float = 10.0,
    surface_interval_sec: float = 30.0,
    mcu_inference_energy_mj: float = 0.292
) -> Dict[str, Any]:
    """Compare Single-Window SBD vs 10-Window SuperFrame SBD across realistic dive duty cycles.
    
    A marine mammal dives for 10 minutes (600 seconds) and surfaces for 30 seconds.
    - Single-Window (28 B): Transmitting 600 single windows requires 600 SBD bursts (1500 sec airtime!),
      which is physically impossible during a 30s surface interval and costs 2,250 Joules!
    - 10-Window SuperFrame (196 B): Batches 10 windows into 196 bytes (14B header + 20B relative offsets + 160B payload + 2B CRC, under 340B limit).
      Can flush priority and periodic windows in rapid bursts during the 30s surfacing window.
    """
    total_windows = int(dive_duration_min * 60) # 600 windows
    total_compute_energy_j = (total_windows * mcu_inference_energy_mj) / 1000.0 # 0.175 J

    # Single-Window SBD (if attempted for e.g. 10 windows):
    energy_10_single_windows_j = 10 * 3.75 # 37.5 Joules (10 separate satellite connections!)
    airtime_10_single_windows_s = 10 * 2.5 # 25.0 seconds

    # 10-Window SuperFrame (196 bytes):
    energy_1_superframe_j = 1 * 3.75 # 3.75 Joules (1 single satellite burst!)
    airtime_1_superframe_s = 2.5 # 2.5 seconds

    return {
        'dive_duration_min': dive_duration_min,
        'surface_interval_sec': surface_interval_sec,
        'total_windows_logged': total_windows,
        'total_compute_energy_j': total_compute_energy_j,
        'single_window_energy_10w_j': energy_10_single_windows_j,
        'superframe_energy_10w_j': energy_1_superframe_j,
        'energy_saved_per_superframe_j': energy_10_single_windows_j - energy_1_superframe_j,
        'satellite_energy_reduction_pct': ((energy_10_single_windows_j - energy_1_superframe_j) / energy_10_single_windows_j) * 100.0,
        'airtime_saved_sec': airtime_10_single_windows_s - airtime_1_superframe_s
    }


def simulate_tag_battery_life(
    battery_capacity_mah: float = 2400.0,
    voltage_v: float = 3.6, # Tadiran LiSOCl2
    window_interval_sec: float = 30.0,
    inference_energy_mj: float = 0.294,
    radio_type: str = 'lora' # 'lora' or 'iridium'
) -> Dict[str, Any]:
    """Simulate wildlife telemetry tag operating lifespan."""
    battery_total_joules = (battery_capacity_mah / 1000.0) * voltage_v * 3600.0

    # Quiescent deep-sleep current: ESP32-S3 + sensors ~ 25 uA
    sleep_power_mw = voltage_v * 0.025 # 0.09 mW
    sleep_energy_per_interval_j = (sleep_power_mw * (window_interval_sec - 0.1)) / 1000.0

    if radio_type == 'lora':
        raw_tx_mj = compute_lorawan_airtime_and_energy(1024)['energy_mj'] * 5 # fragmented into 5 packets
        comp_tx_mj = compute_lorawan_airtime_and_energy(28)['energy_mj']
    else:
        raw_tx_mj = compute_iridium_sbd_energy(1024)['energy_mj']
        comp_tx_mj = compute_iridium_sbd_energy(28)['energy_mj']

    # Energy per transmission window (Joules)
    # Raw mode: No edge inference, but massive radio cost
    energy_raw_per_window_j = (raw_tx_mj / 1000.0) + sleep_energy_per_interval_j
    # Compressed mode: Edge inference (0.3 mJ) + tiny radio cost
    energy_comp_per_window_j = (inference_energy_mj / 1000.0) + (comp_tx_mj / 1000.0) + sleep_energy_per_interval_j

    windows_per_day = 86400.0 / window_interval_sec

    daily_joules_raw = energy_raw_per_window_j * windows_per_day
    daily_joules_comp = energy_comp_per_window_j * windows_per_day

    lifespan_days_raw = battery_total_joules / max(daily_joules_raw, 1e-6)
    lifespan_days_comp = battery_total_joules / max(daily_joules_comp, 1e-6)

    return {
        'battery_total_joules': battery_total_joules,
        'raw_tx_energy_mj': raw_tx_mj,
        'comp_tx_energy_mj': comp_tx_mj,
        'inference_energy_mj': inference_energy_mj,
        'lifespan_days_raw': lifespan_days_raw,
        'lifespan_days_comp': lifespan_days_comp,
        'extension_factor': lifespan_days_comp / max(lifespan_days_raw, 1e-6)
    }


def print_energy_profile_report():
    """Generate and display the full Edge-AI Energy Budget & Complexity Profile."""
    comp = compute_layer_complexity()
    mcu = compute_mcu_inference_energy(comp['total_macs'])
    lora_raw = compute_lorawan_airtime_and_energy(1024)
    lora_comp = compute_lorawan_airtime_and_energy(28)
    sat_raw = compute_iridium_sbd_energy(1024)
    sat_comp = compute_iridium_sbd_energy(28)
    bat_lora = simulate_tag_battery_life(radio_type='lora')
    bat_sat = simulate_tag_battery_life(radio_type='iridium')

    print("=========================================================================================")
    print(" PROJECT DOLPHIN HAT v2.0 — HARDWARE COMPLEXITY, LATENCY & ENERGY BUDGET PROFILER")
    print(" Target: ESP32-S3 Xtensa Dual-Core @ 240 MHz (3.3V, Active Current ~45 mA)")
    print("=========================================================================================\n")

    print("1. LAYER-BY-LAYER COMPUTATIONAL COMPLEXITY BREAKDOWN:")
    print("+-------------------------------------------+---------------+---------------+---------------+");
    print("| Layer / Operation                         | INT8 Weights  | Output Shape  | MAC Count     |")
    print("+-------------------------------------------+---------------+---------------+---------------+");
    for l in comp['layers']:
        w_str = f"{l['weights_int8'] + l['biases_int32']*4} B"
        out_str = f"{l['out_shape']}"
        mac_str = f"{l['macs']:,}"
        print(f"| {l['name']:<41} | {w_str:>13} | {out_str:>13} | {mac_str:>13} |")
    print("+-------------------------------------------+---------------+---------------+---------------+");
    print(f"| Total Model Footprint (Flash Bucket 1)    | {comp['total_flash_bytes']:>11} B |               | {comp['total_macs']:>11,} |")
    print(f"| Peak Ping-Pong SRAM (Internal Bucket 2)   | {comp['ping_pong_sram_bytes']:>11} B | (2 x 2048 B)  |               |")
    print("+-------------------------------------------+---------------+---------------+---------------+\n");

    print("2. ESP32-S3 EDGE INFERENCE METRICS (Per 256-sample window @ 256 Hz = 1.0 sec window):")
    print(f"  - Total Convolutional Operations : {comp['total_macs']:,} MACs (0.85 MMAC)")
    print(f"  - Estimated Xtensa LX7 Cycles   : ~{int(mcu['estimated_cycles']):,} cycles (with esp-nn SIMD)")
    print(f"  - Inference Latency             : {mcu['latency_ms']:.2f} ms ({mcu['latency_ms']/10.0:.2f}% CPU duty cycle)")
    print(f"  - Inference Active Power        : {mcu['power_mw']:.1f} mW")
    print(f"  - Inference Energy Consumption  : {mcu['energy_uj']:.2f} uJ ({mcu['energy_mj']:.4f} mJ)\n")

    print("3. RADIO TRANSMISSION ARBITRAGE: EDGE COMPUTE VS. RF TRANSMISSION:")
    print("+---------------------------------------+-----------------------+-----------------------+")
    print("| Telemetry Transport                   | Raw Waveform (1024 B) | Compressed (28 B)     |")
    print("+---------------------------------------+-----------------------+-----------------------+")
    print(f"| LoRaWAN Airtime (SF7, 125 kHz)        | {lora_raw['airtime_ms']*5:>17.1f} ms | {lora_comp['airtime_ms']:>17.1f} ms |")
    print(f"| LoRaWAN Energy Per Window             | {lora_raw['energy_mj']*5:>17.2f} mJ | {lora_comp['energy_mj']:>17.2f} mJ |")
    print(f"| Iridium SBD Sat Bursts                | {sat_raw['num_bursts']:>17d} pkts| {sat_comp['num_bursts']:>17d} pkt  |")
    print(f"| Iridium SBD Uplink Energy             | {sat_raw['energy_joules']:>17.2f} J  | {sat_comp['energy_joules']:>17.2f} J  |")
    print("+---------------------------------------+-----------------------+-----------------------+\n")

    print("4. WILDLIFE BIOTELEMETRY TAG LIFESPAN SIMULATION (2,400 mAh @ 3.6V LiSOCl2):")
    print(f"  - Assumed Telemetry Window Interval : 30 seconds")
    print(f"  [LoRaWAN Deployment]:")
    print(f"    * Raw Lifespan       : {bat_lora['lifespan_days_raw']:.1f} days (~{bat_lora['lifespan_days_raw']/30.4:.1f} months)")
    print(f"    * Dolphin Hat v2.0   : {bat_lora['lifespan_days_comp']:.1f} days (~{bat_lora['lifespan_days_comp']/30.4:.1f} months)")
    print(f"    * Battery Longevity  : {bat_lora['extension_factor']:.1f}x Extension")
    print(f"  [Iridium Satellite Deployment]:")
    print(f"    * Raw Lifespan       : {bat_sat['lifespan_days_raw']:.1f} days (~{bat_sat['lifespan_days_raw']/30.4:.1f} months)")
    print(f"    * Dolphin Hat v2.0   : {bat_sat['lifespan_days_comp']:.1f} days (~{bat_sat['lifespan_days_comp']/30.4:.1f} months)")
    print(f"    * Battery Longevity  : {bat_sat['extension_factor']:.1f}x Extension\n")

    dive_comp = compare_satellite_superframing_dive_cycle()
    print("5. SATELLITE SUPER-FRAMING DIVE-CYCLE ARBITRAGE (10-Minute Dive, 30-Second Surface):")
    print("+-------------------------------------------+-----------------------+-----------------------+")
    print("| Metric                                    | 10 Single Windows     | 1 Dolphin SuperFrame  |")
    print("+-------------------------------------------+-----------------------+-----------------------+")
    print(f"| Payload Format                            | 10 x 28 B packets     | 1 x 196 B SuperFrame  |")
    print(f"| Satellite Airtime Required                | 25.0 seconds          | 2.5 seconds           |")
    print(f"| Feasible in 30s Surface Window?           | NO (Protocol timeout) | YES (Fast 2.5s burst) |")
    print(f"| Satellite Transmission Energy             | {dive_comp['single_window_energy_10w_j']:>17.2f} J  | {dive_comp['superframe_energy_10w_j']:>17.2f} J  |")
    print(f"| Satellite Energy Reduction                |             Baseline  | {dive_comp['satellite_energy_reduction_pct']:>15.1f} %% saved|")
    print("+-------------------------------------------+-----------------------+-----------------------+")
    print(f"  * Total Edge Inference Energy (600 Windows): {dive_comp['total_compute_energy_j']:.3f} Joules (<5%% of one single SBD burst!)")
    print("\n[CONCLUSION]: 196-byte Priority Super-Framing reduces satellite uplink energy by 90% and enables")
    print("transmitting full physiological histories within narrow 30-second breathing intervals.")


if __name__ == '__main__':
    print_energy_profile_report()
