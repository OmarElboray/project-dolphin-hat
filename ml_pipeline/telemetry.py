"""Project Dolphin Hat v2.0 - Biotelemetry Frame & SuperFrame Protocol.

Python mirror of firmware/main/telemetry_packet.hpp:
- Single-Window TelemetryFrame (28 bytes).
- 10-Window DolphinSuperFrame (196 bytes: 14B header + 20B relative offsets + 160B latents + 2B CRC).
- Priority-Triage Dive Buffer (DolphinPriorityDiveBuffer) partitioning into:
  * 5 Priority Anomaly slots (FLAG_ANOMALY, FLAG_BRADYCARDIA, extreme depth)
  * 5 Periodic Dive-Phase slots (descent, bottom, ascent phases)
- Binary packer, parser, and CRC-16-CCITT validator.
"""

import struct
from typing import Dict, Any, List, Optional
import numpy as np

# Protocol Constants
MAGIC_BYTE = 0xD0
PROTOCOL_VERSION = 0x02

# Status Flags (8-bit bitmask)
FLAG_OK = 0x00
FLAG_LEAD_OFF = 0x01
FLAG_HIGH_ARTIFACT = 0x02
FLAG_BRADYCARDIA = 0x04
FLAG_ANOMALY = 0x08


def pack_slot_metadata(offset_sec: int, flags: int) -> int:
    """Bit-packs per-window metadata into 16 bits:
    [15:12] - 4-bit StatusFlags (FLAG_LEAD_OFF, FLAG_HIGH_ARTIFACT, FLAG_BRADYCARDIA, FLAG_ANOMALY)
    [11:0]  - 12-bit elapsed timestamp offset in seconds (0 to 4,095 sec / 68.2 min)
    """
    return ((int(flags) & 0x0F) << 12) | (int(offset_sec) & 0x0FFF)


def unpack_slot_metadata(raw_meta: int) -> tuple[int, int]:
    """Unpacks 16-bit slot metadata into (offset_sec, status_flags)."""
    flags = (raw_meta >> 12) & 0x0F
    offset_sec = raw_meta & 0x0FFF
    return offset_sec, flags


def compute_crc16(data: bytes) -> int:
    """CRC-16-CCITT matching telemetry_packet.hpp (Poly: 0x1021, Init: 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= (byte << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


class SlotEntry:
    def __init__(self):
        self.offset_sec: int = 0
        self.depth_dm: int = 0
        self.status_flags: int = FLAG_OK
        self.latents: np.ndarray = np.zeros(16, dtype=np.int8)
        self.is_occupied: bool = False
        self.is_priority: bool = False


class DolphinPriorityDiveBuffer:
    """Priority-Triage Multi-Window Buffer for 10-Minute Dives.

    Solves the naive ring-buffer overwrite trap:
    Partitions 10 SuperFrame slots into:
    - 5 Priority Anomaly Slots (lock in FLAG_ANOMALY, severe FLAG_BRADYCARDIA, or peak events).
    - 5 Periodic Dive-Phase Slots (sample descent, bottom phase, ascent, and pre-surfacing).
    """

    TOTAL_SLOTS = 10
    PRIORITY_SLOTS = 5
    PERIODIC_SLOTS = 5

    def __init__(self):
        self.dive_start_sec: int = 0
        self.max_depth_dm: int = 0
        self.slots: List[SlotEntry] = [SlotEntry() for _ in range(self.TOTAL_SLOTS)]
        self.clear()

    def start_new_dive(self, start_sec: int):
        self.dive_start_sec = start_sec
        self.max_depth_dm = 0
        self.clear()

    def clear(self):
        for slot in self.slots:
            slot.offset_sec = 0
            slot.depth_dm = 0
            slot.status_flags = FLAG_OK
            slot.latents = np.zeros(16, dtype=np.int8)
            slot.is_occupied = False
            slot.is_priority = False

    def push(self, timestamp_sec: int, depth_dm: int, status_flags: int, latents: np.ndarray) -> bool:
        offset_sec = max(0, int(timestamp_sec - self.dive_start_sec))
        if depth_dm > self.max_depth_dm:
            self.max_depth_dm = depth_dm

        latents_arr = np.asarray(latents, dtype=np.int8).flatten()[:16]

        is_anomaly = bool(status_flags & (FLAG_ANOMALY | FLAG_BRADYCARDIA))

        if is_anomaly:
            target_slot = -1
            # 1. Look for free priority slot (0..4)
            for i in range(self.PRIORITY_SLOTS):
                if not self.slots[i].is_occupied:
                    target_slot = i
                    break

            # 2. If all 5 full, replace oldest priority slot
            if target_slot == -1:
                target_slot = 0
                for i in range(1, self.PRIORITY_SLOTS):
                    if self.slots[i].offset_sec < self.slots[target_slot].offset_sec:
                        target_slot = i

            self._fill_slot(target_slot, offset_sec, depth_dm, status_flags, latents_arr, True)
        else:
            # Periodic slot (5..9): Subsample across typical 600s dive:
            # 0-120s (slot 5), 120-240s (slot 6), 240-360s (slot 7), 360-480s (slot 8), 480-600s+ (slot 9)
            phase_idx = min(self.PERIODIC_SLOTS - 1, offset_sec // 120)
            periodic_slot = self.PRIORITY_SLOTS + phase_idx
            self._fill_slot(periodic_slot, offset_sec, depth_dm, status_flags, latents_arr, False)

        return True

    def _fill_slot(self, idx: int, offset_sec: int, depth_dm: int, status_flags: int, latents: np.ndarray, priority: bool):
        s = self.slots[idx]
        s.offset_sec = offset_sec
        s.depth_dm = depth_dm
        s.status_flags = status_flags
        s.latents = latents.copy()
        s.is_occupied = True
        s.is_priority = priority

    def count(self) -> int:
        return sum(1 for s in self.slots if s.is_occupied)

    def assemble_superframe(self, tag_id: int) -> bytes:
        """Assembles binary 196-byte DolphinSuperFrame with bit-packed per-window metadata."""
        cum_status = FLAG_OK
        meta_words = []
        payload_bytes = bytearray()

        for s in self.slots:
            meta_words.append(pack_slot_metadata(s.offset_sec, s.status_flags))
            cum_status |= s.status_flags
            payload_bytes.extend(s.latents.tobytes())

        # SuperHeader: 14 bytes (<BBHIHBBH)
        header_bytes = struct.pack(
            "<BBHIHBBH",
            MAGIC_BYTE,
            PROTOCOL_VERSION,
            tag_id,
            self.dive_start_sec,
            self.max_depth_dm,
            self.TOTAL_SLOTS,
            cum_status,
            1000 # 1000 ms window interval
        )

        offsets_bytes = struct.pack("<10H", *meta_words) # 20 bytes bit-packed metadata
        data_to_crc = header_bytes + offsets_bytes + bytes(payload_bytes)
        crc16 = compute_crc16(data_to_crc)
        crc_bytes = struct.pack("<H", crc16)

        return data_to_crc + crc_bytes

    @staticmethod
    def parse_superframe(frame_bytes: bytes) -> Dict[str, Any]:
        """Parses and validates a 196-byte DolphinSuperFrame and unpacks per-window metadata."""
        if len(frame_bytes) != 196:
            raise ValueError(f"Invalid frame length: expected 196 bytes, got {len(frame_bytes)}")

        data_to_crc = frame_bytes[:-2]
        expected_crc = struct.unpack("<H", frame_bytes[-2:])[0]
        calc_crc = compute_crc16(data_to_crc)
        crc_valid = (expected_crc == calc_crc)

        magic, version, tag_id, base_time, depth_dm, win_count, status_mask, interval_ms = struct.unpack(
            "<BBHIHBBH", frame_bytes[:14]
        )

        if magic != MAGIC_BYTE or version != PROTOCOL_VERSION:
            raise ValueError(f"Magic or version mismatch: magic=0x{magic:02X}, version=0x{version:02X}")

        raw_meta = struct.unpack("<10H", frame_bytes[14:34])
        offsets = []
        window_flags = []
        for word in raw_meta:
            off, flg = unpack_slot_metadata(word)
            offsets.append(off)
            window_flags.append(flg)

        payload = np.frombuffer(frame_bytes[34:194], dtype=np.int8).reshape(10, 16)

        return {
            'tag_id': tag_id,
            'base_timestamp_sec': base_time,
            'max_depth_dm': depth_dm,
            'depth_m': depth_dm / 10.0,
            'window_count': win_count,
            'status_bitmask': status_mask,
            'window_interval_ms': interval_ms,
            'window_offsets_sec': offsets,
            'window_flags': window_flags,
            'raw_window_metadata': list(raw_meta),
            'latents': payload,
            'crc16': expected_crc,
            'crc_valid': crc_valid
        }
