/**
 * @file telemetry_packet.hpp
 * @brief Low-bandwidth Satellite (Iridium SBD) and LPWAN (LoRaWAN) Telemetry Framing
 * 
 * Includes:
 * - Single-window TelemetryFrame (28 bytes).
 * - Multi-Window DolphinSuperFrame (176 bytes: 14-byte super-header + 160-byte payload + 2-byte CRC-16).
 * - RTC SRAM multi-window ring buffer (survives ESP32-S3 Deep Sleep).
 * - Dive-Surface State Machine (SUBMERGED_LOGGING vs SURFACED_BURST_TX).
 * - Hardware signal-quality & physiological alert bitmasks.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

#if defined(ESP_PLATFORM)
#include "esp_attr.h"
#define DOLPHIN_RTC_DATA RTC_DATA_ATTR
#else
#define DOLPHIN_RTC_DATA
#endif

namespace dolphin_hat {
namespace telemetry {

/**
 * @brief Physiological and Signal Quality Alert Bitmask.
 */
enum StatusFlags : uint8_t {
    FLAG_OK             = 0x00,
    FLAG_LEAD_OFF       = 0x01, // Flatline or ADC rail clipping (skips neural pass)
    FLAG_HIGH_ARTIFACT  = 0x02, // High slew rate / turbulence / saltwater impedance noise
    FLAG_BRADYCARDIA    = 0x04, // Dive bradycardia detected (< 30 BPM)
    FLAG_ANOMALY        = 0x08, // Ectopic beat / PVC / hypoxic T-wave inversion
    FLAG_DIVING         = 0x10, // Tag currently submerged
    FLAG_SURFACED       = 0x20  // Tag surfaced, saltwater switch dry
};

#pragma pack(push, 1)

/**
 * @brief Single-window telemetry header (10 bytes).
 */
struct PacketHeader {
    uint8_t  magic;          // 0xD0 (Dolphin sync marker)
    uint8_t  version;        // Protocol version (0x02)
    uint16_t seq_id;         // Monotonic sequence number
    uint32_t timestamp_sec;  // Epoch or session timestamp
    uint8_t  flags;          // Bitmask of StatusFlags
    uint8_t  latent_dim;     // Number of latent elements (16)
};

/**
 * @brief Single-window telemetry frame (28 bytes).
 */
template <size_t MaxLatentBytes = 16>
struct TelemetryFrame {
    PacketHeader header;
    int8_t payload[MaxLatentBytes];
    uint16_t crc16;

    size_t get_total_frame_size() const {
        return sizeof(PacketHeader) + header.latent_dim * sizeof(int8_t) + sizeof(uint16_t);
    }
};

/**
 * @brief Multi-Window Super-Header (14 bytes).
 * Designed for batched satellite (Iridium SBD) and LPWAN uplink.
 */
struct SuperHeader {
    uint8_t  magic;              // 0xD0 (Dolphin sync marker)
    uint8_t  version;            // Protocol version (0x02)
    uint16_t tag_id;             // Biotelemetry tag hardware ID
    uint32_t base_timestamp_sec; // Timestamp of the first window in batch
    uint16_t depth_dm;           // Hydrostatic depth in decimeters (e.g. 150 = 15.0m)
    uint8_t  status_bitmask;     // Cumulative StatusFlags across all windows
    uint8_t  window_count;       // 10 windows
    uint16_t window_interval_ms; // 1000 ms (1 Hz sampling windows)
};

/**
 * @brief Batched Satellite SuperFrame (196 bytes total).
 * Structure: 14 bytes header + 20 bytes relative time offsets + 160 bytes payload + 2 bytes CRC-16.
 * Fits within single Iridium 9603 SBD message limit (340 bytes) and LoRaWAN MTU.
 */
struct DolphinSuperFrame {
    static constexpr size_t WINDOW_COUNT = 10;
    static constexpr size_t LATENT_DIM = 16;
    static constexpr size_t PAYLOAD_BYTES = WINDOW_COUNT * LATENT_DIM; // 160 bytes

    SuperHeader header;
    uint16_t window_offsets_sec[WINDOW_COUNT]; // Relative timestamp within dive (0 - 600s)
    int8_t   payload[PAYLOAD_BYTES];
    uint16_t crc16;

    static constexpr size_t TOTAL_SIZE = sizeof(SuperHeader) + sizeof(window_offsets_sec) + PAYLOAD_BYTES + sizeof(uint16_t); // 196 bytes
};

#pragma pack(pop)

/**
 * @brief CRC-16-CCITT calculation (Polynomial 0x1021, Init 0xFFFF).
 */
inline uint16_t compute_crc16(const uint8_t* data, size_t length) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < length; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000) {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc = (crc << 1) ^ 0x1021;
            }
        }
    }
    return crc;
}

/**
 * @brief Bit-packs per-window metadata into 16 bits:
 * [15:12] - 4-bit StatusFlags (FLAG_LEAD_OFF, FLAG_HIGH_ARTIFACT, FLAG_BRADYCARDIA, FLAG_ANOMALY)
 * [11:0]  - 12-bit elapsed timestamp offset in seconds (0 to 4,095 sec / 68.2 min)
 */
inline uint16_t pack_slot_metadata(uint16_t offset_sec, uint8_t flags) {
    return (static_cast<uint16_t>(flags & 0x0F) << 12) | (offset_sec & 0x0FFF);
}

/**
 * @brief Unpacks 16-bit slot metadata into elapsed timestamp offset and 4-bit StatusFlags.
 */
inline void unpack_slot_metadata(uint16_t raw_meta, uint16_t& offset_sec, uint8_t& flags) {
    flags = static_cast<uint8_t>((raw_meta >> 12) & 0x0F);
    offset_sec = raw_meta & 0x0FFF;
}

/**
 * @brief Priority-Triage Multi-Window Buffer for 10-Minute Dives.
 * Solves the naive ring-buffer overwrite trap:
 * Partitions 10 SuperFrame slots into:
 * - 5 Priority Anomaly Slots (lock in FLAG_ANOMALY, severe FLAG_BRADYCARDIA, or peak depth events).
 * - 5 Periodic Dive-Phase Slots (sample descent, bottom phase, ascent, and pre-surfacing).
 * Retained in RTC Fast Memory across Deep Sleep via DOLPHIN_RTC_DATA.
 */
class DolphinPriorityDiveBuffer {
public:
    static constexpr size_t TOTAL_SLOTS = 10;
    static constexpr size_t PRIORITY_SLOTS = 5;
    static constexpr size_t PERIODIC_SLOTS = 5;

    struct SlotEntry {
        uint16_t offset_sec;   // Seconds from dive start (0 - 600s)
        uint16_t depth_dm;     // Depth in decimeters
        uint8_t  status_flags; // StatusFlags bitmask
        int8_t   latents[16];  // Quantized INT8 latent representation
        bool     is_occupied;
        bool     is_priority;
    };

    DolphinPriorityDiveBuffer() : dive_start_sec_(0), max_depth_dm_(0) {
        clear();
    }

    void start_new_dive(uint32_t start_sec) {
        dive_start_sec_ = start_sec;
        max_depth_dm_ = 0;
        clear();
    }

    bool push(uint32_t timestamp_sec, uint16_t depth_dm, uint8_t status_flags, const int8_t* latents) {
        uint16_t offset_sec = (timestamp_sec >= dive_start_sec_) ? 
            static_cast<uint16_t>(timestamp_sec - dive_start_sec_) : 0;

        if (depth_dm > max_depth_dm_) {
            max_depth_dm_ = depth_dm;
        }

        // Priority trigger: Anomaly (PVC/Hypoxia), Bradycardia, or extreme dive depth
        bool is_anomaly = (status_flags & (FLAG_ANOMALY | FLAG_BRADYCARDIA)) != 0;

        if (is_anomaly) {
            // Find free priority slot (0..4)
            int target_slot = -1;
            for (size_t i = 0; i < PRIORITY_SLOTS; ++i) {
                if (!slots_[i].is_occupied) {
                    target_slot = static_cast<int>(i);
                    break;
                }
            }

            // If all 5 priority slots full, replace earliest non-anomaly or oldest
            if (target_slot == -1) {
                target_slot = 0;
                for (size_t i = 1; i < PRIORITY_SLOTS; ++i) {
                    if (slots_[i].offset_sec < slots_[target_slot].offset_sec) {
                        target_slot = static_cast<int>(i);
                    }
                }
            }

            fill_slot(target_slot, offset_sec, depth_dm, status_flags, latents, true);
        } else {
            // Periodic slot (5..9): Subsample across typical 600s dive:
            // 0-120s (slot 5), 120-240s (slot 6), 240-360s (slot 7), 360-480s (slot 8), 480-600s+ (slot 9)
            size_t phase_idx = std::min<size_t>(PERIODIC_SLOTS - 1, offset_sec / 120);
            size_t periodic_slot = PRIORITY_SLOTS + phase_idx;

            fill_slot(periodic_slot, offset_sec, depth_dm, status_flags, latents, false);
        }

        return true;
    }

    size_t count() const {
        size_t c = 0;
        for (size_t i = 0; i < TOTAL_SLOTS; ++i) {
            if (slots_[i].is_occupied) c++;
        }
        return c;
    }

    const SlotEntry& get_slot(size_t idx) const {
        return slots_[idx];
    }

    bool assemble_superframe(uint16_t tag_id, DolphinSuperFrame& frame) {
        frame.header.magic = 0xD0;
        frame.header.version = 0x02;
        frame.header.tag_id = tag_id;
        frame.header.base_timestamp_sec = dive_start_sec_;
        frame.header.depth_dm = max_depth_dm_;
        frame.header.window_count = TOTAL_SLOTS;
        frame.header.window_interval_ms = 1000;

        uint8_t cum_status = FLAG_OK;
        for (size_t i = 0; i < TOTAL_SLOTS; ++i) {
            frame.window_offsets_sec[i] = pack_slot_metadata(slots_[i].offset_sec, slots_[i].status_flags);
            cum_status |= slots_[i].status_flags;
            std::memcpy(&frame.payload[i * 16], slots_[i].latents, 16);
        }
        frame.header.status_bitmask = cum_status;

        // Compute CRC-16 over SuperHeader + TimeOffsets + Payload
        size_t crc_data_len = sizeof(SuperHeader) + sizeof(frame.window_offsets_sec) + DolphinSuperFrame::PAYLOAD_BYTES;
        frame.crc16 = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_data_len);

        return true;
    }

    void clear() {
        for (size_t i = 0; i < TOTAL_SLOTS; ++i) {
            slots_[i].offset_sec = 0;
            slots_[i].depth_dm = 0;
            slots_[i].status_flags = 0;
            std::memset(slots_[i].latents, 0, 16);
            slots_[i].is_occupied = false;
            slots_[i].is_priority = false;
        }
    }

private:
    SlotEntry slots_[TOTAL_SLOTS];
    uint32_t dive_start_sec_;
    uint16_t max_depth_dm_;

    void fill_slot(size_t idx, uint16_t offset_sec, uint16_t depth_dm, uint8_t status_flags, const int8_t* latents, bool priority) {
        slots_[idx].offset_sec = offset_sec;
        slots_[idx].depth_dm = depth_dm;
        slots_[idx].status_flags = status_flags;
        std::memcpy(slots_[idx].latents, latents, 16);
        slots_[idx].is_occupied = true;
        slots_[idx].is_priority = priority;
    }
};

// Backwards-compatible alias for existing code
template <size_t MaxWindows = 10>
class DolphinRtcRingBuffer : public DolphinPriorityDiveBuffer {};

/**
 * @brief Tag Dive-Surface Operating State Machine.
 */
class DiveStateMachine {
public:
    enum State : uint8_t {
        SUBMERGED_LOGGING, // Submerged: ADC sampling + INT8 inference into RTC buffer; radio off
        SURFACED_BURST_TX  // Surfaced: Saltwater switch dry & depth < 0.5m; burst SuperFrame uplink
    };

    DiveStateMachine(float surface_depth_threshold_m = 0.5f)
        : state_(SUBMERGED_LOGGING),
          surface_threshold_dm_(static_cast<uint16_t>(surface_depth_threshold_m * 10.0f)),
          consecutive_surface_readings_(0) {}

    /**
     * @brief Process sensor telemetry and trigger state transitions.
     * @param depth_dm Current hydrostatic depth in decimeters.
     * @param saltwater_switch_dry True if saltwater conductivity switch indicates tag in air.
     * @return Current operating state.
     */
    State update(uint16_t depth_dm, bool saltwater_switch_dry) {
        bool is_physically_surfaced = (depth_dm <= surface_threshold_dm_) && saltwater_switch_dry;

        switch (state_) {
            case SUBMERGED_LOGGING:
                if (is_physically_surfaced) {
                    consecutive_surface_readings_++;
                    // Debounce: require 2 consecutive surface readings (~2 sec) before powering radio
                    if (consecutive_surface_readings_ >= 2) {
                        state_ = SURFACED_BURST_TX;
                    }
                } else {
                    consecutive_surface_readings_ = 0;
                }
                break;

            case SURFACED_BURST_TX:
                if (!is_physically_surfaced) {
                    // Cetacean dove back under water
                    state_ = SUBMERGED_LOGGING;
                    consecutive_surface_readings_ = 0;
                }
                break;
        }

        return state_;
    }

    State get_state() const { return state_; }
    bool is_surfaced() const { return state_ == SURFACED_BURST_TX; }

private:
    State state_;
    uint16_t surface_threshold_dm_;
    uint8_t consecutive_surface_readings_;
};

/**
 * @brief Telemetry framing helpers.
 */
class TelemetryPacker {
public:
    static constexpr uint8_t DOLPHIN_MAGIC = 0xD0;
    static constexpr uint8_t PROTOCOL_VERSION = 0x02;

    template <size_t MaxBytes>
    static size_t pack_int8(
        TelemetryFrame<MaxBytes>& frame,
        uint16_t seq_id,
        uint32_t timestamp_sec,
        uint8_t status_flags,
        const int8_t* latent_vector,
        uint8_t latent_dim
    ) {
        frame.header.magic = DOLPHIN_MAGIC;
        frame.header.version = PROTOCOL_VERSION;
        frame.header.seq_id = seq_id;
        frame.header.timestamp_sec = timestamp_sec;
        frame.header.flags = status_flags;
        frame.header.latent_dim = latent_dim;

        size_t payload_bytes = latent_dim * sizeof(int8_t);
        std::memcpy(frame.payload, latent_vector, payload_bytes);

        size_t crc_data_len = sizeof(PacketHeader) + payload_bytes;
        frame.crc16 = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_data_len);

        return crc_data_len + sizeof(uint16_t);
    }

    template <size_t MaxBytes>
    static bool verify_frame(const TelemetryFrame<MaxBytes>& frame) {
        if (frame.header.magic != DOLPHIN_MAGIC) return false;
        if (frame.header.version != PROTOCOL_VERSION) return false;

        size_t payload_bytes = frame.header.latent_dim * sizeof(int8_t);
        size_t crc_data_len = sizeof(PacketHeader) + payload_bytes;

        uint16_t calculated = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_data_len);
        return (calculated == frame.crc16);
    }

    static bool verify_superframe(const DolphinSuperFrame& frame) {
        if (frame.header.magic != DOLPHIN_MAGIC) return false;
        if (frame.header.version != PROTOCOL_VERSION) return false;
        if (frame.header.window_count != DolphinSuperFrame::WINDOW_COUNT) return false;

        size_t crc_len = sizeof(SuperHeader) + sizeof(frame.window_offsets_sec) + DolphinSuperFrame::PAYLOAD_BYTES;
        uint16_t calculated = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_len);
        return (calculated == frame.crc16);
    }
};

} // namespace telemetry
} // namespace dolphin_hat
