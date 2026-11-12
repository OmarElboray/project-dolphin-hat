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
 * @brief Batched Satellite SuperFrame (176 bytes total).
 * Structure: 14 bytes header + 160 bytes payload (10 windows x 16 latents) + 2 bytes CRC-16.
 * Fits within single Iridium 9603 SBD message limit (340 bytes) and LoRaWAN MTU.
 */
struct DolphinSuperFrame {
    static constexpr size_t WINDOW_COUNT = 10;
    static constexpr size_t LATENT_DIM = 16;
    static constexpr size_t PAYLOAD_BYTES = WINDOW_COUNT * LATENT_DIM; // 160 bytes

    SuperHeader header;
    int8_t payload[PAYLOAD_BYTES];
    uint16_t crc16;

    static constexpr size_t TOTAL_SIZE = sizeof(SuperHeader) + PAYLOAD_BYTES + sizeof(uint16_t); // 176 bytes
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
                crc = (crc << 1) ^ 0x1021; // standard polynomial
            }
        }
    }
    return crc;
}

/**
 * @brief Multi-window ring buffer stored in ESP32-S3 RTC Fast/Slow memory.
 * Preserves compressed latent windows across Deep Sleep cycles.
 */
template <size_t MaxWindows = 10>
class DolphinRtcRingBuffer {
public:
    struct WindowEntry {
        uint32_t timestamp_sec;
        uint16_t depth_dm;
        uint8_t  status_flags;
        int8_t   latents[16];
    };

    DolphinRtcRingBuffer() : head_(0), count_(0) {}

    bool push(uint32_t timestamp, uint16_t depth_dm, uint8_t status_flags, const int8_t* latents) {
        size_t idx = (head_ + count_) % MaxWindows;
        buffer_[idx].timestamp_sec = timestamp;
        buffer_[idx].depth_dm = depth_dm;
        buffer_[idx].status_flags = status_flags;
        std::memcpy(buffer_[idx].latents, latents, 16);

        if (count_ < MaxWindows) {
            count_++;
        } else {
            // Overwrite oldest window
            head_ = (head_ + 1) % MaxWindows;
        }
        return true;
    }

    size_t count() const { return count_; }
    bool is_full() const { return count_ == MaxWindows; }

    /**
     * @brief Assembles full 176-byte DolphinSuperFrame and clears ring buffer.
     */
    bool assemble_superframe(uint16_t tag_id, DolphinSuperFrame& frame) {
        if (count_ < MaxWindows) return false;

        frame.header.magic = 0xD0;
        frame.header.version = 0x02;
        frame.header.tag_id = tag_id;
        frame.header.base_timestamp_sec = buffer_[head_].timestamp_sec;
        frame.header.depth_dm = buffer_[(head_ + count_ - 1) % MaxWindows].depth_dm; // latest depth
        frame.header.window_count = static_cast<uint8_t>(MaxWindows);
        frame.header.window_interval_ms = 1000;

        uint8_t cum_status = FLAG_OK;
        for (size_t i = 0; i < MaxWindows; ++i) {
            size_t src_idx = (head_ + i) % MaxWindows;
            cum_status |= buffer_[src_idx].status_flags;
            std::memcpy(&frame.payload[i * 16], buffer_[src_idx].latents, 16);
        }
        frame.header.status_bitmask = cum_status;

        // Compute CRC-16 over SuperHeader + Payload
        size_t crc_len = sizeof(SuperHeader) + DolphinSuperFrame::PAYLOAD_BYTES;
        frame.crc16 = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_len);

        // Reset buffer after flush
        head_ = 0;
        count_ = 0;
        return true;
    }

    void clear() {
        head_ = 0;
        count_ = 0;
    }

private:
    WindowEntry buffer_[MaxWindows];
    size_t head_;
    size_t count_;
};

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

        size_t crc_len = sizeof(SuperHeader) + DolphinSuperFrame::PAYLOAD_BYTES;
        uint16_t calculated = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_len);
        return (calculated == frame.crc16);
    }
};

} // namespace telemetry
} // namespace dolphin_hat
