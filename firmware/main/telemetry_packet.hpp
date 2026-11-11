/**
 * @file telemetry_packet.hpp
 * @brief Low-bandwidth Satellite (Iridium SBD) and LPWAN (LoRaWAN) Telemetry Framing
 * 
 * Packages compressed latent vectors from the ESP32-S3 encoder with CRC-16 error detection.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace dolphin_hat {
namespace telemetry {

#pragma pack(push, 1)

/**
 * @brief Telemetry packet header (10 bytes).
 */
struct PacketHeader {
    uint8_t  magic;          // 0xD0 (Dolphin sync marker)
    uint8_t  version;        // Protocol version (e.g., 0x02)
    uint16_t seq_id;         // Monotonic sequence number
    uint32_t timestamp_sec;  // Epoch or session timestamp
    uint8_t  flags;          // Bit 0: 0=INT8, 1=INT16; Bit 1: dive_flag
    uint8_t  latent_dim;     // Number of latent elements (e.g. 16)
};

/**
 * @brief Complete telemetry frame with header, quantized latent payload, and CRC-16.
 */
template <size_t MaxLatentBytes = 32>
struct TelemetryFrame {
    PacketHeader header;
    uint8_t payload[MaxLatentBytes];
    uint16_t crc16;

    size_t get_total_frame_size() const {
        return sizeof(PacketHeader) + header.latent_dim * ((header.flags & 0x01) ? 2 : 1) + sizeof(uint16_t);
    }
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
                crc = crc << 1;
            }
        }
    }
    return crc;
}

/**
 * @brief Packet serializer and validator.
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
        bool is_diving,
        const int8_t* latent_vector,
        uint8_t latent_dim
    ) {
        frame.header.magic = DOLPHIN_MAGIC;
        frame.header.version = PROTOCOL_VERSION;
        frame.header.seq_id = seq_id;
        frame.header.timestamp_sec = timestamp_sec;
        frame.header.flags = is_diving ? 0x02 : 0x00; // Bit 0: INT8 (0)
        frame.header.latent_dim = latent_dim;

        size_t payload_bytes = latent_dim * sizeof(int8_t);
        std::memcpy(frame.payload, latent_vector, payload_bytes);

        // Compute CRC over Header + Payload
        size_t crc_data_len = sizeof(PacketHeader) + payload_bytes;
        frame.crc16 = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_data_len);

        return crc_data_len + sizeof(uint16_t);
    }

    template <size_t MaxBytes>
    static bool verify_frame(const TelemetryFrame<MaxBytes>& frame) {
        if (frame.header.magic != DOLPHIN_MAGIC) return false;
        if (frame.header.version != PROTOCOL_VERSION) return false;

        size_t bytes_per_element = (frame.header.flags & 0x01) ? 2 : 1;
        size_t payload_bytes = frame.header.latent_dim * bytes_per_element;
        size_t crc_data_len = sizeof(PacketHeader) + payload_bytes;

        uint16_t calculated = compute_crc16(reinterpret_cast<const uint8_t*>(&frame), crc_data_len);
        return (calculated == frame.crc16);
    }
};

} // namespace telemetry
} // namespace dolphin_hat
