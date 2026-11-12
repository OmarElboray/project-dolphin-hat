/**
 * @file dual_core_tasks.hpp
 * @brief ESP32-S3 Dual-Core FreeRTOS Task Architecture for Project Dolphin Hat v2.0
 * 
 * CORE 0: ADC sensor acquisition, dive depth monitoring, RTC multi-window buffering,
 *         and 176-byte DolphinSuperFrame satellite packaging.
 * CORE 1: Dedicated INT8 1D-CNN deterministic inference, hardware signal-quality
 *         bitmask evaluation, and lead-off bypass.
 */

#pragma once

#include <cstdint>
#include <cstdio>

#include "memory_profiler.hpp"
#include "encoder_engine.hpp"
#include "telemetry_packet.hpp"

#if defined(ESP_PLATFORM)
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_log.h"
#endif

namespace dolphin_hat {
namespace tasks {

constexpr size_t WINDOW_SAMPLES = dolphin_encoder::INPUT_LENGTH; // 256 samples
constexpr size_t LATENT_DIM = dolphin_encoder::LATENT_DIM;       // 16 elements
constexpr uint16_t DEFAULT_TAG_ID = 0x4448;                      // 'DH' (Dolphin Hat)

/**
 * @brief Message passing structure between Core 0 and Core 1.
 */
struct SensorWindowMessage {
    uint16_t seq_id;
    uint32_t timestamp_sec;
    uint16_t depth_dm;              // Hydrostatic depth in decimeters
    bool     saltwater_switch_dry;  // True when tag surfaces into air
    float    samples[WINDOW_SAMPLES];
};

struct EncodedLatentMessage {
    uint16_t seq_id;
    uint32_t timestamp_sec;
    uint16_t depth_dm;
    uint8_t  status_flags;          // Bitmask of telemetry::StatusFlags
    int8_t   latents[LATENT_DIM];
    uint32_t inference_cycles;
    float    inference_ms;
};

/**
 * @brief Dual-core pipeline coordinator.
 */
class DualCorePipeline {
public:
    static inline memory::ThreeBucketMemoryProfiler g_memory_profiler;
    static inline ml::EncoderEngine g_encoder;
    static inline telemetry::DiveStateMachine s_dive_state_machine;

    // Multi-window ring buffer retained in RTC Fast Memory across Deep Sleep
    static inline DOLPHIN_RTC_DATA telemetry::DolphinRtcRingBuffer<10> s_rtc_ring_buffer;

#if defined(ESP_PLATFORM)
    static inline QueueHandle_t s_sensor_queue = nullptr;
    static inline QueueHandle_t s_latent_queue = nullptr;
    static inline TaskHandle_t s_core0_task_handle = nullptr;
    static inline TaskHandle_t s_core1_task_handle = nullptr;
#endif

    /**
     * @brief Initialize queues and dual-core tasks.
     */
    static bool start() {
        g_encoder.init(g_memory_profiler);

#if defined(ESP_PLATFORM)
        s_sensor_queue = xQueueCreate(2, sizeof(SensorWindowMessage));
        s_latent_queue = xQueueCreate(2, sizeof(EncodedLatentMessage));

        if (!s_sensor_queue || !s_latent_queue) {
            ESP_LOGE("DolphinHat", "Failed to create FreeRTOS inter-core queues!");
            return false;
        }

        // Pin Sensor Acquisition, State Machine & Super-Framing to CORE 0
        xTaskCreatePinnedToCore(
            core0_acquisition_and_framing_task,
            "Core0_Acq_Uplink",
            4096,
            nullptr,
            5,
            &s_core0_task_handle,
            0 // Core ID 0
        );

        // Pin Deterministic Neural Inference & Quality Profiling to CORE 1
        xTaskCreatePinnedToCore(
            core1_encoder_inference_task,
            "Core1_ML_Encoder",
            6144,
            nullptr,
            10, // Higher priority for real-time inference
            &s_core1_task_handle,
            1 // Core ID 1
        );

        ESP_LOGI("DolphinHat", "Dual-core FreeRTOS tasks started successfully (Core 0: Sys, Core 1: ML)");
        return true;
#else
        printf("[Host Mode] DualCorePipeline initialized in simulation mode.\n");
        return true;
#endif
    }

#if defined(ESP_PLATFORM)
    /**
     * @brief CORE 0: Sensor Acquisition, Dive State Machine, and Satellite Super-Framing.
     */
    static void core0_acquisition_and_framing_task(void* pvParameters) {
        uint16_t sequence = 0;
        telemetry::DolphinSuperFrame super_frame;

        while (true) {
            // 1. Simulate DMA ADC & Hydrostatic Pressure Sensor reading
            SensorWindowMessage msg;
            msg.seq_id = ++sequence;
            msg.timestamp_sec = static_cast<uint32_t>(xTaskGetTickCount() * portTICK_PERIOD_MS / 1000);

            // Dive simulation: 10 cycles submerged (e.g. 25.0m), 2 cycles surfaced (0.2m, switch dry)
            bool surfaced_now = ((sequence % 12) >= 10);
            msg.depth_dm = surfaced_now ? 2 : 250; // 0.2m vs 25.0m
            msg.saltwater_switch_dry = surfaced_now;

            // Generate physiological cardiac waveform
            for (size_t i = 0; i < WINDOW_SAMPLES; ++i) {
                float t = static_cast<float>(i) / 256.0f;
                msg.samples[i] = std::sin(2.0f * 3.14159f * 1.1f * t);
            }

            // Dispatch to Core 1 for neural compression
            xQueueSend(s_sensor_queue, &msg, portMAX_DELAY);

            // 2. Receive compressed latents and status flags from Core 1
            EncodedLatentMessage latent_msg;
            if (xQueueReceive(s_latent_queue, &latent_msg, portMAX_DELAY) == pdTRUE) {
                // 3. Update Tag Dive-Surface State Machine
                telemetry::DiveStateMachine::State current_state = 
                    s_dive_state_machine.update(latent_msg.depth_dm, msg.saltwater_switch_dry);

                // Push compressed window into RTC SRAM ring buffer (persists across deep sleep)
                s_rtc_ring_buffer.push(
                    latent_msg.timestamp_sec,
                    latent_msg.depth_dm,
                    latent_msg.status_flags,
                    latent_msg.latents
                );

                if (current_state == telemetry::DiveStateMachine::SURFACED_BURST_TX) {
                    if (s_rtc_ring_buffer.is_full()) {
                        // Flush 10 windows into a 176-byte DolphinSuperFrame
                        bool assembled = s_rtc_ring_buffer.assemble_superframe(DEFAULT_TAG_ID, super_frame);
                        if (assembled) {
                            bool crc_valid = telemetry::TelemetryPacker::verify_superframe(super_frame);
                            ESP_LOGI("Core0", "=== SURFACED BURST TX: Assembled 176-byte SuperFrame (CRC: %s) ===",
                                     crc_valid ? "VALID" : "CORRUPT");
                            ESP_LOGI("Core0", "  * Base Time: %lu, Depth: %.1fm, Bitmask: 0x%02X, Windows: %u",
                                     super_frame.header.base_timestamp_sec,
                                     static_cast<float>(super_frame.header.depth_dm) / 10.0f,
                                     super_frame.header.status_bitmask,
                                     super_frame.header.window_count);
                        }
                    }
                } else {
                    ESP_LOGD("Core0", "SUBMERGED_LOGGING: Depth %.1fm, Buffered: %zu/10 windows (Radio OFF)",
                             static_cast<float>(latent_msg.depth_dm) / 10.0f, s_rtc_ring_buffer.count());
                }
            }

            vTaskDelay(pdMS_TO_TICKS(1000)); // 1 Hz window rate
        }
    }

    /**
     * @brief CORE 1: Dedicated Deterministic ML Inference & Quality Filtering.
     */
    static void core1_encoder_inference_task(void* pvParameters) {
        memory::CycleTimer timer;
        SensorWindowMessage in_msg;
        EncodedLatentMessage out_msg;

        while (true) {
            if (xQueueReceive(s_sensor_queue, &in_msg, portMAX_DELAY) == pdTRUE) {
                out_msg.seq_id = in_msg.seq_id;
                out_msg.timestamp_sec = in_msg.timestamp_sec;
                out_msg.depth_dm = in_msg.depth_dm;

                // Run deterministic INT8 encoder with hardware quality bitmask analysis
                bool ok = g_encoder.encode_deterministic(
                    in_msg.samples,
                    out_msg.latents,
                    out_msg.status_flags,
                    timer,
                    g_memory_profiler
                );

                if (ok) {
                    out_msg.inference_cycles = timer.get_elapsed_cycles();
                    out_msg.inference_ms = timer.get_elapsed_ms(240);

                    // Send back to Core 0 for RTC buffering
                    xQueueSend(s_latent_queue, &out_msg, portMAX_DELAY);
                }
            }
        }
    }
#endif
};

} // namespace tasks
} // namespace dolphin_hat
