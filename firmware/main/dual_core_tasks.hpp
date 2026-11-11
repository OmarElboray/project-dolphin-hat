/**
 * @file dual_core_tasks.hpp
 * @brief ESP32-S3 Dual-Core FreeRTOS Task Architecture for Project Dolphin Hat v2.0
 * 
 * CORE 0: ADC sensor acquisition, circular windowing, and LPWAN / satellite packet framing.
 * CORE 1: Dedicated 1D-CNN deterministic ML encoder inference with cycle-accurate profiling.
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

/**
 * @brief Message passing structure between Core 0 and Core 1.
 */
struct SensorWindowMessage {
    uint16_t seq_id;
    uint32_t timestamp_sec;
    bool is_diving;
    float samples[WINDOW_SAMPLES];
};

struct EncodedLatentMessage {
    uint16_t seq_id;
    uint32_t timestamp_sec;
    bool is_diving;
    int8_t latents[LATENT_DIM];
    uint32_t inference_cycles;
    float inference_ms;
};

/**
 * @brief Dual-core pipeline coordinator.
 */
class DualCorePipeline {
public:
    static inline memory::ThreeBucketMemoryProfiler g_memory_profiler;
    static inline ml::EncoderEngine g_encoder;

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

        // Pin Sensor Acquisition & Uplink to CORE 0
        xTaskCreatePinnedToCore(
            core0_acquisition_and_framing_task,
            "Core0_Acq_Uplink",
            4096,
            nullptr,
            5,
            &s_core0_task_handle,
            0 // Core ID 0
        );

        // Pin Deterministic Neural Inference to CORE 1
        xTaskCreatePinnedToCore(
            core1_encoder_inference_task,
            "Core1_ML_Encoder",
            6144,
            nullptr,
            10, // Higher priority for real-time DSP/ML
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
     * @brief CORE 0: Sensor Acquisition, Windowing, and Telemetry Framing.
     */
    static void core0_acquisition_and_framing_task(void* pvParameters) {
        uint16_t sequence = 0;
        telemetry::TelemetryFrame<LATENT_DIM> tx_frame;

        while (true) {
            // 1. Simulate DMA ADC sample window ready (e.g., 256 samples @ 256 Hz = 1 sec window)
            SensorWindowMessage msg;
            msg.seq_id = ++sequence;
            msg.timestamp_sec = static_cast<uint32_t>(xTaskGetTickCount() * portTICK_PERIOD_MS / 1000);
            msg.is_diving = (sequence % 5 == 0); // dive cycle toggle

            // Fill synthetic physiological pulse
            for (size_t i = 0; i < WINDOW_SAMPLES; ++i) {
                float t = static_cast<float>(i) / 256.0f;
                msg.samples[i] = std::sin(2.0f * 3.14159f * 1.2f * t); // synthetic cardiac wave
            }

            // Dispatch to Core 1 for neural compression
            xQueueSend(s_sensor_queue, &msg, portMAX_DELAY);

            // 2. Wait for compressed latent vector from Core 1
            EncodedLatentMessage latent_msg;
            if (xQueueReceive(s_latent_queue, &latent_msg, portMAX_DELAY) == pdTRUE) {
                // 3. Frame into satellite / LPWAN telemetry packet with CRC-16
                size_t frame_bytes = telemetry::TelemetryPacker::pack_int8(
                    tx_frame,
                    latent_msg.seq_id,
                    latent_msg.timestamp_sec,
                    latent_msg.is_diving,
                    latent_msg.latents,
                    LATENT_DIM
                );

                bool crc_ok = telemetry::TelemetryPacker::verify_frame(tx_frame);
                ESP_LOGI("Core0", "Frame #%u: %zu bytes framed (CRC16: %s). Latency: %.2f ms (%lu cycles)",
                         tx_frame.header.seq_id, frame_bytes, crc_ok ? "VALID" : "CORRUPT",
                         latent_msg.inference_ms, latent_msg.inference_cycles);

                // Stack high-water mark logging
                UBaseType_t stack_free = uxTaskGetStackHighWaterMark(nullptr);
                ESP_LOGD("Core0", "Core 0 Stack High-Water Mark: %u bytes remaining", (unsigned int)stack_free);
            }

            vTaskDelay(pdMS_TO_TICKS(1000)); // 1 Hz telemetry window period
        }
    }

    /**
     * @brief CORE 1: Dedicated Deterministic ML Inference Engine.
     */
    static void core1_encoder_inference_task(void* pvParameters) {
        memory::CycleTimer timer;
        SensorWindowMessage in_msg;
        EncodedLatentMessage out_msg;

        while (true) {
            // Wait for sensor window from Core 0
            if (xQueueReceive(s_sensor_queue, &in_msg, portMAX_DELAY) == pdTRUE) {
                out_msg.seq_id = in_msg.seq_id;
                out_msg.timestamp_sec = in_msg.timestamp_sec;
                out_msg.is_diving = in_msg.is_diving;

                // Run deterministic 1D-CNN encoder (zero sampling, evaluates mu only)
                bool ok = g_encoder.encode_deterministic(
                    in_msg.samples,
                    out_msg.latents,
                    timer,
                    g_memory_profiler
                );

                if (ok) {
                    out_msg.inference_cycles = timer.get_elapsed_cycles();
                    out_msg.inference_ms = timer.get_elapsed_ms(240);

                    // Send encoded latent representation back to Core 0
                    xQueueSend(s_latent_queue, &out_msg, portMAX_DELAY);
                }

                // Core 1 Stack high-water mark logging
                UBaseType_t stack_free = uxTaskGetStackHighWaterMark(nullptr);
                ESP_LOGD("Core1", "Core 1 Stack High-Water Mark: %u bytes remaining", (unsigned int)stack_free);
            }
        }
    }
#endif
};

} // namespace tasks
} // namespace dolphin_hat
