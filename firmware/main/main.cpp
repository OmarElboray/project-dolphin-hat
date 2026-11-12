/**
 * @file main.cpp
 * @brief Firmware entry point for Project Dolphin Hat v2.0 (ESP32-S3)
 */

#include <cstdio>
#include "memory_profiler.hpp"
#include "encoder_engine.hpp"
#include "telemetry_packet.hpp"
#include "dual_core_tasks.hpp"

#if defined(ESP_PLATFORM)
#include "esp_log.h"
#include "nvs_flash.h"

extern "C" void app_main(void) {
    ESP_LOGI("DolphinHat", "Starting Project Dolphin Hat v2.0 (ESP32-S3)...");

    // Initialize NVS (Non-volatile storage for telemetry state)
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    // Initialize dual-core ML biotelemetry pipeline
    dolphin_hat::tasks::DualCorePipeline::start();

    // Print initial Harvard Edge-ML 3-Bucket Memory Report
    dolphin_hat::tasks::DualCorePipeline::g_memory_profiler.print_budget_report();
}

#else

// Host simulation entry point
int main() {
    printf("=========================================================================\n");
    printf(" Project Dolphin Hat v2.0 - Host Firmware Simulation & Validation\n");
    printf("=========================================================================\n\n");

    dolphin_hat::memory::ThreeBucketMemoryProfiler profiler;
    dolphin_hat::ml::EncoderEngine encoder;

    encoder.init(profiler);
    profiler.print_budget_report();

    // 1. Simulate physiological input waveform (256 samples)
    float input_waveform[dolphin_hat::ml::EncoderEngine::INPUT_LEN];
    for (size_t i = 0; i < dolphin_hat::ml::EncoderEngine::INPUT_LEN; ++i) {
        input_waveform[i] = std::sin(2.0f * 3.14159f * static_cast<float>(i) / 64.0f);
    }

    int8_t latents[dolphin_hat::ml::EncoderEngine::LATENT_DIM];
    uint8_t status_flags = 0;
    dolphin_hat::memory::CycleTimer timer;

    bool ok = encoder.encode_deterministic(input_waveform, latents, status_flags, timer, profiler);
    if (ok) {
        printf("[+] Deterministic inference succeeded!\n");
        printf("[+] Status Bitmask: 0x%02X (LeadOff:%d, Artifact:%d, Bradycardia:%d, Anomaly:%d)\n",
               status_flags,
               (status_flags & dolphin_hat::telemetry::FLAG_LEAD_OFF) ? 1 : 0,
               (status_flags & dolphin_hat::telemetry::FLAG_HIGH_ARTIFACT) ? 1 : 0,
               (status_flags & dolphin_hat::telemetry::FLAG_BRADYCARDIA) ? 1 : 0,
               (status_flags & dolphin_hat::telemetry::FLAG_ANOMALY) ? 1 : 0);
        printf("[+] Latency: %u simulated cycles (approx %.2f ms @ 240 MHz)\n", 
               timer.get_elapsed_cycles(), timer.get_elapsed_ms(240));
        printf("[+] Quantized Latent Vector (INT8): [");
        for (size_t i = 0; i < dolphin_hat::ml::EncoderEngine::LATENT_DIM; ++i) {
            printf("%d%s", latents[i], (i + 1 < dolphin_hat::ml::EncoderEngine::LATENT_DIM) ? ", " : "");
        }
        printf("]\n\n");

        // 2. Single Telemetry Frame Packaging (28 bytes)
        dolphin_hat::telemetry::TelemetryFrame<dolphin_hat::ml::EncoderEngine::LATENT_DIM> frame;
        size_t frame_bytes = dolphin_hat::telemetry::TelemetryPacker::pack_int8(
            frame, 1, 1699000000, status_flags, latents, dolphin_hat::ml::EncoderEngine::LATENT_DIM
        );

        printf("[+] Single-Window Telemetry Frame: %zu bytes (CRC-16: %s)\n",
               frame_bytes, dolphin_hat::telemetry::TelemetryPacker::verify_frame(frame) ? "VALID" : "CORRUPT");

        // 3. Multi-Window DolphinSuperFrame Packaging (196 bytes)
        dolphin_hat::telemetry::DolphinPriorityDiveBuffer rtc_buffer;
        rtc_buffer.start_new_dive(1699000000);
        for (uint16_t w = 0; w < 10; ++w) {
            rtc_buffer.push(1699000000 + w * 60, 150, status_flags, latents); // 15.0m depth
        }

        dolphin_hat::telemetry::DolphinSuperFrame super_frame;
        bool assembled = rtc_buffer.assemble_superframe(0x4448, super_frame);
        if (assembled) {
            bool super_crc_valid = dolphin_hat::telemetry::TelemetryPacker::verify_superframe(super_frame);
            printf("[+] Multi-Window DolphinSuperFrame: %zu bytes (10 windows, CRC-16: %s)\n\n",
                   dolphin_hat::telemetry::DolphinSuperFrame::TOTAL_SIZE, super_crc_valid ? "VALID" : "CORRUPT");
        }

        // Print final memory & energy reports
        profiler.print_budget_report();
        profiler.print_energy_and_complexity_report(timer.get_elapsed_cycles());
    } else {
        printf("[-] Encoder execution failed!\n");
    }

    return 0;
}

#endif
