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

    // Simulate input waveform (256 samples)
    float input_waveform[dolphin_hat::ml::EncoderEngine::INPUT_LEN];
    for (size_t i = 0; i < dolphin_hat::ml::EncoderEngine::INPUT_LEN; ++i) {
        input_waveform[i] = std::sin(2.0f * 3.14159f * static_cast<float>(i) / 64.0f);
    }

    int8_t latents[dolphin_hat::ml::EncoderEngine::LATENT_DIM];
    dolphin_hat::memory::CycleTimer timer;

    bool ok = encoder.encode_deterministic(input_waveform, latents, timer, profiler);
    if (ok) {
        printf("[+] Deterministic inference succeeded!\n");
        printf("[+] Latency: %u simulated cycles (approx %.2f ms @ 240 MHz)\n", 
               timer.get_elapsed_cycles(), timer.get_elapsed_ms(240));
        printf("[+] Quantized Latent Vector (INT8): [");
        for (size_t i = 0; i < dolphin_hat::ml::EncoderEngine::LATENT_DIM; ++i) {
            printf("%d%s", latents[i], (i + 1 < dolphin_hat::ml::EncoderEngine::LATENT_DIM) ? ", " : "");
        }
        printf("]\n\n");

        // Telemetry frame packaging
        dolphin_hat::telemetry::TelemetryFrame<dolphin_hat::ml::EncoderEngine::LATENT_DIM> frame;
        size_t frame_bytes = dolphin_hat::telemetry::TelemetryPacker::pack_int8(
            frame, 1, 1699000000, false, latents, dolphin_hat::ml::EncoderEngine::LATENT_DIM
        );

        printf("[+] Packaged Telemetry Frame: %zu bytes\n", frame_bytes);
        printf("[+] CRC-16 Valid: %s\n\n", 
               dolphin_hat::telemetry::TelemetryPacker::verify_frame(frame) ? "YES" : "NO");

        // Print final memory report
        profiler.print_budget_report();
    } else {
        printf("[-] Encoder execution failed!\n");
    }

    return 0;
}

#endif
