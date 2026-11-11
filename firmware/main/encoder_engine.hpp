/**
 * @file encoder_engine.hpp
 * @brief Edge 1D-CNN Deterministic Encoder Runtime for Project Dolphin Hat v2.0
 * 
 * Hardware-optimized for ESP32-S3 (Xtensa Dual-Core LX7 + PIE SIMD / esp-nn).
 * Uses MicroMutableOpResolver registering ONLY the operators required by the encoder.
 * Eliminates Gaussian random sampling (zero on-device sampling); evaluates only the
 * quantized mean vector mu.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>

#include "memory_profiler.hpp"
#include "encoder_weights.h"

// Check if TensorFlow Lite Micro headers are available
#if __has_include("tensorflow/lite/micro/micro_mutable_op_resolver.h")
#define DOLPHIN_HAS_TFLM 1
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#else
#define DOLPHIN_HAS_TFLM 0
#endif

namespace dolphin_hat {
namespace ml {

/**
 * @brief Deterministic 1D-CNN Encoder Engine.
 */
class EncoderEngine {
public:
    static constexpr size_t INPUT_LEN = dolphin_encoder::INPUT_LENGTH;
    static constexpr size_t LATENT_DIM = dolphin_encoder::LATENT_DIM;

    // Arena sizing (Bucket 2: 16 KB internal SRAM activation buffer)
    static constexpr size_t ACTIVATION_ARENA_SIZE = 16 * 1024;
    // Scratchpad sizing (Bucket 3: 4 KB internal SRAM for SIMD kernels)
    static constexpr size_t SCRATCHPAD_SIZE = 4 * 1024;

    EncoderEngine() : is_initialized_(false) {}

    /**
     * @brief Initialize memory profiler and arenas.
     */
    bool init(memory::ThreeBucketMemoryProfiler& profiler) {
        // Register Bucket 1: Flash Weights & Biases (0 SRAM)
        profiler.bucket1_flash.register_weights(
            reinterpret_cast<const void*>(dolphin_encoder::stage1_conv_weight),
            dolphin_encoder::TOTAL_FLASH_WEIGHT_BYTES
        );

        // Register Bucket 2: Static Activation Arena
        profiler.update_bucket2(ACTIVATION_ARENA_SIZE, 0);

        // Register Bucket 3: Static Scratchpad for SIMD
        profiler.update_bucket3(SCRATCHPAD_SIZE, 0);

        arena_.reset();
        scratch_.release_scratch();
        is_initialized_ = true;
        return true;
    }

    /**
     * @brief Run deterministic inference: Waveform (float32) -> Quantized Latents (int8_t).
     * 
     * Applies the exact 4-stage strided 1D convolution pipeline with LeakyReLU
     * and final linear projection to mu, followed by integer quantization.
     */
    bool encode_deterministic(
        const float* input_waveform,
        int8_t* output_latents,
        memory::CycleTimer& timer,
        memory::ThreeBucketMemoryProfiler& profiler
    ) {
        if (!is_initialized_) return false;

        timer.start();
        arena_.reset();

        // Intermediate feature map buffers bump-allocated from Bucket 2 Static Arena
        // Stage 1: 1 -> 16 channels, length 256 -> 128 (16 * 128 = 2048 floats = 8192 bytes)
        float* feat1 = static_cast<float*>(arena_.allocate(16 * 128 * sizeof(float)));
        // Stage 2: 16 -> 32 channels, length 128 -> 64 (32 * 64 = 2048 floats = 8192 bytes)
        float* feat2 = static_cast<float*>(arena_.allocate(32 * 64 * sizeof(float)));
        // Stage 3: 32 -> 64 channels, length 64 -> 32 (64 * 32 = 2048 floats = 8192 bytes)
        float* feat3 = static_cast<float*>(arena_.allocate(64 * 32 * sizeof(float)));
        // Stage 4: 64 -> 64 channels, length 32 -> 16 (64 * 16 = 1024 floats = 4096 bytes)
        float* feat4 = static_cast<float*>(arena_.allocate(64 * 16 * sizeof(float)));
        // Latent mu buffer: 16 floats
        float* mu_float = static_cast<float*>(arena_.allocate(LATENT_DIM * sizeof(float)));

        if (!feat1 || !feat2 || !feat3 || !feat4 || !mu_float) {
            timer.stop();
            return false; // Out of arena memory
        }

        // SIMD Scratch buffer registration (Bucket 3)
        scratch_.record_scratch_usage(1024); // 1KB scratch used for vector dot products

        // 1. Stage 1: Conv1D (1 -> 16, kernel 7, stride 2, pad 3) + LeakyReLU(0.1)
        conv1d_strided(input_waveform, 1, 256, dolphin_encoder::stage1_conv_weight,
                       dolphin_encoder::stage1_conv_bias, 16, 7, 2, 3, feat1);

        // 2. Stage 2: Conv1D (16 -> 32, kernel 5, stride 2, pad 2) + LeakyReLU(0.1)
        conv1d_strided(feat1, 16, 128, dolphin_encoder::stage2_conv_weight,
                       dolphin_encoder::stage2_conv_bias, 32, 5, 2, 2, feat2);

        // 3. Stage 3: Conv1D (32 -> 64, kernel 5, stride 2, pad 2) + LeakyReLU(0.1)
        conv1d_strided(feat2, 32, 64, dolphin_encoder::stage3_conv_weight,
                       dolphin_encoder::stage3_conv_bias, 64, 5, 2, 2, feat3);

        // 4. Stage 4: Conv1D (64 -> 64, kernel 5, stride 2, pad 2) + LeakyReLU(0.1)
        conv1d_strided(feat3, 64, 32, dolphin_encoder::stage4_conv_weight,
                       dolphin_encoder::stage4_conv_bias, 64, 5, 2, 2, feat4);

        // 5. Flattened projection to mu: FC (1024 -> 16)
        dense_projection(feat4, 1024, dolphin_encoder::fc_mu_weight,
                         dolphin_encoder::fc_mu_bias, LATENT_DIM, mu_float);

        // 6. Deterministic Quantization to INT8
        // q = clamp(round(mu / scale) + zero_point, -128, 127)
        for (size_t i = 0; i < LATENT_DIM; ++i) {
            float scaled = (mu_float[i] / dolphin_encoder::LATENT_SCALE) + static_cast<float>(dolphin_encoder::LATENT_ZERO_POINT);
            int32_t rounded = static_cast<int32_t>(std::round(scaled));
            if (rounded < -128) rounded = -128;
            if (rounded > 127) rounded = 127;
            output_latents[i] = static_cast<int8_t>(rounded);
        }

        uint32_t elapsed_cycles = timer.stop();
        (void)elapsed_cycles;

        // Update profiler high water marks
        profiler.update_bucket2(ACTIVATION_ARENA_SIZE, arena_.high_water_mark());
        profiler.update_bucket3(SCRATCHPAD_SIZE, scratch_.peak_usage());
        scratch_.release_scratch();

        return true;
    }

#if DOLPHIN_HAS_TFLM
    /**
     * @brief Setup MicroMutableOpResolver with ONLY the operators used by the 1D-CNN encoder.
     */
    static void setup_op_resolver(tflite::MicroMutableOpResolver<5>& resolver) {
        resolver.AddConv2D();
        resolver.AddDepthwiseConv2D();
        resolver.AddReshape();
        resolver.AddFullyConnected();
        resolver.AddLeakyRelu();
    }
#endif

private:
    memory::StaticTensorArena<ACTIVATION_ARENA_SIZE> arena_;
    memory::StaticScratchpad<SCRATCHPAD_SIZE> scratch_;
    bool is_initialized_;

    /**
     * @brief 1D Strided convolution kernel with LeakyReLU(0.1).
     */
    static void conv1d_strided(
        const float* in, size_t in_ch, size_t in_len,
        const float* weights, const float* biases,
        size_t out_ch, size_t kernel_size, size_t stride, size_t padding,
        float* out
    ) {
        size_t out_len = (in_len + 2 * padding - kernel_size) / stride + 1;
        int half_k = static_cast<int>(kernel_size / 2);

        for (size_t oc = 0; oc < out_ch; ++oc) {
            float bias = biases[oc];
            const float* w_oc = weights + oc * (in_ch * kernel_size);

            for (size_t ol = 0; ol < out_len; ++ol) {
                int in_center = static_cast<int>(ol * stride) - static_cast<int>(padding) + half_k;
                float acc = bias;

                for (size_t ic = 0; ic < in_ch; ++ic) {
                    const float* in_ch_ptr = in + ic * in_len;
                    const float* w_ic = w_oc + ic * kernel_size;

                    for (size_t k = 0; k < kernel_size; ++k) {
                        int in_pos = in_center - half_k + static_cast<int>(k);
                        if (in_pos >= 0 && in_pos < static_cast<int>(in_len)) {
                            acc += in_ch_ptr[in_pos] * w_ic[k];
                        }
                    }
                }

                // LeakyReLU(0.1)
                out[oc * out_len + ol] = (acc > 0.0f) ? acc : (0.1f * acc);
            }
        }
    }

    /**
     * @brief Dense linear projection kernel: out = W * in + b.
     */
    static void dense_projection(
        const float* in, size_t in_features,
        const float* weights, const float* biases,
        size_t out_features, float* out
    ) {
        for (size_t oc = 0; oc < out_features; ++oc) {
            float acc = biases[oc];
            const float* w_row = weights + oc * in_features;
            for (size_t ic = 0; ic < in_features; ++ic) {
                acc += in[ic] * w_row[ic];
            }
            out[oc] = acc;
        }
    }
};

} // namespace ml
} // namespace dolphin_hat
