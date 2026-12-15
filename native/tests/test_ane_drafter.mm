#import "tokspur/ane_drafter.hpp"
#include "tokspur/dflash2_drafter.hpp"
#include "tokspur/expert_lanes.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/speculative_controls.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreML/CoreML.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace tokspur;

void require_true(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Verification failure: " + message);
    }
}

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(std::string_view prefix) {
        path = std::filesystem::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

NSString* const kMetalTestShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct GridShape {
    uint rows;
    uint cols;
    uint row_stride;
};

kernel void write_pattern_f32(device float* dst [[buffer(0)]],
                              constant GridShape& shape [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.cols || gid.y >= shape.rows) return;
    const uint idx = gid.y * shape.row_stride + gid.x;
    dst[idx] = float(gid.y * 100u + gid.x) * 0.25f - 3.5f;
}

kernel void read_scale_f32(device const float* src [[buffer(0)]],
                           device float* out_dense [[buffer(1)]],
                           constant GridShape& shape [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.cols || gid.y >= shape.rows) return;
    const uint src_idx = gid.y * shape.row_stride + gid.x;
    const uint dst_idx = gid.y * shape.cols + gid.x;
    out_dense[dst_idx] = src[src_idx] * 2.0f + 1.0f;
}

kernel void write_pattern_f16(device half* dst [[buffer(0)]],
                              constant GridShape& shape [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.cols || gid.y >= shape.rows) return;
    const uint idx = gid.y * shape.row_stride + gid.x;
    dst[idx] = half(float(gid.y * 32u + gid.x) * 0.125f - 2.0f);
}

kernel void read_bits_f16(device const ushort* src [[buffer(0)]],
                          device ushort* out_dense [[buffer(1)]],
                          constant GridShape& shape [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.cols || gid.y >= shape.rows) return;
    const uint src_idx = gid.y * shape.row_stride + gid.x;
    const uint dst_idx = gid.y * shape.cols + gid.x;
    out_dense[dst_idx] = src[src_idx];
}
)";

struct GridShapeGpu {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t row_stride = 0;
};

struct Test1Metrics {
    uint64_t fp32_bytes_per_row = 0;
    uint64_t fp16_bytes_per_row = 0;
    bool zero_copy_pointer_verified = false;
    bool pixel_buffer_verified = false;
};

Test1Metrics run_test1_iosurface_metal_multiarray_bridge() {
    Test1Metrics metrics{};
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require_true(device != nil, "MTLCreateSystemDefaultDevice returned nil");
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require_true(queue != nil, "MTLCommandQueue creation failed");

        NSError* shader_err = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kMetalTestShaderSource
                                                      options:nil
                                                        error:&shader_err];
        require_true(library != nil, "Failed to compile inline Metal compute test shaders");

        auto make_pso = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [library newFunctionWithName:fn_name];
            require_true(fn != nil, "Missing Metal shader function");
            NSError* pso_err = nil;
            id<MTLComputePipelineState> pso =
                [device newComputePipelineStateWithFunction:fn error:&pso_err];
            require_true(pso != nil, "Failed to build Metal compute pipeline state");
            return pso;
        };

        id<MTLComputePipelineState> pso_write_f32 = make_pso(@"write_pattern_f32");
        id<MTLComputePipelineState> pso_read_f32 = make_pso(@"read_scale_f32");
        id<MTLComputePipelineState> pso_write_f16 = make_pso(@"write_pattern_f16");
        id<MTLComputePipelineState> pso_read_f16 = make_pso(@"read_bits_f16");

        // --- 1A. FP32 non-multiple-of-64 width [5, 19] (76 bytes -> 128-byte aligned pitch) ---
        constexpr uint32_t kRows = 5;
        constexpr uint32_t kCols = 19;
        IosurfaceMetalTensor fp32_tensor(device, kRows, kCols, AneTensorDType::fp32);

        metrics.fp32_bytes_per_row = fp32_tensor.bytes_per_row();
        require_true((fp32_tensor.bytes_per_row() % kAneRowAlignmentBytes) == 0u,
                     "FP32 bytes_per_row must be 64-byte aligned");
        require_true(fp32_tensor.bytes_per_row() >= kCols * sizeof(float),
                     "FP32 bytes_per_row smaller than logical row width");
        require_true((IOSurfaceGetBytesPerRow(fp32_tensor.iosurface()) % 64u) == 0u,
                     "Underlying IOSurfaceGetBytesPerRow must be 64-byte aligned");
        require_true((fp32_tensor.alloc_size_bytes() % kAneRowAlignmentBytes) == 0u,
                     "FP32 alloc_size_bytes must be 64-byte aligned");
        require_true(fp32_tensor.is_unified_zero_copy(),
                     "FP32 IOSurface base address and MTLBuffer contents must match zero-copy");

        const GridShapeGpu shape_f32{
            kRows, kCols, static_cast<uint32_t>(fp32_tensor.row_stride_elements())};

        // Metal compute shader writes initial pattern into IOSurface-backed MTLBuffer.
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_write_f32];
            [enc setBuffer:fp32_tensor.metal_buffer() offset:0 atIndex:0];
            [enc setBytes:&shape_f32 length:sizeof(shape_f32) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(kCols, kRows, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 5, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require_true(cmd.status == MTLCommandBufferStatusCompleted,
                         "Metal write_pattern_f32 command buffer failed");
        }

        // CPU & Core ML zero-copy read + in-place mutation via MLMultiArray.
        MLMultiArray* ml_view_f32 = fp32_tensor.create_multi_array_view();
        require_true(ml_view_f32.strides.count == 2u, "Expected 2D MLMultiArray strides");
        require_true(ml_view_f32.strides[0].unsignedLongLongValue ==
                         fp32_tensor.row_stride_elements(),
                     "MLMultiArray outer stride must match 64-byte-aligned row stride");
        require_true(ml_view_f32.strides[1].unsignedLongLongValue == 1ULL,
                     "MLMultiArray inner stride must equal 1");

        __block const void* observed_read_ptr = nullptr;
        [ml_view_f32 getBytesWithHandler:^(const void* bytes, NSInteger size) {
            observed_read_ptr = bytes;
            require_true(size > 0, "MLMultiArray getBytesWithHandler reported non-positive size");
        }];
        require_true(observed_read_ptr == fp32_tensor.base_address() &&
                         observed_read_ptr == fp32_tensor.metal_buffer_contents(),
                     "MLMultiArray read pointer differs from IOSurface/MTLBuffer base address");

        {
            auto rguard = fp32_tensor.cpu_read_guard();
            for (uint32_t r = 0; r < kRows; ++r) {
                for (uint32_t c = 0; c < kCols; ++c) {
                    const float expected = static_cast<float>(r * 100u + c) * 0.25f - 3.5f;
                    const float via_guard = rguard.read_f32(r, c);
                    const float via_ml = ml_view_f32[@[ @(r), @(c) ]].floatValue;
                    require_true(via_guard == expected && via_ml == expected,
                                 "Zero-copy CPU/MLMultiArray read mismatch after Metal write");
                }
            }
        }

        // Mutate directly through Core ML MLMultiArray (verifying zero-copy in-place mutation).
        fp32_tensor.lock_cpu_write();
        __block void* observed_mut_ptr = nullptr;
        [ml_view_f32 getMutableBytesWithHandler:^(void* mutableBytes,
                                                  NSInteger /*size*/,
                                                  NSArray<NSNumber*>* strides) {
            observed_mut_ptr = mutableBytes;
            const uint64_t s0 = strides[0].unsignedLongLongValue;
            auto* fptr = static_cast<float*>(mutableBytes);
            for (uint32_t r = 0; r < kRows; ++r) {
                for (uint32_t c = 0; c < kCols; ++c) {
                    fptr[r * s0 + c] = static_cast<float>(r * 50u + c) * -0.5f + 7.25f;
                }
            }
        }];
        // Also mutate a sentinel coordinate via subscript API to exercise NSNumber keyed write.
        ml_view_f32[@[ @2, @11 ]] = @(42.125f);
        fp32_tensor.unlock_cpu_write();

        require_true(observed_mut_ptr == fp32_tensor.base_address(),
                     "MLMultiArray getMutableBytesWithHandler copied instead of mutating in-place");
        metrics.zero_copy_pointer_verified = true;

        // Metal compute shader reads updated values directly from shared MTLBuffer.
        id<MTLBuffer> verify_out_f32 =
            [device newBufferWithLength:kRows * kCols * sizeof(float)
                                options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_read_f32];
            [enc setBuffer:fp32_tensor.metal_buffer() offset:0 atIndex:0];
            [enc setBuffer:verify_out_f32 offset:0 atIndex:1];
            [enc setBytes:&shape_f32 length:sizeof(shape_f32) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(kCols, kRows, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 5, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require_true(cmd.status == MTLCommandBufferStatusCompleted,
                         "Metal read_scale_f32 command buffer failed");
        }

        const auto* gpu_out_f32 = static_cast<const float*>(verify_out_f32.contents);
        for (uint32_t r = 0; r < kRows; ++r) {
            for (uint32_t c = 0; c < kCols; ++c) {
                const float mutated = (r == 2u && c == 11u)
                                          ? 42.125f
                                          : (static_cast<float>(r * 50u + c) * -0.5f + 7.25f);
                const float expected_gpu = mutated * 2.0f + 1.0f;
                require_true(gpu_out_f32[r * kCols + c] == expected_gpu,
                             "Metal GPU readback after MLMultiArray mutation was not bit-exact");
            }
        }

        // --- 1B. FP16 3D shape [2, 3, 19] + CVPixelBuffer zero-copy bridge ---
        IosurfaceMetalTensor fp16_tensor(
            device, std::array<uint32_t, 3>{2u, 3u, kCols}, AneTensorDType::fp16);
        metrics.fp16_bytes_per_row = fp16_tensor.bytes_per_row();
        require_true((fp16_tensor.bytes_per_row() % kAneRowAlignmentBytes) == 0u,
                     "FP16 bytes_per_row must be 64-byte aligned");
        require_true(fp16_tensor.rows() == 6u && fp16_tensor.cols() == kCols,
                     "FP16 3D flattened surface geometry mismatch");
        require_true(fp16_tensor.is_unified_zero_copy(),
                     "FP16 IOSurface and MTLBuffer must share unified-memory address");

        const GridShapeGpu shape_f16{
            fp16_tensor.rows(), kCols, static_cast<uint32_t>(fp16_tensor.row_stride_elements())};
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_write_f16];
            [enc setBuffer:fp16_tensor.metal_buffer() offset:0 atIndex:0];
            [enc setBytes:&shape_f16 length:sizeof(shape_f16) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(kCols, fp16_tensor.rows(), 1)
           threadsPerThreadgroup:MTLSizeMake(8, 6, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require_true(cmd.status == MTLCommandBufferStatusCompleted,
                         "Metal write_pattern_f16 command buffer failed");
        }

        MLMultiArray* px_ml_view = fp16_tensor.create_pixel_buffer_multi_array();
        require_true(px_ml_view != nil && px_ml_view.pixelBuffer != nullptr,
                     "Expected CVPixelBuffer-backed FP16 MLMultiArray");
        require_true(CVPixelBufferGetIOSurface(px_ml_view.pixelBuffer) == fp16_tensor.iosurface(),
                     "CVPixelBuffer must wrap the exact same IOSurface without copying");
        metrics.pixel_buffer_verified = true;

        MLMultiArray* ptr_ml_view_f16 = fp16_tensor.create_multi_array_view();
        {
            auto wguard = fp16_tensor.cpu_write_guard();
            for (uint32_t r = 0; r < fp16_tensor.rows(); ++r) {
                for (uint32_t c = 0; c < kCols; ++c) {
                    const float expected = static_cast<float>(r * 32u + c) * 0.125f - 2.0f;
                    require_true(wguard.read_fp16_bits(r, c) == fp32_to_fp16_bits(expected),
                                 "FP16 pattern mismatch before mutation");
                }
            }
            ptr_ml_view_f16[@[ @1, @2, @17 ]] = @(-6.75f);
        }

        id<MTLBuffer> verify_out_f16 =
            [device newBufferWithLength:fp16_tensor.rows() * kCols * sizeof(uint16_t)
                                options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_read_f16];
            [enc setBuffer:fp16_tensor.metal_buffer() offset:0 atIndex:0];
            [enc setBuffer:verify_out_f16 offset:0 atIndex:1];
            [enc setBytes:&shape_f16 length:sizeof(shape_f16) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(kCols, fp16_tensor.rows(), 1)
           threadsPerThreadgroup:MTLSizeMake(8, 6, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require_true(cmd.status == MTLCommandBufferStatusCompleted,
                         "Metal read_bits_f16 command buffer failed");
        }

        const auto* gpu_bits_f16 = static_cast<const uint16_t*>(verify_out_f16.contents);
        for (uint32_t r = 0; r < fp16_tensor.rows(); ++r) {
            for (uint32_t c = 0; c < kCols; ++c) {
                const float val = (r == 5u && c == 17u)
                                      ? -6.75f
                                      : (static_cast<float>(r * 32u + c) * 0.125f - 2.0f);
                require_true(gpu_bits_f16[r * kCols + c] == fp32_to_fp16_bits(val),
                             "FP16 Metal readback bits differed after MLMultiArray mutation");
            }
        }

        // --- 1C. Zero-dimension and out-of-bounds refusal checks ---
        auto expect_throw = [](auto&& fn, const char* label) {
            bool threw = false;
            try {
                fn();
            } catch (const std::exception&) {
                threw = true;
            }
            require_true(threw, std::string("Expected exception for ") + label);
        };

        expect_throw([&] { IosurfaceMetalTensor bad(std::span<const uint32_t>{}); },
                     "empty shape");
        expect_throw([&] { IosurfaceMetalTensor bad(0u, 16u); }, "zero rows");
        expect_throw([&] { IosurfaceMetalTensor bad(4u, 0u); }, "zero cols");
        expect_throw(
            [&] { IosurfaceMetalTensor bad(std::array<uint32_t, 3>{2u, 0u, 8u}); },
            "zero middle dim");
        expect_throw([&] { IosurfaceMetalTensor bad(131072u, 16u); }, "excessive rows");
        expect_throw(
            [&] {
                auto g = fp32_tensor.cpu_read_guard();
                (void)g.read_f32(kRows, 0u);
            },
            "out-of-bounds row read");
        expect_throw(
            [&] {
                auto g = fp32_tensor.cpu_read_guard();
                (void)g.read_f32(0u, kCols);
            },
            "out-of-bounds col read");
        expect_throw([&] { (void)fp32_tensor.create_row_multi_array_view(kRows); },
                     "out-of-bounds row MLMultiArray view");
    }
    return metrics;
}

struct Test2Metrics {
    AneHardwareInfo hw{};
    float max_abs_ane_vs_ref = 0.0f;
    float max_abs_ane_vs_cpu = 0.0f;
    double ane_prime_ms = 0.0;
    double ane_draft_ms = 0.0;
    double ane_async_ms = 0.0;
    uint64_t zero_copy_in_hits = 0;
    uint64_t zero_copy_out_hits = 0;
};

Test2Metrics run_test2_coreml_ane_compilation_and_execution() {
    Test2Metrics metrics{};
    metrics.hw = query_ane_hardware_info();
    require_true(metrics.hw.unified_memory_metal_available,
                 "Expected Apple Silicon unified memory Metal device");

    ScopedTempDir temp_dir("tokspur_ane_model_test");
    const std::filesystem::path mlmodel_path = temp_dir.path / "synthetic_drafter.mlmodel";
    const std::filesystem::path mlmodelc_path = temp_dir.path / "synthetic_drafter.mlmodelc";

    constexpr uint32_t kHiddenDim = 64;
    constexpr uint32_t kInterDim = 128;
    constexpr uint32_t kVocabDim = 32;
    constexpr uint32_t kPrimeRows = 4;

    const auto spec = AneSyntheticDrafterSpec::make_deterministic(
        kHiddenDim, kInterDim, kVocabDim, AneTensorDType::fp16, 0x20261204ULL);
    spec.write_mlmodel_file(mlmodel_path);
    require_true(std::filesystem::exists(mlmodel_path), "Failed to write .mlmodel specification");

    const auto compiled = compile_coreml_model(mlmodel_path, mlmodelc_path);
    require_true(compiled == mlmodelc_path && std::filesystem::is_directory(mlmodelc_path),
                 "Core ML compilation did not produce expected .mlmodelc bundle");

    AneDrafterConfig ane_cfg{};
    ane_cfg.mode = AneOffloadMode::off;
    ane_cfg.compute_units = AneComputeUnits::cpu_and_ane;
    ane_cfg.allow_low_precision_gpu = true;

    AneDrafterConfig cpu_cfg = ane_cfg;
    cpu_cfg.mode = AneOffloadMode::full;
    cpu_cfg.compute_units = AneComputeUnits::cpu_only;

    CoreMlAneDrafter ane_drafter(mlmodelc_path, ane_cfg);
    CoreMlAneDrafter cpu_drafter(mlmodelc_path, cpu_cfg);

    // Also exercise direct on-the-fly .mlmodel loading + automatic temp cleanup.
    {
        AneDrafterConfig direct_cfg = ane_cfg;
        direct_cfg.mode = AneOffloadMode::full;
        CoreMlAneDrafter on_the_fly_drafter(mlmodel_path, direct_cfg);
        require_true(on_the_fly_drafter.should_execute(AneDrafterPhase::draft),
                     "Direct .mlmodel CoreMlAneDrafter should execute in full mode");
    }

    IosurfaceMetalTensor hidden_in(kPrimeRows, kHiddenDim, AneTensorDType::fp16);
    IosurfaceMetalTensor ane_hidden_out(kPrimeRows, kHiddenDim, AneTensorDType::fp16);
    IosurfaceMetalTensor ane_logits_out(kPrimeRows, kVocabDim, AneTensorDType::fp16);
    IosurfaceMetalTensor cpu_hidden_out(kPrimeRows, kHiddenDim, AneTensorDType::fp16);
    IosurfaceMetalTensor cpu_logits_out(kPrimeRows, kVocabDim, AneTensorDType::fp16);

    SplitMix64Rng input_rng(0x99887766ULL, 1ULL);
    std::vector<std::vector<float>> quantised_inputs(kPrimeRows, std::vector<float>(kHiddenDim));
    {
        auto wguard = hidden_in.cpu_write_guard();
        for (uint32_t r = 0; r < kPrimeRows; ++r) {
            for (uint32_t c = 0; c < kHiddenDim; ++c) {
                const double u = static_cast<double>(input_rng.next_grid_u53()) /
                                 static_cast<double>(kAneCdf53GridSize);
                const float val = static_cast<float>(u * 2.0 - 1.0);
                wguard.write_f32(r, c, val);
                quantised_inputs[r][c] = fp16_bits_to_fp32(fp32_to_fp16_bits(val));
            }
        }
    }

    const std::array<uint32_t, kPrimeRows> prime_tokens{101u, 2055u, 42u, 198887u};
    constexpr uint32_t kStartPos = 16u;

    // 1. Mode == off: both prime and draft must skip cleanly.
    const auto skip_prime = ane_drafter.prime_context(
        hidden_in, prime_tokens, kStartPos, &ane_hidden_out, &ane_logits_out);
    const auto skip_draft = ane_drafter.draft_step(
        hidden_in, prime_tokens[0], kStartPos, &ane_hidden_out, &ane_logits_out, 0u);
    require_true(!skip_prime.executed && !skip_draft.executed,
                 "AneOffloadMode::off must skip execution");
    require_true(ane_drafter.telemetry().mode_skips == 2u,
                 "Expected 2 mode_skips under AneOffloadMode::off");

    // 2. Mode == prime_only: prime_context executes on ANE; draft_step skips!
    ane_drafter.set_mode(AneOffloadMode::prime_only);
    const auto prime_res = ane_drafter.prime_context(
        hidden_in, prime_tokens, kStartPos, &ane_hidden_out, &ane_logits_out);
    require_true(prime_res.executed && prime_res.rows_processed == kPrimeRows &&
                     prime_res.ane_predict_ms > 0.0,
                 "prime_only mode failed to execute prime_context");
    metrics.ane_prime_ms = prime_res.ane_predict_ms;

    const auto prime_only_draft_skip = ane_drafter.draft_step(
        hidden_in, prime_tokens[0], kStartPos, &ane_hidden_out, &ane_logits_out, 0u);
    require_true(!prime_only_draft_skip.executed,
                 "prime_only mode must skip decode draft_step");

    // Compare CPU-only reference model across all primed rows.
    const auto cpu_prime_res = cpu_drafter.prime_context(
        hidden_in, prime_tokens, kStartPos, &cpu_hidden_out, &cpu_logits_out);
    require_true(cpu_prime_res.executed && cpu_prime_res.rows_processed == kPrimeRows,
                 "CPU Core ML drafter failed during prime_context");

    std::vector<float> ref_hidden(kHiddenDim);
    std::vector<float> ref_logits(kVocabDim);
    std::vector<float> got_ane_h(kHiddenDim), got_ane_l(kVocabDim);
    std::vector<float> got_cpu_h(kHiddenDim), got_cpu_l(kVocabDim);

    const auto accumulate_errors = [&](uint32_t row, uint32_t tok, uint32_t pos) {
        spec.evaluate_reference_f32(quantised_inputs[row], tok, pos, ref_hidden, ref_logits);
        {
            auto ah = ane_hidden_out.cpu_read_guard();
            auto al = ane_logits_out.cpu_read_guard();
            ah.read_row_as_f32(row, got_ane_h);
            al.read_row_as_f32(row, got_ane_l);
        }
        {
            auto ch = cpu_hidden_out.cpu_read_guard();
            auto cl = cpu_logits_out.cpu_read_guard();
            ch.read_row_as_f32(row, got_cpu_h);
            cl.read_row_as_f32(row, got_cpu_l);
        }
        for (uint32_t i = 0; i < kHiddenDim; ++i) {
            metrics.max_abs_ane_vs_ref = std::max(
                metrics.max_abs_ane_vs_ref, std::fabs(got_ane_h[i] - ref_hidden[i]));
            metrics.max_abs_ane_vs_cpu = std::max(
                metrics.max_abs_ane_vs_cpu, std::fabs(got_ane_h[i] - got_cpu_h[i]));
        }
        for (uint32_t v = 0; v < kVocabDim; ++v) {
            metrics.max_abs_ane_vs_ref = std::max(
                metrics.max_abs_ane_vs_ref, std::fabs(got_ane_l[v] - ref_logits[v]));
            metrics.max_abs_ane_vs_cpu = std::max(
                metrics.max_abs_ane_vs_cpu, std::fabs(got_ane_l[v] - got_cpu_l[v]));
        }
    };

    for (uint32_t r = 0; r < kPrimeRows; ++r) {
        accumulate_errors(r, prime_tokens[r], kStartPos + r);
    }

    // 3. Mode == full: synchronous draft_step AND asynchronous predict_async execute on ANE.
    ane_drafter.set_mode(AneOffloadMode::full);
    const auto draft_sync_res = ane_drafter.draft_step(
        hidden_in, 777u, 99u, &ane_hidden_out, &ane_logits_out, 0u);
    require_true(draft_sync_res.executed && draft_sync_res.ane_predict_ms > 0.0,
                 "full mode synchronous draft_step failed");
    metrics.ane_draft_ms = draft_sync_res.ane_predict_ms;

    const auto cpu_sync_res = cpu_drafter.draft_step(
        hidden_in, 777u, 99u, &cpu_hidden_out, &cpu_logits_out, 0u);
    require_true(cpu_sync_res.executed, "CPU synchronous draft_step failed");
    accumulate_errors(0u, 777u, 99u);

    auto async_fut = ane_drafter.predict_async(
        AneDrafterPhase::draft, hidden_in, 888u, 100u, &ane_hidden_out, &ane_logits_out, 1u);
    const auto async_res = async_fut.get();
    require_true(async_res.executed && async_res.ane_predict_ms > 0.0,
                 "Asynchronous Core ML ANE prediction failed");
    metrics.ane_async_ms = async_res.ane_predict_ms;

    (void)cpu_drafter.draft_step(hidden_in, 888u, 100u, &cpu_hidden_out, &cpu_logits_out, 1u);
    accumulate_errors(1u, 888u, 100u);

    const auto tel = ane_drafter.telemetry();
    metrics.zero_copy_in_hits = tel.input_zero_copy_views;
    metrics.zero_copy_out_hits = tel.output_backing_zero_copy_hits;

    require_true(tel.prime_predictions == kPrimeRows, "Unexpected prime_predictions count");
    require_true(tel.draft_predictions == 2u, "Unexpected draft_predictions count");
    require_true(tel.async_predictions == 1u, "Unexpected async_predictions count");
    require_true(tel.input_zero_copy_views >= 6u,
                 "Expected zero-copy IOSurface input MLMultiArray views on every prediction");
    require_true(metrics.max_abs_ane_vs_ref <= 5e-3f,
                 "FP16 ANE vs FP32 reference max_abs exceeded 5e-3 tolerance: " +
                     std::to_string(metrics.max_abs_ane_vs_ref));
    require_true(metrics.max_abs_ane_vs_cpu <= 5e-3f,
                 "FP16 ANE vs CPUOnly max_abs exceeded 5e-3 tolerance: " +
                     std::to_string(metrics.max_abs_ane_vs_cpu));

    return metrics;
}

struct Test3Metrics {
    double tvd_adversarial_logits = 0.0;
    double chi2_adversarial_logits = 0.0;
    double tvd_sparse_zero_q = 0.0;
    double chi2_sparse_zero_q = 0.0;
    double tvd_forced_zero_q_safety = 0.0;
    double mean_accepted_adversarial = 0.0;
};

Test3Metrics run_test3_cdf53_rejection_sampler() {
    Test3Metrics metrics{};
    constexpr uint32_t kVocab = 16;
    constexpr uint32_t kTrials = 50000;
    constexpr uint32_t kLookahead = 4;

    // --- 3A. 50,000 trials under heavily inverted/adversarial draft logits (K = 4) ---
    const std::array<float, kVocab> target_row_logits{
        2.40f, 1.85f, 1.30f, 0.95f, 0.60f, 0.25f, -0.10f, -0.35f,
        -0.60f, -0.85f, -1.10f, -1.35f, -1.55f, -1.75f, -1.95f, -2.15f};
    // Adversarial draft logits put highest probability mass on the LEAST likely target tokens!
    const std::array<float, kVocab> adv_draft_row_logits{
        -2.50f, -2.10f, -1.70f, -1.30f, -0.90f, -0.50f, -0.10f, 0.30f,
        0.70f, 1.05f, 1.35f, 1.65f, 1.95f, 2.25f, 2.55f, 2.85f};

    AneSamplingParams samp{};
    samp.temperature = 0.9f;
    samp.top_k = 16u;
    samp.top_p = 1.0f;

    const auto q_grid = quantise_logits_cdf53(adv_draft_row_logits, samp);
    const auto p_grid = quantise_logits_cdf53(target_row_logits, samp);

    std::vector<float> batch_draft_logits(kLookahead * kVocab);
    std::vector<float> batch_target_logits((kLookahead + 1u) * kVocab);
    for (uint32_t t = 0; t < kLookahead; ++t) {
        std::copy(adv_draft_row_logits.begin(), adv_draft_row_logits.end(),
                  batch_draft_logits.begin() + t * kVocab);
    }
    for (uint32_t t = 0; t <= kLookahead; ++t) {
        std::copy(target_row_logits.begin(), target_row_logits.end(),
                  batch_target_logits.begin() + t * kVocab);
    }

    std::array<uint64_t, kVocab> counts_adv{};
    uint64_t total_accepted = 0;
    for (uint32_t trial = 0; trial < kTrials; ++trial) {
        SplitMix64Rng proposal_rng(0xabcddcba12345678ULL, trial);
        std::array<uint32_t, kLookahead> drafts{};
        for (uint32_t t = 0; t < kLookahead; ++t) {
            drafts[t] = sample_token_cdf53(q_grid, proposal_rng);
        }

        const auto ver = verify_ane_draft_tokens_cdf53(
            drafts, batch_draft_logits, batch_target_logits, kVocab,
            samp, 0x55aa55aa99669966ULL, trial);
        require_true(ver.emitted_count == ver.accepted_count + 1u,
                     "emitted_count must equal accepted_count + 1");
        counts_adv[ver.emitted_tokens[0]] += 1ULL;
        total_accepted += ver.accepted_count;
    }
    metrics.mean_accepted_adversarial =
        static_cast<double>(total_accepted) / static_cast<double>(kTrials);

    for (uint32_t v = 0; v < kVocab; ++v) {
        const double exact_p =
            static_cast<double>(p_grid[v]) / static_cast<double>(kAneCdf53GridSize);
        const double emp_p =
            static_cast<double>(counts_adv[v]) / static_cast<double>(kTrials);
        metrics.tvd_adversarial_logits += 0.5 * std::fabs(emp_p - exact_p);
        const double expected_cnt = exact_p * static_cast<double>(kTrials);
        if (expected_cnt > 0.0) {
            const double diff = static_cast<double>(counts_adv[v]) - expected_cnt;
            metrics.chi2_adversarial_logits += (diff * diff) / expected_cnt;
        }
    }
    require_true(metrics.tvd_adversarial_logits < 0.008,
                 "Adversarial logit TVD exceeded 0.008: " +
                     std::to_string(metrics.tvd_adversarial_logits));
    // Chi-squared df = 15: p = 0.001 critical threshold is 37.70.
    require_true(metrics.chi2_adversarial_logits < 36.0,
                 "Adversarial logit chi-squared statistic out of bounds: " +
                     std::to_string(metrics.chi2_adversarial_logits));

    // --- 3B. 50,000 trials with sparse q(v) having exact zeros on 6 of 16 tokens ---
    std::array<double, kVocab> p_probs{
        0.16, 0.13, 0.11, 0.09, 0.08, 0.07, 0.06, 0.05,
        0.05, 0.04, 0.04, 0.03, 0.03, 0.025, 0.02, 0.015};
    // Tokens 0, 1, 2, 5, 8, 12 have q(v) == 0.0 while carrying > 45% of p(v)'s mass!
    std::array<double, kVocab> sparse_q_probs{
        0.00, 0.00, 0.00, 0.05, 0.05, 0.00, 0.10, 0.10,
        0.00, 0.12, 0.13, 0.15, 0.00, 0.10, 0.10, 0.10};

    std::vector<uint64_t> sparse_q_units(kVocab, 0ULL);
    {
        // Build matching 2^53 proposal units for sparse_q_probs.
        uint64_t sum_u = 0;
        for (uint32_t v = 0; v < kVocab; ++v) {
            sparse_q_units[v] = static_cast<uint64_t>(
                std::llround(sparse_q_probs[v] * static_cast<double>(kAneCdf53GridSize)));
            sum_u += sparse_q_units[v];
        }
        if (sum_u < kAneCdf53GridSize) sparse_q_units[11] += (kAneCdf53GridSize - sum_u);
        if (sum_u > kAneCdf53GridSize) sparse_q_units[11] -= (sum_u - kAneCdf53GridSize);
    }

    std::array<double, 2 * kVocab> two_row_p{};
    std::copy(p_probs.begin(), p_probs.end(), two_row_p.begin());
    std::copy(p_probs.begin(), p_probs.end(), two_row_p.begin() + kVocab);

    std::array<uint64_t, kVocab> counts_sparse{};
    for (uint32_t trial = 0; trial < kTrials; ++trial) {
        SplitMix64Rng prop_rng(0x13579bdf2468ace0ULL, trial);
        const uint32_t d0 = sample_token_cdf53(sparse_q_units, prop_rng);
        require_true(sparse_q_probs[d0] > 0.0, "Sampled zero-mass token from sparse_q_units");

        const std::array<uint32_t, 1> draft_tok{d0};
        const auto ver = verify_ane_draft_tokens_cdf53(
            draft_tok, sparse_q_probs, two_row_p, kVocab, 0xfeedfacecafebeefULL, trial, false);
        counts_sparse[ver.emitted_tokens[0]] += 1ULL;
    }

    for (uint32_t v = 0; v < kVocab; ++v) {
        const double emp_p =
            static_cast<double>(counts_sparse[v]) / static_cast<double>(kTrials);
        metrics.tvd_sparse_zero_q += 0.5 * std::fabs(emp_p - p_probs[v]);
        const double expected_cnt = p_probs[v] * static_cast<double>(kTrials);
        const double diff = static_cast<double>(counts_sparse[v]) - expected_cnt;
        metrics.chi2_sparse_zero_q += (diff * diff) / expected_cnt;
    }
    require_true(metrics.tvd_sparse_zero_q < 0.008,
                 "Sparse zero-q TVD exceeded 0.008: " + std::to_string(metrics.tvd_sparse_zero_q));
    require_true(metrics.chi2_sparse_zero_q < 36.0,
                 "Sparse zero-q chi-squared out of bounds: " +
                     std::to_string(metrics.chi2_sparse_zero_q));

    // --- 3C. Explicit q(d_t) == 0 zero-division safety (both p(d_t)==0 and p(d_t)>0) ---
    {
        // Case 1: q(d_0) == 0 AND p(d_0) == 0 -> must NEVER accept d_0 via 0 >= 0!
        std::array<double, kVocab> p_with_zero = p_probs;
        p_with_zero[0] = 0.0;
        p_with_zero[1] += 0.16; // keep normalised sum == 1.0
        std::array<double, 2 * kVocab> p_two_zero{};
        std::copy(p_with_zero.begin(), p_with_zero.end(), p_two_zero.begin());
        std::copy(p_with_zero.begin(), p_with_zero.end(), p_two_zero.begin() + kVocab);

        for (uint32_t trial = 0; trial < 256u; ++trial) {
            const std::array<uint32_t, 1> forced_zero_tok{0u};
            const auto ver = verify_ane_draft_tokens_cdf53(
                forced_zero_tok, sparse_q_probs, p_two_zero, kVocab, 0x11223344ULL, trial, false);
            require_true(ver.accepted_count == 0u && ver.emitted_tokens[0] != 0u,
                         "Zero-probability target token was erroneously accepted when q(d_t)==0");
        }

        // Case 2: All-zero degenerate draft distribution row q == 0!
        std::array<double, kVocab> all_zero_q{};
        const std::array<uint32_t, 1> forced_tok{3u};
        const auto ver_all_zero = verify_ane_draft_tokens_cdf53(
            forced_tok, all_zero_q, two_row_p, kVocab, 0x77889900ULL, 0u, false);
        require_true(ver_all_zero.accepted_count == 0u && ver_all_zero.emitted_count == 1u,
                     "All-zero q row failed safe rejection");

        // Case 3: Forced off-support d_0 = 0 where q(0) == 0 and p(0) == 0.16 over 50,000 trials.
        std::array<uint64_t, kVocab> counts_forced_zero{};
        for (uint32_t trial = 0; trial < kTrials; ++trial) {
            const std::array<uint32_t, 1> forced_d0{0u}; // sparse_q_probs[0] == 0.0!
            const auto ver = verify_ane_draft_tokens_cdf53(
                forced_d0, sparse_q_probs, two_row_p, kVocab, 0x3141592653589793ULL, trial, false);
            require_true(ver.accepted_count == 0u,
                         "Off-support q(d_t)==0 token must be rejected safely");
            counts_forced_zero[ver.emitted_tokens[0]] += 1ULL;
        }
        for (uint32_t v = 0; v < kVocab; ++v) {
            const double emp_p =
                static_cast<double>(counts_forced_zero[v]) / static_cast<double>(kTrials);
            metrics.tvd_forced_zero_q_safety += 0.5 * std::fabs(emp_p - p_probs[v]);
        }
        require_true(metrics.tvd_forced_zero_q_safety < 0.008,
                     "Forced q(d_t)==0 fallback TVD exceeded 0.008");
    }

    // --- 3D. Exact greedy parity (temperature == 0.0f), K = 16 full & partial match + ties ---
    {
        constexpr uint32_t kMaxK = 16;
        std::vector<float> greedy_draft_logits(kMaxK * kVocab, -1.0f);
        std::vector<float> greedy_target_logits((kMaxK + 1u) * kVocab, -5.0f);
        std::array<uint32_t, kMaxK + 1u> expected_argmax{};

        for (uint32_t t = 0; t <= kMaxK; ++t) {
            const uint32_t winner = (t * 5u + 3u) % kVocab;
            expected_argmax[t] = winner;
            greedy_target_logits[t * kVocab + winner] = 9.5f;
            // Introduce an exact tie at a higher token ID to verify lowest-ID tie-break.
            if (winner + 4u < kVocab) {
                greedy_target_logits[t * kVocab + (winner + 4u)] = 9.5f;
            }
        }

        AneSamplingParams greedy_params{};
        greedy_params.temperature = 0.0f;

        // Full 16-token acceptance + bonus token 16!
        std::array<uint32_t, kMaxK> all_match_drafts{};
        for (uint32_t t = 0; t < kMaxK; ++t) {
            all_match_drafts[t] = expected_argmax[t];
        }
        const auto full_greedy = verify_ane_draft_tokens_cdf53(
            all_match_drafts, greedy_draft_logits, greedy_target_logits, kVocab,
            greedy_params, 42ULL, 0ULL);
        require_true(full_greedy.all_accepted && full_greedy.accepted_count == kMaxK &&
                         full_greedy.emitted_count == kMaxK + 1u &&
                         full_greedy.rng_draws_consumed == 0ULL,
                     "Full K=16 greedy acceptance failed");
        for (uint32_t t = 0; t <= kMaxK; ++t) {
            require_true(full_greedy.emitted_tokens[t] == expected_argmax[t],
                         "Greedy emitted token mismatch at step " + std::to_string(t));
        }

        // Partial match: corrupt step 6 and verify IOSurface FP16 tensor overload parity!
        auto partial_drafts = all_match_drafts;
        partial_drafts[6] = (expected_argmax[6] + 1u) % kVocab;

        IosurfaceMetalTensor draft_surf(kMaxK, kVocab, AneTensorDType::fp16);
        IosurfaceMetalTensor target_surf(kMaxK + 1u, kVocab, AneTensorDType::fp16);
        {
            auto dw = draft_surf.cpu_write_guard();
            for (uint32_t t = 0; t < kMaxK; ++t) {
                dw.write_row_from_f32(
                    t, std::span<const float>(greedy_draft_logits.data() + t * kVocab, kVocab));
            }
            auto tw = target_surf.cpu_write_guard();
            for (uint32_t t = 0; t <= kMaxK; ++t) {
                tw.write_row_from_f32(
                    t, std::span<const float>(greedy_target_logits.data() + t * kVocab, kVocab));
            }
        }

        const auto partial_greedy = verify_ane_draft_tokens_cdf53(
            partial_drafts, draft_surf, target_surf, greedy_params, 42ULL, 9ULL);
        require_true(!partial_greedy.all_accepted && partial_greedy.accepted_count == 6u &&
                         partial_greedy.emitted_count == 7u &&
                         partial_greedy.bonus_or_replacement_token == expected_argmax[6],
                     "Partial greedy mismatch on FP16 IOSurface tensor overload");
        for (uint32_t t = 0; t <= 6u; ++t) {
            require_true(partial_greedy.emitted_tokens[t] == expected_argmax[t],
                         "Partial greedy prefix/replacement token mismatch");
        }
    }

    return metrics;
}

} // namespace

void run_test4_async_lifetime_and_staged_bundle_safety() {
    ScopedTempDir tmp("tokspur_ane_safety_test");

    constexpr uint32_t kHiddenDim = 64;
    constexpr uint32_t kInterDim = 128;
    constexpr uint32_t kVocabDim = 32;

    const auto spec1 = AneSyntheticDrafterSpec::make_deterministic(
        kHiddenDim, kInterDim, kVocabDim, AneTensorDType::fp16, 0x11112222ULL);
    const auto spec2 = AneSyntheticDrafterSpec::make_deterministic(
        kHiddenDim, kInterDim, kVocabDim, AneTensorDType::fp16, 0x33334444ULL);

    const auto model1_path = tmp.path / "spec1.mlmodel";
    const auto model2_path = tmp.path / "spec2.mlmodel";
    spec1.write_mlmodel_file(model1_path);
    spec2.write_mlmodel_file(model2_path);

    // 1. Mistaken directory argument without .mlmodelc extension must not touch unrelated files.
    const auto unrelated_dir = tmp.path / "user_directory";
    std::filesystem::create_directories(unrelated_dir);
    const auto unrelated_file = unrelated_dir / "important.txt";
    {
        std::ofstream out(unrelated_file);
        out << "keep me safe\n";
    }
    bool threw_non_mlmodelc = false;
    try {
        (void)compile_coreml_model(model1_path, unrelated_dir);
    } catch (const std::invalid_argument&) {
        threw_non_mlmodelc = true;
    }
    require_true(threw_non_mlmodelc && std::filesystem::exists(unrelated_file),
                 "compile_coreml_model must reject non-.mlmodelc directory without deleting files");

    // 2. Non-empty .mlmodelc directory containing unrelated files (no Core ML bundle artefacts) must be refused untouched.
    const auto fake_bundle_dir = tmp.path / "not_a_bundle.mlmodelc";
    std::filesystem::create_directories(fake_bundle_dir);
    const auto fake_bundle_file = fake_bundle_dir / "notes.txt";
    {
        std::ofstream out(fake_bundle_file);
        out << "unrelated data\n";
    }
    bool threw_unrecognised_bundle = false;
    try {
        (void)compile_coreml_model(model1_path, fake_bundle_dir);
    } catch (const std::invalid_argument&) {
        threw_unrecognised_bundle = true;
    }
    require_true(threw_unrecognised_bundle && std::filesystem::exists(fake_bundle_file),
                 "compile_coreml_model must refuse non-bundle .mlmodelc directory without deleting files");

    // 3. Regular file and symlink with .mlmodelc suffix must be refused untouched.
    const auto regular_mlmodelc = tmp.path / "regular_file.mlmodelc";
    {
        std::ofstream out(regular_mlmodelc);
        out << "file payload\n";
    }
    bool threw_regular_file = false;
    try {
        (void)compile_coreml_model(model1_path, regular_mlmodelc);
    } catch (const std::invalid_argument&) {
        threw_regular_file = true;
    }
    require_true(threw_regular_file && std::filesystem::is_regular_file(regular_mlmodelc),
                 "compile_coreml_model must refuse regular-file destination");

    const auto symlink_mlmodelc = tmp.path / "symlink.mlmodelc";
    std::filesystem::create_directory_symlink(unrelated_dir, symlink_mlmodelc);
    bool threw_symlink = false;
    try {
        (void)compile_coreml_model(model1_path, symlink_mlmodelc);
    } catch (const std::invalid_argument&) {
        threw_symlink = true;
    }
    require_true(threw_symlink && std::filesystem::exists(unrelated_file),
                 "compile_coreml_model must refuse symlink destination");

    // 4. Failed compile or failed staging must preserve an existing valid .mlmodelc bundle.
    const auto guarded_parent = tmp.path / "guarded_parent";
    std::filesystem::create_directories(guarded_parent);
    const auto live_bundle = guarded_parent / "active.mlmodelc";
    (void)compile_coreml_model(model1_path, live_bundle);
    require_true(std::filesystem::is_directory(live_bundle), "Initial live_bundle compilation failed");

    const auto corrupt_mlmodel = tmp.path / "corrupt.mlmodel";
    {
        std::ofstream out(corrupt_mlmodel, std::ios::binary);
        out << "not-a-valid-protobuf-mlmodel";
    }
    bool threw_corrupt = false;
    try {
        (void)compile_coreml_model(corrupt_mlmodel, live_bundle);
    } catch (const std::runtime_error&) {
        threw_corrupt = true;
    }
    require_true(threw_corrupt && std::filesystem::is_directory(live_bundle),
                 "Failed Core ML compilation deleted existing .mlmodelc bundle");

    if (::geteuid() != 0) {
        require_true(::chmod(guarded_parent.c_str(), 0500) == 0, "chmod 0500 failed");
        struct RestorePerm {
            std::filesystem::path dir;
            ~RestorePerm() { (void)::chmod(dir.c_str(), 0700); }
        } restore_perm{guarded_parent};

        bool threw_readonly_stage = false;
        try {
            (void)compile_coreml_model(model2_path, live_bundle);
        } catch (const std::runtime_error&) {
            threw_readonly_stage = true;
        }
        (void)::chmod(guarded_parent.c_str(), 0700);
        require_true(threw_readonly_stage && std::filesystem::is_directory(live_bundle),
                     "Failed bundle staging in read-only parent lost existing .mlmodelc bundle");
    }

    // Verify the preserved spec1 bundle still loads and matches spec1 reference outputs!
    AneDrafterConfig cfg{};
    cfg.mode = AneOffloadMode::full;
    cfg.compute_units = AneComputeUnits::cpu_only;
    {
        CoreMlAneDrafter preserved_drafter(live_bundle, cfg);
        IosurfaceMetalTensor in_t(1u, kHiddenDim, AneTensorDType::fp16);
        IosurfaceMetalTensor out_h(1u, kHiddenDim, AneTensorDType::fp16);
        IosurfaceMetalTensor out_l(1u, kVocabDim, AneTensorDType::fp16);
        std::vector<float> host_in(kHiddenDim, 0.25f);
        in_t.cpu_write_guard().write_row_from_f32(0u, host_in);
        const auto res = preserved_drafter.draft_step(in_t, 12u, 4u, &out_h, &out_l, 0u);
        require_true(res.executed, "Preserved .mlmodelc failed synchronous prediction");

        std::vector<float> ref_h(kHiddenDim), ref_l(kVocabDim), got_l(kVocabDim);
        spec1.evaluate_reference_f32(host_in, 12u, 4u, ref_h, ref_l);
        out_l.cpu_read_guard().read_row_as_f32(0u, got_l);
        for (uint32_t v = 0; v < kVocabDim; ++v) {
            require_true(std::fabs(got_l[v] - ref_l[v]) <= 5e-3f,
                         "Preserved .mlmodelc output did not match spec1 after failed replacements");
        }
    }

    // Now atomically replace live_bundle with spec2 and verify spec2 is active.
    (void)compile_coreml_model(model2_path, live_bundle);
    {
        CoreMlAneDrafter replaced_drafter(live_bundle, cfg);
        IosurfaceMetalTensor in_t(1u, kHiddenDim, AneTensorDType::fp16);
        IosurfaceMetalTensor out_h(1u, kHiddenDim, AneTensorDType::fp16);
        IosurfaceMetalTensor out_l(1u, kVocabDim, AneTensorDType::fp16);
        std::vector<float> host_in(kHiddenDim, 0.25f);
        in_t.cpu_write_guard().write_row_from_f32(0u, host_in);
        const auto res = replaced_drafter.draft_step(in_t, 12u, 4u, &out_h, &out_l, 0u);
        require_true(res.executed, "Replaced .mlmodelc failed synchronous prediction");

        std::vector<float> ref_h(kHiddenDim), ref_l(kVocabDim), got_l(kVocabDim);
        spec2.evaluate_reference_f32(host_in, 12u, 4u, ref_h, ref_l);
        out_l.cpu_read_guard().read_row_as_f32(0u, got_l);
        for (uint32_t v = 0; v < kVocabDim; ++v) {
            require_true(std::fabs(got_l[v] - ref_l[v]) <= 5e-3f,
                         "Staged replacement .mlmodelc output did not match spec2");
        }
    }

    // 5. predict_async lifetime safety: destroy and move-assign drafter AND destroy/move output tensors while pending.
    {
        std::vector<std::future<AnePredictResult>> pending_destroyed;
        for (uint32_t i = 0; i < 8u; ++i) {
            CoreMlAneDrafter ephemeral_drafter(model1_path, cfg);
            IosurfaceMetalTensor ephemeral_in(1u, kHiddenDim, AneTensorDType::fp16);
            IosurfaceMetalTensor ephemeral_h(1u, kHiddenDim, AneTensorDType::fp16);
            IosurfaceMetalTensor ephemeral_l(1u, kVocabDim, AneTensorDType::fp16);
            pending_destroyed.push_back(ephemeral_drafter.predict_async(
                AneDrafterPhase::draft, ephemeral_in, 100u + i, i, &ephemeral_h, &ephemeral_l, 0u));
            // ephemeral_drafter (owning temp .mlmodelc!) and all three tensors are destroyed here before awaiting!
        }
        for (auto& fut : pending_destroyed) {
            const auto res = fut.get();
            require_true(res.executed && res.rows_processed == 1u,
                         "predict_async failed when drafter and tensors were destroyed before completion");
        }
    }
    {
        CoreMlAneDrafter active_drafter(live_bundle, cfg);
        std::vector<float> host_in(kHiddenDim, -0.375f);
        IosurfaceMetalTensor orig_in(1u, kHiddenDim, AneTensorDType::fp16);
        IosurfaceMetalTensor orig_h(1u, kHiddenDim, AneTensorDType::fp16);
        IosurfaceMetalTensor orig_l(1u, kVocabDim, AneTensorDType::fp16);
        orig_in.cpu_write_guard().write_row_from_f32(0u, host_in);

        auto fut = active_drafter.predict_async(
            AneDrafterPhase::draft, orig_in, 42u, 9u, &orig_h, &orig_l, 0u);
        // Immediately move-assign a different drafter over active_drafter AND move output tensors!
        active_drafter = CoreMlAneDrafter(model1_path, cfg);
        IosurfaceMetalTensor moved_in = std::move(orig_in);
        IosurfaceMetalTensor moved_h = std::move(orig_h);
        IosurfaceMetalTensor moved_l = std::move(orig_l);
        (void)moved_in;

        const auto res = fut.get();
        require_true(res.executed, "predict_async failed across drafter move-assignment and tensor move");

        std::vector<float> ref_h(kHiddenDim), ref_l(kVocabDim), got_h(kHiddenDim), got_l(kVocabDim);
        spec2.evaluate_reference_f32(host_in, 42u, 9u, ref_h, ref_l);
        moved_h.cpu_read_guard().read_row_as_f32(0u, got_h);
        moved_l.cpu_read_guard().read_row_as_f32(0u, got_l);
        for (uint32_t i = 0; i < kHiddenDim; ++i) {
            require_true(std::fabs(got_h[i] - ref_h[i]) <= 5e-3f,
                         "Moved hidden output tensor did not receive exact async prediction");
        }
        for (uint32_t v = 0; v < kVocabDim; ++v) {
            require_true(std::fabs(got_l[v] - ref_l[v]) <= 5e-3f,
                         "Moved logits output tensor did not receive exact async prediction");
        }
    }
}

struct Test5Metrics {
    double mil_ane_cost_fraction = 0.0;
    uint32_t mil_total_ops = 0;
    uint32_t mil_ane_ops = 0;
    uint32_t mil_heavy_cpu_fallbacks = 0;
    float max_abs_rmsnorm_normal = 0.0f;
    float max_abs_rmsnorm_huge_1000 = 0.0f;
    float naive_rmsnorm_huge_1000_err = 0.0f;
    double mil_predict_ms = 0.0;
};

Test5Metrics run_test5_milspec_residency_and_overflow_safe_rmsnorm() {
    Test5Metrics metrics{};

    // 1. BF16 -> clamped FP16 conversion & NaN/Inf rejection checks.
    auto f32_to_bf16_bits = [](float value) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint32_t lsb = (bits >> 16u) & 1u;
        bits += 0x7fffu + lsb;
        return static_cast<uint16_t>(bits >> 16u);
    };

    const uint16_t clamped_pos = bf16_to_clamped_fp16_bits(f32_to_bf16_bits(120000.0f), "test_clamp_pos");
    const uint16_t clamped_neg = bf16_to_clamped_fp16_bits(f32_to_bf16_bits(-120000.0f), "test_clamp_neg");
    require_true(fp16_bits_to_fp32(clamped_pos) == 65504.0f &&
                     fp16_bits_to_fp32(clamped_neg) == -65504.0f,
                 "bf16_to_clamped_fp16_bits failed to clamp out-of-range finite BF16 to +-65504");

    for (uint16_t nonfinite_bf16 : {uint16_t(0x7fc0u), uint16_t(0x7f80u), uint16_t(0xff80u)}) {
        bool rejected = false;
        try {
            (void)bf16_to_clamped_fp16_bits(nonfinite_bf16, "test_nonfinite");
        } catch (const FormatError&) {
            rejected = true;
        }
        require_true(rejected, "bf16_to_clamped_fp16_bits failed to reject NaN/Inf BF16 weight");
    }

    // 2. Programmatic MILSpec.Program + in-memory MLModelAsset + MLComputePlan residency gate.
    constexpr uint32_t kChannels = 256u;
    constexpr uint32_t kSeq = 32u;
    constexpr float kEps = 1e-6f;

    std::vector<float> conv_identity(size_t(kChannels) * kChannels, 0.0f);
    std::vector<float> gamma(kChannels, 1.0f);
    for (uint32_t c = 0; c < kChannels; ++c) {
        conv_identity[size_t(c) * kChannels + c] = 1.0f;
        gamma[c] = 0.875f + 0.25f * static_cast<float>(c % 5u) * 0.25f;
    }

    const auto safe_bundle = build_ane_conv_rmsnorm_mil_program(
        kChannels, kChannels, kSeq, kEps, conv_identity, gamma, /*overflow_safe_rmsnorm=*/true);

    const auto mem_report = inspect_ane_residency_in_memory(
        safe_bundle.mlmodel_spec, safe_bundle.weight_blob, AneComputeUnits::cpu_and_ane);
    enforce_ane_residency_gate(mem_report, "MILSpec 1x1 conv + max-scaled RMSNorm", 0.95);

    AneDrafterConfig ane_cfg{};
    ane_cfg.mode = AneOffloadMode::full;
    ane_cfg.compute_units = AneComputeUnits::cpu_and_ane;
    ane_cfg.allow_low_precision_gpu = false;
    ane_cfg.allow_cpu_fallback = false;

    CoreMlAneDrafter mil_drafter(safe_bundle.mlmodel_spec, safe_bundle.weight_blob, ane_cfg);
    const auto drafter_report = mil_drafter.inspect_residency();
    enforce_ane_residency_gate(drafter_report, "CoreMlAneDrafter in-memory MILSpec", 0.95);

    metrics.mil_ane_cost_fraction = drafter_report.ane_cost_fraction;
    metrics.mil_total_ops = drafter_report.total_ops;
    metrics.mil_ane_ops = drafter_report.ane_ops;
    metrics.mil_heavy_cpu_fallbacks = drafter_report.heavy_cpu_fallback_ops;

    require_true(drafter_report.neural_engine_available &&
                     drafter_report.heavy_cpu_fallback_ops == 0u &&
                     drafter_report.ane_cost_fraction >= 0.95,
                 "In-memory MILSpec.Program failed MLComputePlan ANE residency verification");

    // 3. Overflow-safe max-scaled FP16 RMSNorm at |x| = 1000.0f..8000.0f (where naive FP16 x^2 overflows 65504!).
    const std::array<uint32_t, 4> shape_nchw{1u, kChannels, 1u, kSeq};
    IosurfaceMetalTensor x_surf(shape_nchw, AneTensorDType::fp16);
    IosurfaceMetalTensor y_surf(shape_nchw, AneTensorDType::fp16);

    std::vector<std::vector<float>> x_col_f32(kSeq, std::vector<float>(kChannels, 0.0f));
    {
        auto wguard = x_surf.cpu_write_guard();
        for (uint32_t c = 0; c < kChannels; ++c) {
            auto* row_ptr = static_cast<uint16_t*>(wguard.row_ptr(c));
            for (uint32_t s = 0; s < kSeq; ++s) {
                const float sign = ((c + s) % 2u == 0u) ? 1.0f : -1.0f;
                const float pattern = 0.5f + 0.5f * static_cast<float>((c * 7u + s * 3u) % 9u) / 8.0f;
                // Columns 0..15: normal activations; columns 16..31: huge activations (1000..4000) exceeding sqrt(65504)=255.9.
                const float scale = (s < 16u) ? 1.5f : (1000.0f * static_cast<float>(1u + (s % 4u)));
                const uint16_t bits = fp32_to_clamped_fp16_bits(sign * pattern * scale);
                row_ptr[s] = bits;
                x_col_f32[s][c] = fp16_bits_to_fp32(bits);
            }
        }
    }

    const std::array<AneNamedTensorBinding, 1> in_bind{{{"x", &x_surf}}};
    const std::array<AneNamedMutableTensorBinding, 1> out_bind{{{"y", &y_surf}}};
    const auto pred = mil_drafter.predict_tensors(AneDrafterPhase::draft, in_bind, out_bind, kSeq);
    require_true(pred.executed && !pred.used_cpu_fallback && pred.used_zero_copy_input,
                 "MILSpec max-scaled RMSNorm ANE prediction failed");
    metrics.mil_predict_ms = pred.ane_predict_ms;

    {
        auto rguard = y_surf.cpu_read_guard();
        for (uint32_t s = 0; s < kSeq; ++s) {
            double sum_sq = 0.0;
            for (uint32_t c = 0; c < kChannels; ++c) {
                const double v = static_cast<double>(x_col_f32[s][c]);
                sum_sq += v * v;
            }
            const float inv_rms = static_cast<float>(
                1.0 / std::sqrt(sum_sq / static_cast<double>(kChannels) + static_cast<double>(kEps)));
            for (uint32_t c = 0; c < kChannels; ++c) {
                const auto* row_ptr = static_cast<const uint16_t*>(rguard.row_ptr(c));
                const float got = fp16_bits_to_fp32(row_ptr[s]);
                require_true(std::isfinite(got),
                             "Max-scaled FP16 RMSNorm produced non-finite output at col=" + std::to_string(s));
                const float expected = x_col_f32[s][c] * inv_rms * gamma[c];
                const float err = std::fabs(got - expected);
                if (s < 16u) {
                    metrics.max_abs_rmsnorm_normal = std::max(metrics.max_abs_rmsnorm_normal, err);
                } else {
                    metrics.max_abs_rmsnorm_huge_1000 = std::max(metrics.max_abs_rmsnorm_huge_1000, err);
                }
            }
        }
    }
    require_true(metrics.max_abs_rmsnorm_normal <= 5e-3f,
                 "Normal-range MILSpec RMSNorm error exceeded 5e-3: " +
                     std::to_string(metrics.max_abs_rmsnorm_normal));
    require_true(metrics.max_abs_rmsnorm_huge_1000 <= 5e-3f,
                 "Overflow-range (|x|>=1000) max-scaled FP16 RMSNorm error exceeded 5e-3: " +
                     std::to_string(metrics.max_abs_rmsnorm_huge_1000));

    // Also verify max-scaled FP16 RMSNorm under CPUOnly execution (where strict IEEE binary16 1000^2 = +Inf without ANEC fusion!).
    {
        const float raw_fp16_sq = fp16_bits_to_fp32(fp32_to_fp16_bits(1000.0f * 1000.0f));
        require_true(std::isinf(raw_fp16_sq), "IEEE binary16 1000^2 must overflow 65504 to +Inf");

        AneDrafterConfig cpu_only_cfg = ane_cfg;
        cpu_only_cfg.compute_units = AneComputeUnits::cpu_only;
        cpu_only_cfg.allow_cpu_fallback = true;
        CoreMlAneDrafter cpu_safe_drafter(safe_bundle.mlmodel_spec, safe_bundle.weight_blob, cpu_only_cfg);
        IosurfaceMetalTensor y_cpu_safe(shape_nchw, AneTensorDType::fp16);
        const std::array<AneNamedMutableTensorBinding, 1> cpu_out{{{"y", &y_cpu_safe}}};
        const auto cpu_pred = cpu_safe_drafter.predict_tensors(AneDrafterPhase::draft, in_bind, cpu_out, kSeq);
        require_true(cpu_pred.executed, "CPUOnly max-scaled FP16 RMSNorm prediction failed");

        double sum_sq16 = 0.0;
        for (uint32_t c = 0; c < kChannels; ++c) {
            const double v = static_cast<double>(x_col_f32[16][c]);
            sum_sq16 += v * v;
        }
        const float inv_rms16 = static_cast<float>(
            1.0 / std::sqrt(sum_sq16 / static_cast<double>(kChannels) + static_cast<double>(kEps)));
        auto rguard = y_cpu_safe.cpu_read_guard();
        float max_cpu_safe_err = 0.0f;
        for (uint32_t c = 0; c < kChannels; ++c) {
            const float got = fp16_bits_to_fp32(static_cast<const uint16_t*>(rguard.row_ptr(c))[16]);
            require_true(std::isfinite(got), "CPUOnly max-scaled FP16 RMSNorm overflowed at |x|=1000");
            const float expected = x_col_f32[16][c] * inv_rms16 * gamma[c];
            max_cpu_safe_err = std::max(max_cpu_safe_err, std::fabs(got - expected));
        }
        require_true(max_cpu_safe_err <= 5e-3f,
                     "CPUOnly max-scaled FP16 RMSNorm error exceeded 5e-3 at |x|=1000: " +
                         std::to_string(max_cpu_safe_err));
    }

    // 4. Residency gate refusal diagnostics when hardware availability, heavy CPU fallback, or cost floor fails.
    auto expect_gate_refusal = [](const AneResidencyReport& bad_rep, const char* why) {
        bool refused = false;
        try {
            enforce_ane_residency_gate(bad_rep, "synthetic_gate_check", 0.90);
        } catch (const FormatError&) {
            refused = true;
        }
        require_true(refused, std::string("enforce_ane_residency_gate failed to refuse ") + why);
    };
    {
        AneResidencyReport no_ane = drafter_report;
        no_ane.neural_engine_available = false;
        expect_gate_refusal(no_ane, "unavailable ANE");

        AneResidencyReport heavy_cpu = drafter_report;
        heavy_cpu.heavy_cpu_fallback_ops = 1u;
        expect_gate_refusal(heavy_cpu, "heavy CPU fallback op");

        AneResidencyReport low_cost = drafter_report;
        low_cost.ane_cost_fraction = 0.85;
        expect_gate_refusal(low_cost, "ANE cost fraction below 0.90 floor");
    }

    return metrics;
}

struct Test6Metrics {
    bool metal_graph_zero_copy_verified = false;
    double prime32_residency = 0.0;
    double prime512_residency = 0.0;
    double full_s8_residency = 0.0;
    uint32_t prime32_ops = 0;
    uint32_t full_s8_ops = 0;
    double prime_n512_ms = 0.0;
    double prime_n32_stage_draft_ms = 0.0;
    double full_draft_block_ms = 0.0;
    double prime_n512_warm_ms = 0.0;
    double prime_n32_warm_ms = 0.0;
    double full_draft_warm_ms = 0.0;
    double cache_reload_ms = 0.0;
    float kv_cache_prime_vs_off_max_abs = 0.0f;
    float kv_cache_full_vs_off_max_abs = 0.0f;
    uint32_t greedy_prime_exact_matches = 0;
    uint32_t greedy_full_exact_matches = 0;
    uint32_t gathered_prime_exact_matches = 0;
    uint32_t gathered_full_exact_matches = 0;
};

void write_synthetic_qwen4_dflash2_checkpoint(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    const char* config_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "is_causal": true,
  "attention_bias": false,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "intermediate_size": 6144,
  "num_hidden_layers": 5,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "sliding_window": 2048,
  "vocab_size": 248320,
  "rms_norm_eps": 1e-6,
  "rope_parameters": { "rope_theta": 1000000.0 },
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "selector_rank": 256,
    "selector_top_k": 16,
    "mask_token_id": 248044,
    "target_layer_ids": [19, 23, 27, 31, 35]
  }
})";
    {
        std::ofstream cfg_out(dir / "config.json", std::ios::binary);
        cfg_out.write(config_json, static_cast<std::streamsize>(std::strlen(config_json)));
        require_true(bool(cfg_out), "Failed to write synthetic Qwen4 DFlash2 config.json");
    }

    struct TensorDef {
        std::string name;
        std::vector<uint64_t> shape;
        uint64_t elems = 0;
        uint64_t byte_begin = 0;
        uint64_t byte_end = 0;
        float scale = 0.0f;
        int kind = 0; // 0 = matrix, 1 = unit norm, 2 = conv base_kernel, 3 = codebook
    };

    constexpr uint64_t H = 2048;
    constexpr uint64_t Inter = 6144;
    constexpr uint64_t TapsH = 5 * H;
    constexpr uint64_t QWidth = 16 * 128;
    constexpr uint64_t KVWidth = 2 * 128;
    constexpr uint64_t ConvW = 4 * (H / 16);
    constexpr uint64_t SelRank = 256;
    constexpr uint64_t Vocab = 248320;

    std::vector<TensorDef> defs;
    uint64_t cursor = 0;
    auto add_tensor = [&](std::string name, std::initializer_list<uint64_t> shape, float scale, int kind) {
        TensorDef d;
        d.name = std::move(name);
        d.shape.assign(shape.begin(), shape.end());
        d.elems = 1;
        for (uint64_t s : d.shape) d.elems *= s;
        d.byte_begin = cursor;
        d.byte_end = cursor + d.elems * sizeof(uint16_t);
        d.scale = scale;
        d.kind = kind;
        cursor = d.byte_end;
        defs.push_back(std::move(d));
    };

    add_tensor("fc.weight", {H, TapsH}, 0.012f, 0);
    add_tensor("hidden_norm.weight", {H}, 1.0f, 1);
    add_tensor("norm.weight", {H}, 1.0f, 1);
    add_tensor("candidate_selector.hidden_projection.weight", {SelRank, H}, 0.025f, 0);
    add_tensor("candidate_selector.predecessor_codebook", {Vocab, SelRank}, 0.05f, 3);
    add_tensor("candidate_selector.successor_codebook", {Vocab, SelRank}, 0.05f, 3);

    for (uint32_t l = 0; l < 5u; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_tensor(p + "input_layernorm.weight", {H}, 1.0f, 1);
        add_tensor(p + "attention_conv.base_kernel", {2, 2, H}, 0.15f, 2);
        add_tensor(p + "attention_conv.kernel_projection.weight", {ConvW, H}, 0.015f, 0);
        add_tensor(p + "self_attn.q_proj.weight", {QWidth, H}, 0.020f, 0);
        add_tensor(p + "self_attn.k_proj.weight", {KVWidth, H}, 0.020f, 0);
        add_tensor(p + "self_attn.v_proj.weight", {KVWidth, H}, 0.020f, 0);
        add_tensor(p + "self_attn.q_norm.weight", {128}, 1.0f, 1);
        add_tensor(p + "self_attn.k_norm.weight", {128}, 1.0f, 1);
        add_tensor(p + "self_attn.o_proj.weight", {H, QWidth}, 0.018f, 0);
        add_tensor(p + "post_attention_layernorm.weight", {H}, 1.0f, 1);
        add_tensor(p + "mlp_conv.base_kernel", {2, 2, H}, 0.15f, 2);
        add_tensor(p + "mlp_conv.kernel_projection.weight", {ConvW, H}, 0.015f, 0);
        add_tensor(p + "mlp.gate_proj.weight", {Inter, H}, 0.016f, 0);
        add_tensor(p + "mlp.up_proj.weight", {Inter, H}, 0.016f, 0);
        add_tensor(p + "mlp.down_proj.weight", {H, Inter}, 0.012f, 0);
    }

    std::ostringstream hdr;
    hdr << '{';
    for (size_t i = 0; i < defs.size(); ++i) {
        if (i > 0) hdr << ',';
        const auto& d = defs[i];
        hdr << '"' << d.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < d.shape.size(); ++j) {
            if (j > 0) hdr << ',';
            hdr << d.shape[j];
        }
        hdr << "],\"data_offsets\":[" << d.byte_begin << ',' << d.byte_end << "]}";
    }
    hdr << '}';
    std::string header_str = hdr.str();
    while ((header_str.size() % 8u) != 0u) header_str.push_back(' ');

    auto f32_to_bf16_fast = [](float v) noexcept -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        bits += 0x7fffu + ((bits >> 16u) & 1u);
        return static_cast<uint16_t>(bits >> 16u);
    };

    // Precompute a 65,536-entry BF16 lookup table of deterministic Zero-Mean values in [-1, 1] for fast generation.
    std::array<float, 65536> lut{};
    SplitMix64Rng lut_rng(0x517cc1b727220a95ULL, 7ULL);
    for (size_t i = 0; i < lut.size(); ++i) {
        const double u = static_cast<double>(lut_rng.next_grid_u53()) /
                         static_cast<double>(kAneCdf53GridSize);
        lut[i] = static_cast<float>(u * 2.0 - 1.0);
    }

    std::ofstream st_out(dir / "model.safetensors", std::ios::binary);
    const uint64_t header_len = header_str.size();
    st_out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    st_out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));

    std::vector<uint16_t> chunk_buf(1u << 20);
    for (size_t ti = 0; ti < defs.size(); ++ti) {
        const auto& d = defs[ti];
        const uint64_t salt = (ti + 1ULL) * 1315423911ULL;
        uint64_t written = 0;
        while (written < d.elems) {
            const uint64_t n = std::min<uint64_t>(chunk_buf.size(), d.elems - written);
            if (d.kind == 1) {
                for (uint64_t k = 0; k < n; ++k) {
                    const uint64_t idx = written + k;
                    chunk_buf[k] = f32_to_bf16_fast(0.95f + 0.10f * lut[(idx * 17ULL + salt) & 65535ULL]);
                }
            } else if (d.kind == 2) {
                for (uint64_t k = 0; k < n; ++k) {
                    const uint64_t idx = written + k;
                    const uint64_t slot = idx / H; // 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
                    const float diag = (slot == 0u || slot == 3u) ? 0.85f : 0.05f;
                    chunk_buf[k] = f32_to_bf16_fast(diag + d.scale * lut[(idx * 31ULL + salt) & 65535ULL]);
                }
            } else {
                const float s = d.scale;
                for (uint64_t k = 0; k < n; ++k) {
                    const uint64_t idx = written + k;
                    // Mix stride primes so rows and columns are linearly independent without slow PRNG per element.
                    const uint64_t h = (idx * 2654435761ULL) ^ ((idx >> 11u) * 2246822519ULL) ^ salt;
                    chunk_buf[k] = f32_to_bf16_fast(s * lut[h & 65535ULL]);
                }
            }
            st_out.write(reinterpret_cast<const char*>(chunk_buf.data()),
                         static_cast<std::streamsize>(n * sizeof(uint16_t)));
            written += n;
        }
    }
    st_out.flush();
    require_true(bool(st_out), "Failed to write synthetic Qwen4 DFlash2 model.safetensors");
}

Test6Metrics run_test6_metal_graph_zero_copy_and_live_dflash2_ane(
    const std::filesystem::path& metallib_path) {
    Test6Metrics metrics{};
    require_true(std::filesystem::exists(metallib_path),
                 "Missing tokspur-owned.metallib at " + metallib_path.string());

    // --- 6A. MetalGraph::import_iosurface_buffer zero-copy aliasing, budget accounting & keepalive retention ---
    {
        MetalGraph gpu(metallib_path, 64ull << 20);
        gpu.prepare_dflash2();
        require_true(gpu.bridged_device() != nullptr, "MetalGraph::bridged_device() returned null");

        const uint64_t baseline_bytes = gpu.memory().live_bytes;
        const uint64_t baseline_allocs = gpu.memory().allocations;

        void* raw_iosurface_base = nullptr;
        std::weak_ptr<void> weak_keepalive;
        GpuView imported_f32{};
        constexpr uint32_t kSurfRows = 4u;
        constexpr uint32_t kSurfCols = 64u;
        const uint64_t logical_bytes = uint64_t(kSurfRows) * kSurfCols * sizeof(float);

        {
            IosurfaceMetalTensor ephemeral_surf(
                gpu.bridged_device(), kSurfRows, kSurfCols, AneTensorDType::fp32);
            require_true(ephemeral_surf.is_unified_zero_copy(),
                         "IosurfaceMetalTensor on MetalGraph::bridged_device() must be zero-copy");
            raw_iosurface_base = ephemeral_surf.base_address();
            auto token = ephemeral_surf.keepalive_token();
            weak_keepalive = token;
            {
                auto wg = ephemeral_surf.cpu_write_guard();
                for (uint32_t r = 0; r < kSurfRows; ++r) {
                    for (uint32_t c = 0; c < kSurfCols; ++c) {
                        wg.write_f32(r, c, static_cast<float>(r * 100u + c) + 0.5f);
                    }
                }
            }
            imported_f32 = gpu.import_iosurface_buffer(
                ephemeral_surf.bridged_metal_buffer(), logical_bytes, "test.iosurface_f32", std::move(token));
            // ephemeral_surf goes out of scope here; MetalGraph's Allocation must keep the IOSurface alive!
        }

        require_true(!weak_keepalive.expired(),
                     "MetalGraph::import_iosurface_buffer failed to retain keepalive token");
        require_true(gpu.memory().live_bytes >= baseline_bytes + logical_bytes &&
                         gpu.memory().allocations == baseline_allocs + 1u,
                     "MetalGraph::import_iosurface_buffer did not charge memory ledger");
        require_true(static_cast<const void*>(gpu.host_floats(imported_f32)) == raw_iosurface_base,
                     "MetalGraph::import_iosurface_buffer copied bytes instead of aliasing IOSurface base address");

        // Test dflash2_pack_taps_nchw_f16 Metal compute kernel writing directly into an imported FP16 IOSurface!
        constexpr uint32_t kPackRows = 5u;
        constexpr uint32_t kPackCh = 64u;
        constexpr uint32_t kBucketN = 32u;
        IosurfaceMetalTensor nchw_surf(
            gpu.bridged_device(), std::array<uint32_t, 4>{1u, kPackCh, 1u, kBucketN}, AneTensorDType::fp16);
        const GpuView nchw_view = gpu.import_iosurface_buffer(
            nchw_surf.bridged_metal_buffer(),
            uint64_t(kPackCh) * kBucketN * sizeof(uint16_t),
            "test.nchw_f16",
            nchw_surf.keepalive_token());

        // Pre-poison nchw_surf with non-zero values so we verify tail columns [kPackRows..kBucketN) are zeroed!
        {
            auto wg = nchw_surf.cpu_write_guard();
            for (uint32_t c = 0; c < kPackCh; ++c) {
                auto* ptr = static_cast<uint16_t*>(wg.row_ptr(c));
                std::fill_n(ptr, kBucketN, fp32_to_fp16_bits(99.0f));
            }
        }

        std::vector<float> taps_in(size_t(kPackRows) * kPackCh);
        for (uint32_t r = 0; r < kPackRows; ++r) {
            for (uint32_t c = 0; c < kPackCh; ++c) {
                taps_in[size_t(r) * kPackCh + c] = static_cast<float>(r * 10u + c) * 0.25f - 4.0f;
            }
        }
        const GpuView taps_gpu = gpu.upload(std::as_bytes(std::span(taps_in)), "test.pack_taps_in", false);
        gpu.begin();
        gpu.set_dflash2_scope(true);
        gpu.dflash2_pack_taps_nchw_f16(
            taps_gpu, nchw_view, kPackRows, kPackCh, kBucketN, uint64_t(kPackCh) * sizeof(float), /*bf16_input=*/false);
        (void)gpu.submit();
        gpu.set_dflash2_scope(false);

        {
            auto rg = nchw_surf.cpu_read_guard();
            for (uint32_t c = 0; c < kPackCh; ++c) {
                const auto* ptr = static_cast<const uint16_t*>(rg.row_ptr(c));
                for (uint32_t n = 0; n < kBucketN; ++n) {
                    const uint16_t expected_bits =
                        (n < kPackRows) ? fp32_to_fp16_bits(taps_in[size_t(n) * kPackCh + c]) : uint16_t(0u);
                    require_true(ptr[n] == expected_bits,
                                 "dflash2_pack_taps_nchw_f16 zero-copy IOSurface output mismatch");
                }
            }
        }

        // Verify refusal of null or invalid import requests.
        bool refused_null = false;
        try {
            (void)gpu.import_iosurface_buffer(nullptr, 64u, "bad.null", {});
        } catch (const std::exception&) {
            refused_null = true;
        }
        require_true(refused_null, "import_iosurface_buffer must reject null MTLBuffer");

        gpu.release(taps_gpu);
        gpu.release(nchw_view);
        gpu.release(imported_f32);
        require_true(weak_keepalive.expired(),
                     "MetalGraph::release(view) did not release IOSurface keepalive token");
        require_true(gpu.memory().live_bytes == baseline_bytes,
                     "MetalGraph::import_iosurface_buffer leaked budget bytes after release");
        metrics.metal_graph_zero_copy_verified = true;
    }

    // --- 6B. Live DFlash2Drafter (off vs prime-only vs full) on M5 Max ANE with Qwen4 production geometry ---
    MetalGraph gpu(metallib_path, 7168ull << 20);
    gpu.prepare_dflash2();

    ScopedTempDir ckpt_dir("tokspur_qwen4_dflash2_ane_test");
    write_synthetic_qwen4_dflash2_checkpoint(ckpt_dir.path);

    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kVocab = 248320u;
    constexpr uint32_t kTapWidth = 5u * kHidden; // 10,240

    // Build borrowed Q8_0 output.weight [248320, 2048] with distinct, well-separated logit signatures on the first 64 tokens
    // so greedy & top-16 candidate selection are sharp and deterministic across BF16/Q8_0/FP16 arithmetic.
    GpuView borrowed_out{};
    {
        const auto out_layout = lanes::row_layout(8, kHidden);
        std::vector<std::byte> packed_out(uint64_t(kVocab) * out_layout.row_bytes, std::byte{0});
        std::vector<std::byte> raw_row(out_layout.row_bytes, std::byte{0});
        const uint16_t small_scale = fp32_to_fp16_bits(0.002f);
        const uint16_t sharp_scale = fp32_to_fp16_bits(0.015f);
        for (uint32_t b = 0; b < kHidden / 32u; ++b) {
            std::memcpy(raw_row.data() + b * 34u, &small_scale, sizeof(uint16_t));
        }
        // Fast template copy for background vocabulary rows, then populate rich deterministic rows for active tokens.
        std::vector<std::byte> zero_packed_row(out_layout.row_bytes);
        lanes::pack_rows(out_layout, raw_row, zero_packed_row);
        for (uint32_t v = 0; v < kVocab; ++v) {
            std::memcpy(packed_out.data() + uint64_t(v) * out_layout.row_bytes,
                        zero_packed_row.data(),
                        out_layout.row_bytes);
        }
        auto populate_vocab_row = [&](uint32_t v, uint16_t scale_bits) {
            for (uint32_t b = 0; b < kHidden / 32u; ++b) {
                std::memcpy(raw_row.data() + b * 34u, &scale_bits, sizeof(uint16_t));
                for (uint32_t j = 0; j < 32u; ++j) {
                    const uint32_t col = b * 32u + j;
                    const uint64_t h = (uint64_t(v + 1u) * 2654435761ULL) ^ (uint64_t(col + 7u) * 2246822519ULL);
                    const int8_t q = static_cast<int8_t>(static_cast<int>(h % 199ULL) - 99);
                    raw_row[b * 34u + 2u + j] = static_cast<std::byte>(q);
                }
            }
            lanes::pack_rows(out_layout,
                             raw_row,
                             std::span<std::byte>(packed_out.data() + uint64_t(v) * out_layout.row_bytes,
                                                  out_layout.row_bytes));
        };
        for (uint32_t v = 0; v < 512u; ++v) {
            populate_vocab_row(v, (v < 64u) ? sharp_scale : small_scale);
        }
        for (uint32_t v = 248044u; v <= 248076u; ++v) {
            populate_vocab_row(v, small_scale);
        }
        borrowed_out = gpu.upload(packed_out, "test.borrowed_output_q8", /*immutable=*/true);
        gpu.register_lane_matrix(borrowed_out, {8, kHidden, kVocab, 1});
    }

    const DFlash2Drafter::EmbedFn embed_fn = [](uint32_t token_id, std::span<float> dst) {
        for (size_t i = 0; i < dst.size(); ++i) {
            const uint64_t h = (uint64_t(token_id + 17u) * 11400714819323198485ULL) ^
                               (uint64_t(i + 3u) * 14029467366897019727ULL);
            const float val = (static_cast<float>((h >> 40u) & 2047ULL) / 1024.0f - 1.0f) * 0.5f;
            dst[i] = val;
        }
    };

    // Instantiate Metal reference (off, BF16 dense weights), ANE prime-only (BF16 draft body + ANE priming), ANE full,
    // and a pair of Q8_0 Metal lanes for fresh-lane 512-row partial checkpoint restoration and wrapped >2048 truncate checks.
    DFlash2Options opt_off{};
    opt_off.precision = DFlash2Precision::bf16;
    opt_off.defer_context = true;
    opt_off.bind_checkpoint_identity = true;
    opt_off.ane_mode = DFlash2AneMode::off;

    DFlash2Options opt_prime = opt_off;
    opt_prime.ane_mode = DFlash2AneMode::prime_only;

    DFlash2Options opt_full{};
    opt_full.precision = DFlash2Precision::q8_0;
    opt_full.defer_context = true;
    opt_full.bind_checkpoint_identity = true;
    opt_full.ane_mode = DFlash2AneMode::full;

    DFlash2Options q8_opt{};
    q8_opt.precision = DFlash2Precision::q8_0;
    q8_opt.defer_context = false;
    q8_opt.bind_checkpoint_identity = true;
    q8_opt.ane_mode = DFlash2AneMode::off;

    DFlash2Options q8_dst_opt = q8_opt;
    q8_dst_opt.bind_checkpoint_identity = false;

    DFlash2Drafter drafter_off(gpu, ckpt_dir.path, borrowed_out, 512u, embed_fn, opt_off);
    DFlash2Drafter drafter_prime(gpu, ckpt_dir.path, borrowed_out, 512u, embed_fn, opt_prime);
    DFlash2Drafter drafter_full(gpu, ckpt_dir.path, borrowed_out, 512u, embed_fn, opt_full);
    DFlash2Drafter q8_src(gpu, ckpt_dir.path, borrowed_out, 512u, embed_fn, q8_opt);
    DFlash2Drafter q8_dst(gpu, ckpt_dir.path, borrowed_out, 512u, embed_fn, q8_dst_opt);

    require_true(drafter_off.ane_mode() == DFlash2AneMode::off &&
                     drafter_off.ane_residency_fraction() == 0.0,
                 "DFlash2AneMode::off residency fraction must be 0.0");
    require_true(drafter_prime.ane_mode() == DFlash2AneMode::prime_only &&
                     drafter_prime.ane_residency_fraction() >= 0.90,
                 "DFlash2AneMode::prime_only residency fraction below 0.90");
    require_true(drafter_full.ane_mode() == DFlash2AneMode::full &&
                     drafter_full.ane_residency_fraction() >= 0.90,
                 "DFlash2AneMode::full residency fraction below 0.90");
    // Enforce wire priming budget contract (<= 32 MiB when known_token_capacity == 512).
    require_true(drafter_prime.priming_batch_bytes() <= (32ull << 20) &&
                     drafter_full.priming_batch_bytes() <= (32ull << 20),
                 "ANE priming_batch_bytes exceeded 32 MiB wire cap for 512-token capacity");

    // Inspect every compiled .mlmodelc bundle in <ckpt_dir>/.tokspur_ane_cache/ directly via public MLComputePlan!
    const auto cache_dir = ckpt_dir.path / ".tokspur_ane_cache";
    require_true(std::filesystem::is_directory(cache_dir),
                 "Expected .tokspur_ane_cache directory inside DFlash2 checkpoint directory");
    uint32_t inspected_bundles = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
        if (entry.path().extension() != ".mlmodelc") continue;
        const std::string fname = entry.path().filename().string();
        const auto rep = inspect_ane_residency(entry.path(), AneComputeUnits::cpu_and_ane);
        enforce_ane_residency_gate(rep, fname, 0.90);
        require_true(rep.neural_engine_available && rep.heavy_cpu_fallback_ops == 0u,
                     "Compiled DFlash2 bundle had CPU fallback ops: " + fname);
        if (fname.find("_prime-only_n32_") != std::string::npos) {
            metrics.prime32_residency = rep.ane_cost_fraction;
            metrics.prime32_ops = rep.total_ops;
            ++inspected_bundles;
        } else if (fname.find("_prime-only_n512_") != std::string::npos) {
            metrics.prime512_residency = rep.ane_cost_fraction;
            ++inspected_bundles;
        } else if (fname.find("_full_s8_") != std::string::npos) {
            metrics.full_s8_residency = rep.ane_cost_fraction;
            metrics.full_s8_ops = rep.total_ops;
            ++inspected_bundles;
        }
    }
    require_true(inspected_bundles == 3u,
                 "Expected 3 cached .mlmodelc bundles (prime_n32, prime_n512, full_s8), found " +
                     std::to_string(inspected_bundles));

    // Verify instant .mlmodelc cache hit reload + BF16 tap staging (DFlash2Precision::q8_0 + DFlash2TapDtype::bf16) in prime-only mode!
    {
        DFlash2Options opt_prime_bf16_taps{};
        opt_prime_bf16_taps.precision = DFlash2Precision::q8_0;
        opt_prime_bf16_taps.tap_dtype = DFlash2TapDtype::bf16;
        opt_prime_bf16_taps.defer_context = true;
        opt_prime_bf16_taps.bind_checkpoint_identity = false;
        opt_prime_bf16_taps.ane_mode = DFlash2AneMode::prime_only;
        const auto t0 = std::chrono::steady_clock::now();
        DFlash2Drafter cached_bf16_drafter(gpu, ckpt_dir.path, borrowed_out, 512u, embed_fn, opt_prime_bf16_taps);
        metrics.cache_reload_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // Exercise BF16 tap staging -> dflash2_pack_taps_nchw_f16_bf16in -> async ANE prime -> flush_context!
        std::vector<uint16_t> bf16_taps(4u * kTapWidth);
        for (size_t i = 0; i < bf16_taps.size(); ++i) {
            const float v = static_cast<float>(int((i * 7u + 3u) % 61u) - 30) * 0.125f;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            bf16_taps[i] = static_cast<uint16_t>(bits >> 16u);
        }
        const GpuView bf16_tap_gpu = gpu.upload(std::as_bytes(std::span(bf16_taps)), "test.bf16_taps", false);
        cached_bf16_drafter.stage_context_commit(bf16_tap_gpu, 4u, 0u);
        (void)cached_bf16_drafter.flush_context();
        require_true(cached_bf16_drafter.context_len() == 4u, "BF16 tap ANE prime-only flush failed");
        gpu.release(bf16_tap_gpu);
    }

    // 1. Prefill 40 context rows via commit_context (exercises the N = 512 ANE bucket on prime-only and full!).
    constexpr uint32_t kPrefillRows = 40u;
    std::vector<float> prefill_taps(size_t(kPrefillRows) * kTapWidth);
    SplitMix64Rng tap_rng(0x20261209ULL, 3ULL);
    for (size_t i = 0; i < prefill_taps.size(); ++i) {
        const double u = static_cast<double>(tap_rng.next_grid_u53()) /
                         static_cast<double>(kAneCdf53GridSize);
        prefill_taps[i] = static_cast<float>(u * 2.0 - 1.0) * 1.25f;
    }
    const GpuView prefill_taps_gpu = gpu.upload(std::as_bytes(std::span(prefill_taps)), "test.prefill40_taps", false);

    (void)drafter_off.commit_context(prefill_taps_gpu, kPrefillRows, 0u);
    {
        const auto t0 = std::chrono::steady_clock::now();
        (void)drafter_prime.commit_context(prefill_taps_gpu, kPrefillRows, 0u);
        metrics.prime_n512_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    (void)drafter_full.commit_context(prefill_taps_gpu, kPrefillRows, 0u);

    // 2. Stage 6 verify/decode tap rows via stage_context_commit (exercises async predict_tensors_async N = 32 overlap!),
    // including huge |tap| = 1000.0f values on row 2 to stress max-scaled FP16 RMSNorm inside DFlash2Drafter!
    constexpr uint32_t kStageRows = 6u;
    std::vector<float> stage_taps(size_t(kStageRows) * kTapWidth);
    for (uint32_t r = 0; r < kStageRows; ++r) {
        const float amp = (r == 2u) ? 1000.0f : 1.5f;
        for (uint32_t c = 0; c < kTapWidth; ++c) {
            const double u = static_cast<double>(tap_rng.next_grid_u53()) /
                             static_cast<double>(kAneCdf53GridSize);
            stage_taps[size_t(r) * kTapWidth + c] = static_cast<float>(u * 2.0 - 1.0) * amp;
        }
    }
    const GpuView stage_taps_gpu = gpu.upload(std::as_bytes(std::span(stage_taps)), "test.stage6_taps", false);

    drafter_off.stage_context_commit(stage_taps_gpu, kStageRows, kPrefillRows);
    drafter_prime.stage_context_commit(stage_taps_gpu, kStageRows, kPrefillRows);
    drafter_full.stage_context_commit(stage_taps_gpu, kStageRows, kPrefillRows);

    // Simulate host sampling / PLE gather window while ANE executes prime_n32 asynchronously in the background.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    // Compare materialised KV cache rings (46 rows across 5 layers) across off, prime-only, and full!
    {
        const uint64_t kv_bytes = drafter_off.ssd_cache_bytes(kPrefillRows + kStageRows);
        std::vector<std::byte> kv_off(kv_bytes), kv_prime(kv_bytes), kv_full(kv_bytes);
        require_true(drafter_off.read_ssd_cache_span(0u, kv_off), "drafter_off read_ssd_cache_span failed");
        require_true(drafter_prime.read_ssd_cache_span(0u, kv_prime), "drafter_prime read_ssd_cache_span failed");
        require_true(drafter_full.read_ssd_cache_span(0u, kv_full), "drafter_full read_ssd_cache_span failed");

        // On Qwen4 (kv_heads=2), both ring_k and ring_v are contiguous [2, window, 128] across Metal (BF16) and ANE full (FP16).
        // Compare all 5 layers of both key and value planes across all 3 modes!
        const size_t plane_elems = size_t(kPrefillRows + kStageRows) * 2u * 128u;
        const size_t total_kv_elems = kv_bytes / sizeof(uint16_t);
        const auto* off_bf16 = reinterpret_cast<const uint16_t*>(kv_off.data());
        const auto* prime_bf16 = reinterpret_cast<const uint16_t*>(kv_prime.data());
        const auto* full_fp16 = reinterpret_cast<const uint16_t*>(kv_full.data());
        float max_v_rel_prime = 0.0f, max_v_rel_full = 0.0f;
        for (size_t i = 0; i < total_kv_elems; ++i) {
            const bool is_value = ((i / plane_elems) & 1u) != 0u;
            const float f_off = bf16_bits_to_fp32(off_bf16[i]);
            const float f_prime = bf16_bits_to_fp32(prime_bf16[i]);
            const float f_full = fp16_bits_to_fp32(full_fp16[i]);
            require_true(std::isfinite(f_off) && std::isfinite(f_prime) && std::isfinite(f_full),
                         "Non-finite KV cache entry after |x|=1000 tap row");
            const float scale = std::max(1.0f, std::fabs(f_off));
            const float d_prime = std::fabs(f_prime - f_off) / scale;
            const float d_full = std::fabs(f_full - f_off) / scale;
            if (!is_value) {
                metrics.kv_cache_prime_vs_off_max_abs = std::max(metrics.kv_cache_prime_vs_off_max_abs, d_prime);
                metrics.kv_cache_full_vs_off_max_abs = std::max(metrics.kv_cache_full_vs_off_max_abs, d_full);
            } else {
                max_v_rel_prime = std::max(max_v_rel_prime, d_prime);
                max_v_rel_full = std::max(max_v_rel_full, d_full);
            }
        }
        require_true(metrics.kv_cache_prime_vs_off_max_abs <= 2.5e-2f &&
                         metrics.kv_cache_full_vs_off_max_abs <= 2.5e-2f &&
                         max_v_rel_prime <= 2.5e-2f &&
                         max_v_rel_full <= 2.5e-2f,
                     "ANE primed K+V cache diverged from Metal BF16 reference: k_prime=" +
                         std::to_string(metrics.kv_cache_prime_vs_off_max_abs) +
                         " k_full=" + std::to_string(metrics.kv_cache_full_vs_off_max_abs) +
                         " v_rel_prime=" + std::to_string(max_v_rel_prime) +
                         " v_rel_full=" + std::to_string(max_v_rel_full));
    }

    // 3. Re-stage 2 more decode rows so draft_block resolves a live staged ANE future directly inside draft_block()!
    constexpr uint32_t kStage2Rows = 2u;
    const uint32_t kBasePos = kPrefillRows + kStageRows + kStage2Rows; // 48
    drafter_off.stage_context_commit(stage_taps_gpu, kStage2Rows, kPrefillRows + kStageRows);
    drafter_prime.stage_context_commit(stage_taps_gpu, kStage2Rows, kPrefillRows + kStageRows);
    drafter_full.stage_context_commit(stage_taps_gpu, kStage2Rows, kPrefillRows + kStageRows);

    constexpr uint32_t kAnchorId = 11u;
    std::vector<float> anchor_emb(kHidden);
    embed_fn(kAnchorId, anchor_emb);

    SamplingPolicy greedy{};
    greedy.temperature = 0.0;
    greedy.top_k = 0;
    greedy.top_p = 1.0;
    greedy.min_p = 0.0;
    const SamplingRng rng0(0x123456789abcdef0ULL);

    const auto res_off =
        drafter_off.draft_block(7u, kBasePos, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
    const auto t_prime0 = std::chrono::steady_clock::now();
    const auto res_prime =
        drafter_prime.draft_block(7u, kBasePos, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
    metrics.prime_n32_stage_draft_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prime0).count();

    const auto t_full0 = std::chrono::steady_clock::now();
    const auto res_full =
        drafter_full.draft_block(7u, kBasePos, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
    metrics.full_draft_block_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_full0).count();

    require_true(res_off.count == 7u && res_prime.count == 7u && res_full.count == 7u,
                 "Expected 7 draft proposals in off, prime-only, and full modes");

    float max_conf_diff_prime = 0.0f;
    float max_conf_diff_full = 0.0f;
    for (uint32_t i = 0; i < 7u; ++i) {
        require_true(res_prime.proposals[i].selected < kVocab && res_full.proposals[i].selected < kVocab,
                     "Out-of-vocabulary draft proposal");
        require_true(std::isfinite(res_prime.confidences[i]) && std::isfinite(res_full.confidences[i]),
                     "Non-finite draft selector confidence");
        if (res_prime.proposals[i].selected == res_off.proposals[i].selected) ++metrics.greedy_prime_exact_matches;
        if (res_full.proposals[i].selected == res_off.proposals[i].selected) ++metrics.greedy_full_exact_matches;
        max_conf_diff_prime =
            std::max(max_conf_diff_prime, std::fabs(res_prime.confidences[i] - res_off.confidences[i]));
        max_conf_diff_full =
            std::max(max_conf_diff_full, std::fabs(res_full.confidences[i] - res_off.confidences[i]));
    }
    require_true(metrics.greedy_prime_exact_matches >= 6u && metrics.greedy_full_exact_matches >= 6u,
                 "Greedy 7-token proposal parity fell below 6/7 exact matches (prime=" +
                     std::to_string(metrics.greedy_prime_exact_matches) +
                     " full=" + std::to_string(metrics.greedy_full_exact_matches) + ")");
    require_true(max_conf_diff_prime <= 2.5e-2f && max_conf_diff_full <= 8.0e-2f,
                 "Selector confidence parity drifted beyond tolerance (prime=" +
                     std::to_string(max_conf_diff_prime) + " full=" + std::to_string(max_conf_diff_full) + ")");

    // 3B. #126 / #136 P0 regression: Qwen4 (kv_heads=2) partial checkpoint V-cache restore into poisoned fresh lanes
    // across off (BF16 & 512-row Q8_0), prime-only, and full ANE modes, plus state_identity_sha256 mode binding and
    // wrapped >2048 truncate() ring-cleanliness guard.
    {
        const auto check_exact_draft_parity = [&](const DFlash2DraftResult& got,
                                                  const DFlash2DraftResult& ref,
                                                  const char* label) {
            require_true(got.count == ref.count && got.count == 7u,
                         std::string(label) + ": draft count mismatch after partial checkpoint restore");
            for (uint32_t i = 0; i < 7u; ++i) {
                require_true(got.proposals[i].selected == ref.proposals[i].selected,
                             std::string(label) + ": greedy draft ID changed after partial checkpoint restore at pos " +
                                 std::to_string(i));
                require_true(got.confidences[i] == ref.confidences[i],
                             std::string(label) + ": greedy draft confidence changed after partial checkpoint restore");
            }
        };

        const uint64_t snap48_bytes = drafter_off.ssd_cache_bytes(kBasePos);
        std::vector<std::byte> snap48_off(snap48_bytes), snap48_prime(snap48_bytes), snap48_full(snap48_bytes);
        require_true(drafter_off.ring_window_clean() && drafter_off.read_ssd_cache_span(0u, snap48_off),
                     "drafter_off 48-row snapshot failed");
        require_true(drafter_prime.ring_window_clean() && drafter_prime.read_ssd_cache_span(0u, snap48_prime),
                     "drafter_prime 48-row snapshot failed");
        require_true(drafter_full.ring_window_clean() && drafter_full.read_ssd_cache_span(0u, snap48_full),
                     "drafter_full 48-row snapshot failed");

        const std::string& id_off_bf16 = drafter_off.state_identity_sha256();
        const std::string& id_prime_bf16 = drafter_prime.state_identity_sha256();
        const std::string& id_full_q8 = drafter_full.state_identity_sha256();
        const std::string& id_off_q8 = q8_src.state_identity_sha256();

        // Poison all 2,048 physical slots before restoring drafter_off, drafter_prime, and drafter_full across all 3 ANE modes,
        // verifying both byte-for-byte restored images and subsequent 7-token drafts at kBasePos = 48.
        std::vector<float> poison_taps(size_t(kPrefillRows) * kTapWidth);
        for (size_t i = 0; i < poison_taps.size(); ++i) {
            poison_taps[i] = float(int((i * 41u + 19u) % 89u) - 44) * 0.25f + 1.25f;
        }
        const GpuView poison_taps_gpu = gpu.upload(
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(poison_taps.data()),
                                       poison_taps.size() * sizeof(float)),
            "dflash2_test_poison_taps", true);
        const auto poison_all_slots = [&](DFlash2Drafter& d) {
            d.reset();
            for (uint32_t pos = 0u; pos < 2048u;) {
                const uint32_t step = std::min<uint32_t>(kPrefillRows, 2048u - pos);
                (void)d.commit_context(poison_taps_gpu, step, pos);
                pos += step;
            }
        };

        std::vector<std::byte> readback48(snap48_bytes);

        poison_all_slots(drafter_off);
        require_true(drafter_off.write_ssd_cache_span(0u, kBasePos, 0u, snap48_off) &&
                         drafter_off.read_ssd_cache_span(0u, readback48) && readback48 == snap48_off,
                     "drafter_off 48-row partial restore into 2048-slot poisoned ring failed");
        check_exact_draft_parity(
            drafter_off.draft_block(7u, kBasePos, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false),
            res_off, "Qwen4 off BF16 48-row restore");

        poison_all_slots(drafter_prime);
        require_true(drafter_prime.write_ssd_cache_span(0u, kBasePos, 0u, snap48_prime) &&
                         drafter_prime.read_ssd_cache_span(0u, readback48) && readback48 == snap48_prime,
                     "drafter_prime 48-row partial restore into 2048-slot poisoned ring failed");
        check_exact_draft_parity(
            drafter_prime.draft_block(7u, kBasePos, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false),
            res_prime, "Qwen4 prime-only 48-row restore");

        poison_all_slots(drafter_full);
        require_true(drafter_full.write_ssd_cache_span(0u, kBasePos, 0u, snap48_full) &&
                         drafter_full.read_ssd_cache_span(0u, readback48) && readback48 == snap48_full,
                     "drafter_full 48-row partial restore into 2048-slot poisoned ring failed");
        check_exact_draft_parity(
            drafter_full.draft_block(7u, kBasePos, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false),
            res_full, "Qwen4 full ANE 48-row restore");

        {
            // Exact #136 512-token Q8_0 partial restore into 2048-slot poisoned fresh lane + wrapped >2048 truncate guard.
            for (uint32_t pos = 0u; pos < 512u;) {
                const uint32_t step = std::min<uint32_t>(kPrefillRows, 512u - pos);
                (void)q8_src.commit_context(prefill_taps_gpu, step, pos);
                pos += step;
            }
            const auto ref512 =
                q8_src.draft_block(7u, 512u, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
            std::vector<std::byte> snap512(q8_src.ssd_cache_bytes(512u));
            require_true(q8_src.ring_window_clean() && q8_src.read_ssd_cache_span(0u, snap512),
                         "q8_src 512-row snapshot failed");

            poison_all_slots(q8_dst);
            std::vector<std::byte> readback512(snap512.size());
            require_true(q8_dst.write_ssd_cache_span(0u, 512u, 0u, snap512) &&
                             q8_dst.read_ssd_cache_span(0u, readback512) && readback512 == snap512,
                         "q8_dst 512-row partial restore into 2048-slot poisoned lane failed");
            const auto got512 =
                q8_dst.draft_block(7u, 512u, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
            check_exact_draft_parity(got512, ref512, "Qwen4 off Q8_0 512-row restore");

            // Unwrapped truncate (512 -> 300) keeps ring_window_clean() == true.
            q8_src.truncate(300u);
            std::vector<std::byte> snap300(q8_src.ssd_cache_bytes(300u));
            require_true(q8_src.ring_window_clean() && q8_src.read_ssd_cache_span(0u, snap300),
                         "unwrapped truncate(300) unexpectedly marked ring dirty");

            // Advance past 2048 to 2100 (wraps physical ring slots 0..51).
            for (uint32_t pos = 300u; pos < 2100u;) {
                const uint32_t step = std::min<uint32_t>(kPrefillRows, 2100u - pos);
                (void)q8_src.commit_context(prefill_taps_gpu, step, pos);
                pos += step;
            }
            std::vector<std::byte> snap2100(q8_src.ssd_cache_bytes());
            require_true(q8_src.ring_window_clean() && q8_src.read_ssd_cache_span(0u, snap2100),
                         "wrapped 2100-row ring snapshot failed");

            // Wrapped truncate(2060) exposes stale slots 12..51 -> must refuse BOTH checkpoint capture and draft_block until overwritten.
            q8_src.truncate(2060u);
            std::vector<std::byte> dirty_buf(q8_src.ssd_cache_bytes());
            require_true(!q8_src.ring_window_clean() && !q8_src.read_ssd_cache_span(0u, dirty_buf),
                         "wrapped truncate(2060) failed to refuse dirty ring checkpoint capture");
            bool dirty_draft_refused = false;
            try {
                (void)q8_src.draft_block(7u, 2060u, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
            } catch (const std::exception&) {
                dirty_draft_refused = true;
            }
            require_true(dirty_draft_refused, "wrapped truncate(2060) failed to refuse draft_block over stale slots");

            // Committing 40 fresh rows [2060, 2100) overwrites slots 12..51 and restores ring cleanliness.
            (void)q8_src.commit_context(prefill_taps_gpu, 40u, 2060u);
            require_true(q8_src.ring_window_clean() && q8_src.read_ssd_cache_span(0u, snap2100),
                         "committing 40 fresh rows after truncate(2060) did not restore ring cleanliness");

            // Deep wrapped truncate(30) (< ring_valid_begin_ = 52) also marks ring dirty until restored or 2048 rows scroll past.
            q8_src.truncate(30u);
            std::vector<std::byte> dirty30(q8_src.ssd_cache_bytes());
            require_true(!q8_src.ring_window_clean() && !q8_src.read_ssd_cache_span(0u, dirty30),
                         "deep wrapped truncate(30) failed to refuse dirty ring checkpoint capture");

            // Restoring a clean 512-row snapshot immediately clears dirty status and reproduces exact 7/7 drafts.
            require_true(q8_src.write_ssd_cache_span(0u, 512u, 0u, snap512) && q8_src.ring_window_clean(),
                         "write_ssd_cache_span failed to restore ring cleanliness after deep wrapped truncate");
            const auto got512_after =
                q8_src.draft_block(7u, 512u, kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
            check_exact_draft_parity(got512_after, ref512, "Qwen4 off Q8_0 512-row restore after wrapped truncate");
        }
        gpu.release(poison_taps_gpu);

        require_true(!id_off_bf16.empty() && !id_prime_bf16.empty() && !id_full_q8.empty() && !id_off_q8.empty() &&
                         id_off_bf16 != id_prime_bf16 && id_off_bf16 != id_full_q8 && id_off_bf16 != id_off_q8 &&
                         id_prime_bf16 != id_full_q8 && id_prime_bf16 != id_off_q8 && id_full_q8 != id_off_q8,
                     "DFlash2 state_identity_sha256 collided across distinct ANE/precision ring configurations");
    }

    // 4. Gathered draft vocabulary ("control32k") + non-greedy 2^53 CDF sparse proposal law verification!
    const auto gather_ids = resolve_dflash2_vocab_gather("control32k", kVocab);
    SamplingPolicy sampled{};
    sampled.temperature = 0.7;
    sampled.top_k = 16;
    sampled.top_p = 0.95;
    sampled.min_p = 0.0;
    const SamplingRng rng1(0xfedcba9876543210ULL);

    drafter_off.configure_draft_vocab_gather(gather_ids);
    const auto g_off =
        drafter_off.draft_block(7u, kBasePos, 19u, anchor_emb, sampled, rng1, /*adaptive_budget=*/false);
    drafter_off.configure_draft_vocab_slice(0u);

    drafter_prime.configure_draft_vocab_gather(gather_ids);
    const auto g_prime =
        drafter_prime.draft_block(7u, kBasePos, 19u, anchor_emb, sampled, rng1, /*adaptive_budget=*/false);
    drafter_prime.configure_draft_vocab_slice(0u);

    drafter_full.configure_draft_vocab_gather(gather_ids);
    const auto g_full =
        drafter_full.draft_block(7u, kBasePos, 19u, anchor_emb, sampled, rng1, /*adaptive_budget=*/false);
    drafter_full.configure_draft_vocab_slice(0u);

    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t tp = g_prime.proposals[i].selected;
        const uint32_t tf = g_full.proposals[i].selected;
        require_true(std::binary_search(gather_ids.begin(), gather_ids.end(), tp) &&
                         std::binary_search(gather_ids.begin(), gather_ids.end(), tf),
                     "Gathered vocabulary draft token escaped control32k subset");
        require_true(g_prime.proposals[i].actual_q.units(tp) > 0u &&
                         g_full.proposals[i].actual_q.units(tf) > 0u,
                     "Sampled proposal sparse law assigned 0 dyadic grid units to proposed token");
        if (tp == g_off.proposals[i].selected) ++metrics.gathered_prime_exact_matches;
        if (tf == g_off.proposals[i].selected) ++metrics.gathered_full_exact_matches;
    }
    require_true(metrics.gathered_prime_exact_matches >= 5u && metrics.gathered_full_exact_matches >= 5u,
                 "Sampled control32k proposal parity fell below 5/7 matches (prime=" +
                     std::to_string(metrics.gathered_prime_exact_matches) +
                     " full=" + std::to_string(metrics.gathered_full_exact_matches) + ")");

    // 5. Measure steady-state warm ANE execution latencies across 4 iterations on live M5 Max ANE.
    {
        constexpr uint32_t kBenchIters = 4u;
        double sum_p512 = 0.0, sum_p32 = 0.0, sum_full = 0.0;
        for (uint32_t it = 0; it < kBenchIters; ++it) {
            const uint32_t pos = drafter_prime.context_len();
            const auto t0 = std::chrono::steady_clock::now();
            (void)drafter_prime.commit_context(prefill_taps_gpu, kPrefillRows, pos);
            sum_p512 += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            const auto t1 = std::chrono::steady_clock::now();
            drafter_prime.stage_context_commit(stage_taps_gpu, kStageRows, drafter_prime.context_len());
            (void)drafter_prime.flush_context();
            sum_p32 += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

            const auto t2 = std::chrono::steady_clock::now();
            (void)drafter_full.draft_block(7u, drafter_full.context_len(), kAnchorId, anchor_emb, greedy, rng0, /*adaptive_budget=*/false);
            sum_full += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
        }
        metrics.prime_n512_warm_ms = sum_p512 / static_cast<double>(kBenchIters);
        metrics.prime_n32_warm_ms = sum_p32 / static_cast<double>(kBenchIters);
        metrics.full_draft_warm_ms = sum_full / static_cast<double>(kBenchIters);
    }

    gpu.release(stage_taps_gpu);
    gpu.release(prefill_taps_gpu);
    gpu.release(borrowed_out);
    return metrics;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            std::filesystem::path metallib_path =
                (argc >= 2) ? std::filesystem::path(argv[1])
                            : (std::filesystem::path(argv[0]).parent_path() / "tokspur-owned.metallib");
            std::cout << std::fixed << std::setprecision(6);

            const auto m1 = run_test1_iosurface_metal_multiarray_bridge();
            std::cout << "[PASS] Test 1 (IosurfaceMetalTensor <-> MTLBuffer <-> MLMultiArray): "
                      << "fp32_bpr=" << m1.fp32_bytes_per_row
                      << " fp16_bpr=" << m1.fp16_bytes_per_row
                      << " zero_copy_ptr=" << (m1.zero_copy_pointer_verified ? "true" : "false")
                      << " cvpixelbuffer=" << (m1.pixel_buffer_verified ? "true" : "false")
                      << '\n';

            const auto m2 = run_test2_coreml_ane_compilation_and_execution();
            std::cout << "[PASS] Test 2 (CoreMlAneDrafter .mlmodel -> .mlmodelc & ANE execution): "
                      << "gpu=\"" << m2.hw.metal_device_name << "\""
                      << " ane_available=" << (m2.hw.neural_engine_available ? "true" : "false")
                      << " ane_cores=" << m2.hw.neural_engine_core_count
                      << " max_abs_ane_vs_ref=" << m2.max_abs_ane_vs_ref
                      << " max_abs_ane_vs_cpu=" << m2.max_abs_ane_vs_cpu
                      << " prime4_ms=" << m2.ane_prime_ms
                      << " draft_sync_ms=" << m2.ane_draft_ms
                      << " draft_async_ms=" << m2.ane_async_ms
                      << " zc_in=" << m2.zero_copy_in_hits
                      << " zc_out=" << m2.zero_copy_out_hits
                      << '\n';

            const auto m3 = run_test3_cdf53_rejection_sampler();
            std::cout << "[PASS] Test 3 (verify_ane_draft_tokens_cdf53 50k trials): "
                      << "tvd_adv_logits=" << m3.tvd_adversarial_logits
                      << " chi2_adv_logits=" << m3.chi2_adversarial_logits
                      << " tvd_sparse_zero_q=" << m3.tvd_sparse_zero_q
                      << " chi2_sparse_zero_q=" << m3.chi2_sparse_zero_q
                      << " tvd_forced_zero_q=" << m3.tvd_forced_zero_q_safety
                      << " mean_accepted_k4=" << m3.mean_accepted_adversarial
                      << '\n';

            run_test4_async_lifetime_and_staged_bundle_safety();
            std::cout << "[PASS] Test 4 (predict_async lifetime retention & staged .mlmodelc bundle installation)\n";

            const auto m5 = run_test5_milspec_residency_and_overflow_safe_rmsnorm();
            std::cout << "[PASS] Test 5 (MILSpec.Program + MLModelAsset + MLComputePlan + Max-Scaled FP16 RMSNorm): "
                      << "residency=" << m5.mil_ane_cost_fraction
                      << " ane_ops=" << m5.mil_ane_ops << "/" << m5.mil_total_ops
                      << " heavy_cpu_fallbacks=" << m5.mil_heavy_cpu_fallbacks
                      << " max_abs_normal=" << m5.max_abs_rmsnorm_normal
                      << " max_abs_x1000=" << m5.max_abs_rmsnorm_huge_1000
                      << " mil_predict_ms=" << m5.mil_predict_ms
                      << '\n';

            const auto m6 = run_test6_metal_graph_zero_copy_and_live_dflash2_ane(metallib_path);
            std::cout << "[PASS] Test 6 (MetalGraph::import_iosurface_buffer + Live Qwen4 DFlash2Drafter off/prime-only/full): "
                      << "zero_copy_graph=" << (m6.metal_graph_zero_copy_verified ? "true" : "false")
                      << " prime32_residency=" << m6.prime32_residency << "(" << m6.prime32_ops << "_ops)"
                      << " prime512_residency=" << m6.prime512_residency
                      << " full_s8_residency=" << m6.full_s8_residency << "(" << m6.full_s8_ops << "_ops)"
                      << " kv_prime_err=" << m6.kv_cache_prime_vs_off_max_abs
                      << " kv_full_err=" << m6.kv_cache_full_vs_off_max_abs
                      << " greedy_match_prime=" << m6.greedy_prime_exact_matches << "/7"
                      << " greedy_match_full=" << m6.greedy_full_exact_matches << "/7"
                      << " ctrl32k_match_prime=" << m6.gathered_prime_exact_matches << "/7"
                      << " ctrl32k_match_full=" << m6.gathered_full_exact_matches << "/7"
                      << " prime_n512_warm_ms=" << m6.prime_n512_warm_ms
                      << " prime_n32_warm_ms=" << m6.prime_n32_warm_ms
                      << " full_draft_warm_ms=" << m6.full_draft_warm_ms
                      << " prime_n512_cold_ms=" << m6.prime_n512_ms
                      << " full_draft_cold_ms=" << m6.full_draft_block_ms
                      << " cache_reload_ms=" << m6.cache_reload_ms
                      << '\n';

            std::cout << "ALL 6 ANE DRAFTER & LIVE DFLASH2 VERIFICATION SUITES PASSED\n";
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "[FAIL] " << ex.what() << '\n';
            return 1;
        }
    }
}
