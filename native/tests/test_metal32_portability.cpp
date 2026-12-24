// SPDX-License-Identifier: Apache-2.0
// Dedicated Metal 3.2 portability and dual-metallib fallback GPU verification.
// Exercises pure tokspur-owned.metallib (zero tokspur-nax.metallib present) across
// dense_q8_staged_f32, dense_mm_q8, grouped_mm, grouped_mm_f32, moe_router_f32_batch,
// qsa_prefill_bf16_project, planar_grouped_moe_*_v3_m32, dflash2 (causal Qwen4 and
// non-causal Flash-Next attention, dense_q8, bf16in), and an end-to-end synthetic
// TextStack + DFlash2Drafter speculative round against CPU and Metal 4 NAX references.

#include "grouped_mm_fixture.hpp"
#include "tokspur/attention.hpp"
#include "tokspur/checkpoint_drafter.hpp"
#include "tokspur/dflash2_drafter.hpp"
#include "tokspur/expert_lanes.hpp"
#include "tokspur/gdn_chunk.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/graph.hpp"
#include "tokspur/grouped_mm.hpp"
#include "tokspur/grouped_mm_f32.hpp"
#include "tokspur/memory_guard.hpp"
#include "tokspur/moe_mm_many.hpp"
#include "tokspur/numeric.hpp"
#include "tokspur/planar_pack_v3.hpp"
#include "tokspur/qsa_prefill.hpp"
#include "tokspur/sampled_path.hpp"
#include "tokspur/sampling.hpp"
#include "tokspur/shared_prefix_restore.hpp"
#include "tokspur/stack.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace tokspur;
using namespace tokspur::planar_v3;

namespace {

size_t total_checks = 0;

void need(bool ok, const char* why) {
    ++total_checks;
    if (!ok) throw FormatError(why);
}

template <typename F>
void refuses(F&& fn, const char* why) {
    ++total_checks;
    try {
        fn();
    } catch (const FormatError&) {
        return;
    }
    throw FormatError(why);
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u) return uint16_t((bits >> 16) | 0x0040u);
        return uint16_t(bits >> 16);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

float bf16_to_f32(uint16_t raw) {
    const uint32_t bits = uint32_t(raw) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

double nmse_f32(std::span<const float> got, std::span<const float> ref) {
    need(got.size() == ref.size() && !got.empty(), "NMSE span size mismatch");
    double err = 0.0, sig = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        need(std::isfinite(got[i]) && std::isfinite(ref[i]), "nonfinite output in Metal 3.2 portability test");
        const double d = double(got[i]) - double(ref[i]);
        err += d * d;
        sig += double(ref[i]) * double(ref[i]);
    }
    need(sig > 0.0, "zero reference signal in Metal 3.2 portability test");
    return err / sig;
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(std::string_view prefix) {
        const auto base = std::filesystem::canonical(std::filesystem::temp_directory_path());
        path = base / (std::string(prefix) + "_" + std::to_string(::getpid()) + "_" + std::to_string(::arc4random()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct Arena {
    MetalGraph& g;
    std::vector<GpuView> views;
    explicit Arena(MetalGraph& graph) : g(graph) {}
    ~Arena() {
        try { g.abort(); } catch (...) {}
        for (auto it = views.rbegin(); it != views.rend(); ++it) {
            try { g.release(*it); } catch (...) {}
        }
    }
    GpuView upload(std::span<const std::byte> data, bool immutable = true) {
        auto v = g.upload(data, "metal32 portability fixture", immutable);
        views.push_back(v);
        return v;
    }
    GpuView floats(std::span<const float> data, bool immutable = true) {
        return upload(std::as_bytes(data), immutable);
    }
    GpuView zeros(uint64_t bytes) {
        auto v = g.zeros(bytes, "metal32 portability scratch");
        views.push_back(v);
        return v;
    }
};

void write_all_fd(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) throw FormatError("failed to create temporary test file");
    for (size_t at = 0; at < bytes.size();) {
        const ssize_t n = ::write(fd, bytes.data() + at, bytes.size() - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ::close(fd);
            throw FormatError("failed to write temporary test file");
        }
        at += size_t(n);
    }
    ::close(fd);
}

struct ColocPlanarFixture {
    std::vector<std::byte> pair_lo;
    std::vector<std::byte> pair_hi;
    std::vector<std::byte> down;
    std::vector<float> gate_ref;
    std::vector<float> up_ref;
    std::vector<float> down_ref;
    PlanarKind gate_kind = PlanarKind::plain;
    PlanarKind up_kind = PlanarKind::plain;
    PlanarKind down_kind = PlanarKind::plain;
};

std::pair<PlanarKind, PlanarKind> coloc_kinds(uint32_t gu_type) {
    switch (gu_type) {
        case 12u: return {PlanarKind::q4k_coloc_gate_v3, PlanarKind::q4k_coloc_up_v3};
        case 13u: return {PlanarKind::q5k_coloc_gate_v3, PlanarKind::q5k_coloc_up_v3};
        case 8u: return {PlanarKind::q8_coloc_gate_v3, PlanarKind::q8_coloc_up_v3};
        default: throw FormatError("unsupported gate/up encoding in planar fixture");
    }
}

PlanarKind down_planar_kind(uint32_t dn_type) {
    switch (dn_type) {
        case 7u: return PlanarKind::q51_planar_v3;
        case 8u: return PlanarKind::q8_planar_v3;
        case 12u: return PlanarKind::q4k_planar_v3;
        default: throw FormatError("unsupported down encoding in planar fixture");
    }
}

ColocPlanarFixture make_coloc_planar_fixture(uint32_t gu_type, uint32_t dn_type,
                                             uint32_t channels, uint32_t hidden, uint32_t experts) {
    need(experts >= 2u && (experts % 2u) == 0u, "co-located planar fixture requires an even expert count");
    ColocPlanarFixture fx;
    std::tie(fx.gate_kind, fx.up_kind) = coloc_kinds(gu_type);
    fx.down_kind = down_planar_kind(dn_type);

    const auto gu_spec = make_expert_spec(gu_type, channels, hidden);
    const auto dn_spec = make_expert_spec(dn_type, hidden, channels);

    auto gate_raw = grouped_fixture::weights({gu_type, channels, hidden, experts, 1u, 1u, true});
    auto up_raw = grouped_fixture::weights({gu_type, channels, hidden, experts, 1u, 1u, true});
    //Perturb up_raw deterministically so gate and up are distinct matrices.
    const auto& gu_enc = encoding(gu_type);
    for (size_t at = 0; at < up_raw.size(); at += gu_enc.bytes_per_block) {
        const size_t q_off = gu_type == 8u ? 2u : 16u;
        for (size_t j = q_off; j < gu_enc.bytes_per_block; ++j) {
            up_raw[at + j] = std::byte(std::to_integer<uint8_t>(up_raw[at + j]) ^ uint8_t(0x5au + (j & 7u)));
        }
    }
    const auto dn_raw = grouped_fixture::weights({dn_type, hidden, channels, experts, 1u, 1u, true});

    fx.gate_ref.resize(uint64_t(channels) * hidden * experts);
    fx.up_ref.resize(uint64_t(channels) * hidden * experts);
    fx.down_ref.resize(uint64_t(hidden) * channels * experts);
    dequantize(gu_type, gate_raw, fx.gate_ref);
    dequantize(gu_type, up_raw, fx.up_ref);
    dequantize(dn_type, dn_raw, fx.down_ref);

    const uint32_t half_e = experts / 2u;
    const uint64_t pair_stride = 2ull * gu_spec.planar_expert_bytes;
    fx.pair_lo.resize(half_e * pair_stride);
    fx.pair_hi.resize(half_e * pair_stride);
    fx.down.resize(uint64_t(experts) * dn_spec.planar_expert_bytes);

    for (uint32_t e = 0; e < experts; ++e) {
        auto& dst_pair = (e < half_e) ? fx.pair_lo : fx.pair_hi;
        const uint32_t local_e = (e < half_e) ? e : (e - half_e);
        const uint64_t base = uint64_t(local_e) * pair_stride;
        pack_expert_planar_v3(
            gu_spec,
            std::span<const std::byte>(gate_raw).subspan(uint64_t(e) * gu_spec.source_expert_bytes, gu_spec.source_expert_bytes),
            std::span<std::byte>(dst_pair).subspan(base, gu_spec.planar_expert_bytes));
        pack_expert_planar_v3(
            gu_spec,
            std::span<const std::byte>(up_raw).subspan(uint64_t(e) * gu_spec.source_expert_bytes, gu_spec.source_expert_bytes),
            std::span<std::byte>(dst_pair).subspan(base + gu_spec.planar_expert_bytes, gu_spec.planar_expert_bytes));
        pack_expert_planar_v3(
            dn_spec,
            std::span<const std::byte>(dn_raw).subspan(uint64_t(e) * dn_spec.source_expert_bytes, dn_spec.source_expert_bytes),
            std::span<std::byte>(fx.down).subspan(uint64_t(e) * dn_spec.planar_expert_bytes, dn_spec.planar_expert_bytes));
    }
    return fx;
}

// 1. Verify isolated tokspur-owned.metallib (zero sibling tokspur-nax.metallib) and
//    set_allow_metal4_for_test(false) cleanly disable Metal 4 NAX and refuse NAX-only opt-ins.
void test_isolated_library_and_capability_gating(const std::filesystem::path& full_owned,
                                                 const std::filesystem::path& isolated_owned,
                                                 bool host_nax) {
    need(!std::filesystem::exists(isolated_owned.parent_path() / "tokspur-nax.metallib"),
         "isolated Metal 3.2 directory must not contain tokspur-nax.metallib");

    const auto check_refusals = [](MetalGraph& g) {
        need(!g.supports_metal4(), "Metal 3.2 graph must report supports_metal4() == false");
        refuses([&] { g.configure_verify_nax(true); }, "configure_verify_nax(true) must refuse without Metal 4");
        refuses([&] { g.configure_verify_nax_m8(true); }, "configure_verify_nax_m8(true) must refuse without Metal 4");
        refuses([&] { g.configure_prefill_dense_nax(true); }, "configure_prefill_dense_nax(true) must refuse without Metal 4");
        refuses([&] { g.configure_prefill_grouped_nax(true); }, "configure_prefill_grouped_nax(true) must refuse without Metal 4");
        refuses([&] { g.prepare_q8_mpp(); }, "prepare_q8_mpp() must refuse without Metal 4");
        refuses([&] { g.prepare_routed_matmul_many(8u, 32u); }, "prepare_routed_matmul_many() must refuse without Metal 4");
    };

    {
        MetalGraph g_iso(isolated_owned, 64ull << 20);
        check_refusals(g_iso);
    }
    {
        MetalGraph g_toggle(full_owned, 64ull << 20);
        need(g_toggle.supports_metal4() == host_nax, "unexpected supports_metal4() state on full metallib");
        g_toggle.set_allow_metal4_for_test(false);
        check_refusals(g_toggle);
        if (host_nax) {
            g_toggle.set_allow_metal4_for_test(true);
            need(g_toggle.supports_metal4(), "re-enabling allow_metal4 on NAX host must restore supports_metal4()");
        }
    }
    std::cout << "PASS Metal 3.2 isolated metallib loading and NAX capability gating refusals\n";
}

// 2. Verify dense_q8_staged_f32 (M32 & M64, GGUF & q8_lanes_v1, swizzle off/on) and dense_mm_q8.
void test_dense_q8_kernels(const std::filesystem::path& full_owned,
                           const std::filesystem::path& isolated_owned,
                           bool host_nax) {
    constexpr uint32_t cols = 256u, rows = 96u;
    const auto gguf_w = grouped_fixture::weights({8u, cols, rows, 1u, 1u, 1u, true});
    std::vector<float> w_ref(uint64_t(cols) * rows);
    dequantize(8u, gguf_w, w_ref);
    std::vector<std::byte> lane_w(gguf_w.size());
    lanes::pack_rows(lanes::row_layout(8u, cols), gguf_w, lane_w);

    for (const auto layout : {PrefillWeightLayout::gguf, PrefillWeightLayout::q8_lanes_v1}) {
        const auto& payload = (layout == PrefillWeightLayout::q8_lanes_v1) ? lane_w : gguf_w;
        for (const bool m64 : {false, true}) {
            for (const bool swizzle : {false, true}) {
                MetalGraph g_m32(isolated_owned, 128ull << 20);
                need(!g_m32.supports_metal4(), "g_m32 must not enable Metal 4");
                g_m32.configure_prefill_m64(m64 ? PrefillM64Mode::on : PrefillM64Mode::off);
                g_m32.configure_prefill_swizzle(swizzle);
                g_m32.prepare_dense_q8_staged(false);
                g_m32.prepare_dense_q8_staged(true);
                Arena a32(g_m32);
                const auto w32 = a32.upload(payload);
                if (layout == PrefillWeightLayout::q8_lanes_v1) {
                    g_m32.register_lane_matrix(w32, {8u, cols, rows, 1u});
                }

                for (const uint32_t batches : {1u, 7u, 33u, 64u, 67u}) {
                    std::vector<float> x_h(uint64_t(batches) * cols);
                    for (size_t i = 0; i < x_h.size(); ++i) {
                        x_h[i] = float(int((i * 19 + 7) % 127) - 63) / 64.0f;
                    }
                    std::vector<float> ref_y(uint64_t(batches) * rows, 0.0f);
                    for (uint32_t b = 0; b < batches; ++b) {
                        for (uint32_t r = 0; r < rows; ++r) {
                            double acc = 0.0;
                            for (uint32_t c = 0; c < cols; ++c) {
                                acc += double(x_h[uint64_t(b) * cols + c]) * double(w_ref[uint64_t(r) * cols + c]);
                            }
                            ref_y[uint64_t(b) * rows + r] = float(acc);
                        }
                    }

                    const auto vx = a32.floats(x_h);
                    const auto vy_f32 = a32.zeros(ref_y.size() * sizeof(float));
                    const auto vy_f16 = a32.zeros(ref_y.size() * sizeof(float));
                    g_m32.begin();
                    g_m32.dense_q8_staged(w32, vx, vy_f32, cols, rows, batches, false, layout);
                    if (layout == PrefillWeightLayout::gguf) {
                        g_m32.dense_q8_staged(w32, vx, vy_f16, cols, rows, batches, true, layout);
                    }
                    need(g_m32.submit().dispatches == (layout == PrefillWeightLayout::gguf ? 2u : 1u),
                         "dense_q8_staged dispatch count mismatch");

                    std::vector<float> got_f32(ref_y.size());
                    g_m32.read(vy_f32, std::as_writable_bytes(std::span(got_f32)));
                    need(nmse_f32(got_f32, ref_y) <= 1e-10, "dense_q8_staged_f32 NMSE exceeded 1e-10 vs CPU FP64");
                    if (layout == PrefillWeightLayout::gguf) {
                        std::vector<float> got_f16(ref_y.size());
                        g_m32.read(vy_f16, std::as_writable_bytes(std::span(got_f16)));
                        need(nmse_f32(got_f16, ref_y) <= 1e-5, "dense_q8_staged half NMSE exceeded 1e-5 vs CPU FP64");
                    }
                }
                if (m64) need(g_m32.prefill_m64_calls() > 0u, "PrefillM64Mode::on did not dispatch M64 Metal 3.2 kernel");
            }
        }

        // Strided dense_mm_q8 (graph_dense_mm_q8 on Metal 3.2 vs NAX dense on Metal 4).
        constexpr uint32_t batches = 35u;
        constexpr uint32_t in_stride = cols + 4u, out_stride = rows + 8u;
        constexpr float sentinel = -7654.5f;
        std::vector<float> x_strided(uint64_t(batches) * in_stride, sentinel);
        for (uint32_t b = 0; b < batches; ++b) {
            for (uint32_t c = 0; c < cols; ++c) {
                x_strided[uint64_t(b) * in_stride + c] = float(int((b * 31 + c * 11) % 113) - 56) / 64.0f;
            }
        }
        std::vector<float> ref_y(uint64_t(batches) * rows, 0.0f);
        for (uint32_t b = 0; b < batches; ++b) {
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < cols; ++c) {
                    acc += double(x_strided[uint64_t(b) * in_stride + c]) * double(w_ref[uint64_t(r) * cols + c]);
                }
                ref_y[uint64_t(b) * rows + r] = float(acc);
            }
        }

        const auto run_dense_mm = [&](const std::filesystem::path& lib, bool use_nax) {
            MetalGraph g(lib, 128ull << 20);
            need(g.supports_metal4() == use_nax, "dense_mm_q8 graph capability mismatch");
            if (use_nax) {
                g.configure_prefill_dense_f32(true);
                g.configure_prefill_dense_nax(true);
            }
            g.prepare_dense_mm_q8(layout);
            Arena a(g);
            const auto w = a.upload(payload);
            if (layout == PrefillWeightLayout::q8_lanes_v1) g.register_lane_matrix(w, {8u, cols, rows, 1u});
            const auto vx = a.floats(x_strided);
            const std::vector<float> poison(uint64_t(batches) * out_stride, sentinel);
            const auto vy = a.floats(poison, false);
            g.begin();
            g.dense_mm_q8(layout, w,
                {vx, batches, cols, uint64_t(in_stride) * sizeof(float)},
                {vy, batches, rows, uint64_t(out_stride) * sizeof(float)});
            static_cast<void>(g.submit());
            std::vector<float> raw_out(poison.size());
            g.read(vy, std::as_writable_bytes(std::span(raw_out)));
            std::vector<float> compact(uint64_t(batches) * rows);
            for (uint32_t b = 0; b < batches; ++b) {
                for (uint32_t r = 0; r < out_stride; ++r) {
                    const float val = raw_out[uint64_t(b) * out_stride + r];
                    if (r < rows) compact[uint64_t(b) * rows + r] = val;
                    else need(val == sentinel, "dense_mm_q8 overwrote output stride padding");
                }
            }
            return compact;
        };

        const auto got_m32 = run_dense_mm(isolated_owned, false);
        need(nmse_f32(got_m32, ref_y) <= 1e-5, "Metal 3.2 graph_dense_mm_q8 NMSE exceeded 1e-5");
        if (host_nax) {
            const auto got_nax = run_dense_mm(full_owned, true);
            need(nmse_f32(got_m32, got_nax) <= 2e-4, "Metal 3.2 graph_dense_mm_q8 diverged from Metal 4 NAX");
        }
    }
    std::cout << "PASS Metal 3.2 dense_q8_staged_f32 (M32/M64/swizzle/lanes) and graph_dense_mm_q8\n";
}

// 3. Verify grouped_mm, grouped_mm_f32 (project + gate_up_swiglu), and moe_router_f32_batch.
void test_grouped_mm_and_router_kernels(const std::filesystem::path& full_owned,
                                        const std::filesystem::path& isolated_owned,
                                        bool host_nax) {
    struct Case {
        uint32_t type;
        uint32_t cols;
        PrefillWeightLayout layout;
        bool broadcast;
    };
    const std::array<Case, 5> cases{{
        {12u, 256u, PrefillWeightLayout::gguf, true},
        {13u, 256u, PrefillWeightLayout::gguf, true},
        {7u, 256u, PrefillWeightLayout::gguf, false},
        {7u, 640u, PrefillWeightLayout::q51_lanes_v1, false},
        {8u, 256u, PrefillWeightLayout::gguf, false},
    }};

    constexpr uint32_t rows = 64u, experts = 6u, selected = 2u, tokens = 35u;
    constexpr uint32_t out_stride = rows + 8u;
    constexpr float sentinel = -4321.25f;

    std::vector<uint32_t> ids(tokens * selected);
    for (uint32_t t = 0; t < tokens; ++t) {
        ids[t * selected + 0u] = (t * 3u) % experts;
        ids[t * selected + 1u] = (ids[t * selected + 0u] + 1u + (t % (experts - 1u))) % experts;
    }

    for (const auto& c : cases) {
        const uint32_t cols = c.cols;
        const uint32_t in_stride = cols + 4u;
        const uint32_t in_rows = c.broadcast ? tokens : (tokens * selected);
        const auto raw_w = grouped_fixture::weights({c.type, cols, rows, experts, selected, tokens, c.broadcast});
        std::vector<float> w_ref(uint64_t(cols) * rows * experts);
        dequantize(c.type, raw_w, w_ref);
        std::vector<std::byte> payload = raw_w;
        if (c.layout != PrefillWeightLayout::gguf) {
            lanes::pack_rows(lanes::row_layout(c.type, cols), raw_w, payload);
        }

        std::vector<float> x_h(uint64_t(in_rows) * in_stride, sentinel);
        for (uint32_t r = 0; r < in_rows; ++r) {
            for (uint32_t k = 0; k < cols; ++k) {
                x_h[uint64_t(r) * in_stride + k] = float(int((r * 23 + k * 13) % 109) - 54) / 64.0f;
            }
        }

        std::vector<float> ref_y(uint64_t(tokens * selected) * rows, 0.0f);
        for (uint32_t rid = 0; rid < tokens * selected; ++rid) {
            const uint32_t tok = rid / selected;
            const uint32_t exp = ids[rid];
            const uint32_t src_row = c.broadcast ? tok : rid;
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < cols; ++k) {
                    acc += double(x_h[uint64_t(src_row) * in_stride + k]) *
                           double(w_ref[(uint64_t(exp) * rows + r) * cols + k]);
                }
                ref_y[uint64_t(rid) * rows + r] = float(acc);
            }
        }

        const uint32_t max_tasks = (tokens * selected) / 32u + experts;
        const auto run_grouped = [&](const std::filesystem::path& lib, bool f32_mode, bool use_nax) {
            MetalGraph g(lib, 512ull << 20);
            need(g.supports_metal4() == use_nax, "grouped_mm graph capability mismatch");
            if (use_nax) {
                g.configure_prefill_grouped_f32(true);
                g.configure_prefill_grouped_nax(true);
            } else if (f32_mode) {
                g.configure_prefill_grouped_f32(true);
            }
            g.prepare_grouped_mm(c.type, c.layout);
            Arena a(g);
            const auto vw = a.upload(payload);
            if (c.layout != PrefillWeightLayout::gguf) g.register_lane_matrix(vw, {c.type, cols, rows, experts});
            const auto vix = a.upload(std::as_bytes(std::span(ids)));
            const auto vx = a.floats(x_h);
            const std::vector<float> poison(uint64_t(tokens * selected) * out_stride, sentinel);
            const auto vy = a.floats(poison, false);
            const auto vmap = a.zeros(uint64_t(experts) * tokens * sizeof(uint32_t));
            const auto vcnt = a.zeros(uint64_t(experts) * sizeof(uint32_t));
            const auto vtsk = a.zeros(uint64_t(2u + max_tasks * 2u) * sizeof(uint32_t));

            g.begin();
            if (f32_mode && !use_nax) {
                const auto routes = g.grouped_mm_routes(vix, vmap, vcnt, vtsk, experts, selected, tokens);
                g.grouped_mm_project(c.type, c.layout, vw, routes,
                    {vx, in_rows, cols, uint64_t(in_stride) * sizeof(float)},
                    {vy, tokens * selected, rows, uint64_t(out_stride) * sizeof(float)},
                    c.broadcast);
                g.end_grouped_mm_routes(routes);
            } else {
                g.grouped_mm(c.type, c.layout, vw, vix,
                    {vx, in_rows, cols, uint64_t(in_stride) * sizeof(float)},
                    {vy, tokens * selected, rows, uint64_t(out_stride) * sizeof(float)},
                    vmap, vcnt, vtsk, experts, selected, c.broadcast);
            }
            static_cast<void>(g.submit());

            std::vector<float> raw_out(poison.size());
            g.read(vy, std::as_writable_bytes(std::span(raw_out)));
            std::vector<float> compact(ref_y.size());
            for (uint32_t rid = 0; rid < tokens * selected; ++rid) {
                for (uint32_t r = 0; r < out_stride; ++r) {
                    const float val = raw_out[uint64_t(rid) * out_stride + r];
                    if (r < rows) compact[uint64_t(rid) * rows + r] = val;
                    else need(val == sentinel, "grouped_mm overwrote output stride padding");
                }
            }
            return compact;
        };

        const auto got_half = run_grouped(isolated_owned, false, false);
        const auto got_f32 = run_grouped(isolated_owned, true, false);
        need(nmse_f32(got_half, ref_y) <= 1e-5, "Metal 3.2 graph_grouped_mm NMSE exceeded 1e-5");
        need(nmse_f32(got_f32, ref_y) <= 1e-10, "Metal 3.2 graph_grouped_mm_f32 NMSE exceeded 1e-10");
        if (host_nax) {
            const auto got_nax = run_grouped(full_owned, false, true);
            need(nmse_f32(got_f32, got_nax) <= 3e-4, "Metal 3.2 grouped_mm_f32 diverged from Metal 4 NAX");
        }
    }

    // Fused grouped_mm_gate_up_swiglu in Metal 3.2 FP32 mode + moe_router_f32_batch.
    {
        constexpr uint32_t cols = 256u;
        MetalGraph g_m32(isolated_owned, 128ull << 20);
        g_m32.configure_prefill_grouped_f32(true);
        g_m32.prepare_grouped_mm(12u, PrefillWeightLayout::gguf);
        g_m32.configure_moe_router_f32_batch(true);
        g_m32.prepare_moe_router_f32_batch();
        Arena a(g_m32);

        const auto gate_raw = grouped_fixture::weights({12u, cols, rows, experts, selected, tokens, true});
        auto up_raw = grouped_fixture::weights({12u, cols, rows, experts, selected, tokens, true});
        for (size_t i = 16; i < up_raw.size(); i += 144) up_raw[i] = std::byte(std::to_integer<uint8_t>(up_raw[i]) ^ 0x33u);
        std::vector<float> gate_ref(uint64_t(cols) * rows * experts), up_ref(uint64_t(cols) * rows * experts);
        dequantize(12u, gate_raw, gate_ref);
        dequantize(12u, up_raw, up_ref);

        constexpr uint32_t router_cols = 2560u, router_experts = 512u;
        std::vector<float> x_h(uint64_t(tokens) * cols);
        for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = float(int((i * 17 + 5) % 97) - 48) / 64.0f;
        std::vector<float> rx_h(uint64_t(tokens) * router_cols);
        for (size_t i = 0; i < rx_h.size(); ++i) rx_h[i] = float(int((i * 17 + 5) % 97) - 48) / 64.0f;
        std::vector<float> router_w(uint64_t(router_experts) * router_cols);
        for (size_t i = 0; i < router_w.size(); ++i) router_w[i] = float(int((i * 29 + 11) % 89) - 44) / 128.0f;

        const auto v_gate = a.upload(gate_raw);
        const auto v_up = a.upload(up_raw);
        const auto v_ix = a.upload(std::as_bytes(std::span(ids)));
        const auto v_x = a.floats(x_h);
        const auto v_rx = a.floats(rx_h);
        const auto v_rw = a.floats(router_w);
        const auto v_rlogits = a.zeros(uint64_t(tokens) * router_experts * sizeof(float));
        const auto v_gate_out = a.zeros(uint64_t(tokens * selected) * rows * sizeof(float));
        const auto v_up_out = a.zeros(uint64_t(tokens * selected) * rows * sizeof(float));
        const auto v_swiglu = a.zeros(uint64_t(tokens * selected) * rows * sizeof(float));
        const uint32_t max_tasks = (tokens * selected) / 32u + experts;
        const auto vmap = a.zeros(uint64_t(experts) * tokens * sizeof(uint32_t));
        const auto vcnt = a.zeros(uint64_t(experts) * sizeof(uint32_t));
        const auto vtsk = a.zeros(uint64_t(2u + max_tasks * 2u) * sizeof(uint32_t));

        g_m32.begin();
        g_m32.moe_router_f32_batch(v_rw,
            {v_rx, tokens, router_cols, uint64_t(router_cols) * sizeof(float)},
            {v_rlogits, tokens, router_experts, uint64_t(router_experts) * sizeof(float)});
        const auto routes = g_m32.grouped_mm_routes(v_ix, vmap, vcnt, vtsk, experts, selected, tokens);
        g_m32.grouped_mm_project(12u, PrefillWeightLayout::gguf, v_gate, routes,
            {v_x, tokens, cols, uint64_t(cols) * sizeof(float)},
            {v_gate_out, tokens * selected, rows, uint64_t(rows) * sizeof(float)}, true);
        g_m32.grouped_mm_project(12u, PrefillWeightLayout::gguf, v_up, routes,
            {v_x, tokens, cols, uint64_t(cols) * sizeof(float)},
            {v_up_out, tokens * selected, rows, uint64_t(rows) * sizeof(float)}, true);
        g_m32.end_grouped_mm_routes(routes);
        g_m32.swiglu(v_gate_out, v_up_out, v_swiglu);
        static_cast<void>(g_m32.submit());

        std::vector<float> got_router(uint64_t(tokens) * router_experts), ref_router(uint64_t(tokens) * router_experts);
        g_m32.read(v_rlogits, std::as_writable_bytes(std::span(got_router)));
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t e = 0; e < router_experts; ++e) {
                double acc = 0.0;
                for (uint32_t c = 0; c < router_cols; ++c) {
                    acc += double(rx_h[uint64_t(t) * router_cols + c]) * double(router_w[uint64_t(e) * router_cols + c]);
                }
                ref_router[uint64_t(t) * router_experts + e] = float(acc);
            }
        }
        need(nmse_f32(got_router, ref_router) <= 1e-10, "Metal 3.2 graph_moe_router_f32_batch NMSE exceeded 1e-10");

        std::vector<float> got_sw(uint64_t(tokens * selected) * rows), ref_sw(uint64_t(tokens * selected) * rows);
        g_m32.read(v_swiglu, std::as_writable_bytes(std::span(got_sw)));
        for (uint32_t rid = 0; rid < tokens * selected; ++rid) {
            const uint32_t tok = rid / selected;
            const uint32_t exp = ids[rid];
            for (uint32_t r = 0; r < rows; ++r) {
                double g_acc = 0.0, u_acc = 0.0;
                for (uint32_t c = 0; c < cols; ++c) {
                    const double xv = x_h[uint64_t(tok) * cols + c];
                    g_acc += xv * double(gate_ref[(uint64_t(exp) * rows + r) * cols + c]);
                    u_acc += xv * double(up_ref[(uint64_t(exp) * rows + r) * cols + c]);
                }
                ref_sw[uint64_t(rid) * rows + r] = silu_f32(float(g_acc)) * float(u_acc);
            }
        }
        need(nmse_f32(got_sw, ref_sw) <= 1e-9, "Metal 3.2 grouped_mm_gate_up_swiglu NMSE exceeded 1e-9");
    }
    std::cout << "PASS Metal 3.2 grouped_mm, grouped_mm_f32 (project + SwiGLU) and moe_router_f32_batch\n";
}

// 4. Verify qsa_prefill_bf16_project and full QSA prefill projected pipeline on Metal 3.2 vs Metal 4 NAX.
void test_qsa_prefill_kernels(const std::filesystem::path& full_owned,
                              const std::filesystem::path& isolated_owned,
                              bool host_nax) {
    const QsaShape shape{69u, 4u, 2u, 16u, 4u, 32u, 8u, 4u, 16u, 512u};
    constexpr uint32_t base = 24u, n = 35u, in_stride = 73u;
    const QsaPolicy policy{QueryPacking::head_query_gate, RotaryPairs::split_half, 1e-6f};

    std::mt19937 rng(0x51534133u);
    std::vector<uint16_t> iq_bf16(uint64_t(shape.index_heads * shape.index_width) * shape.channels);
    std::vector<uint16_t> ik_bf16(uint64_t(shape.index_width) * shape.channels);
    for (auto& v : iq_bf16) v = f32_to_bf16(float(int(rng() % 31) - 15) * 0.03125f);
    for (auto& v : ik_bf16) v = f32_to_bf16(float(int(rng() % 31) - 15) * 0.03125f);

    std::vector<float> x_h(uint64_t(n) * in_stride, 0.0f);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t c = 0; c < shape.channels; ++c) {
            x_h[uint64_t(r) * in_stride + c] = float(int(rng() % 41) - 20) * 0.03125f;
        }
    }

    const uint32_t q_dim = shape.query_heads * shape.head_width;
    const uint32_t kv_dim = shape.kv_heads * shape.head_width;
    std::vector<float> raw_packed(uint64_t(n) * q_dim * 2u), raw_k(uint64_t(n) * kv_dim), raw_v(uint64_t(n) * kv_dim);
    for (auto* vec : {&raw_packed, &raw_k, &raw_v}) {
        for (auto& val : *vec) val = float(int(rng() % 31) - 15) * 0.03125f;
    }
    std::vector<uint16_t> init_k(uint64_t(base) * kv_dim), init_v(uint64_t(base) * kv_dim), init_i(uint64_t(base / 4u) * shape.index_width);
    for (auto* vec : {&init_k, &init_v, &init_i}) {
        for (auto& val : *vec) val = f32_to_bf16(float(int(rng() % 29) - 14) * 0.03125f);
    }

    struct QsaRunOut {
        std::vector<float> iq;
        std::vector<float> ik;
        std::vector<float> attn;
    };

    const auto run_qsa = [&](const std::filesystem::path& lib, bool expect_nax) -> QsaRunOut {
        MetalGraph g(lib, 128ull << 20);
        need(g.supports_metal4() == expect_nax, "QSA graph capability mismatch");
        g.prepare_gdn_chunk();
        g.prepare_qsa_prefill();
        Arena a(g);
        auto scratch = allocate_qsa_prefill_scratch(g, shape, n);
        auto cache = allocate_qsa_cache(g, shape);
        struct Guard {
            MetalGraph& g;
            QsaPrefillScratch s;
            QsaCache c;
            ~Guard() {
                release_qsa_cache(g, c);
                release_qsa_prefill_scratch(g, s);
            }
        } guard{g, scratch, cache};

        QsaWeights w{};
        w.index_query = {a.upload(std::as_bytes(std::span(iq_bf16))), 30u};
        w.index_key = {a.upload(std::as_bytes(std::span(ik_bf16))), 30u};
        w.query_gains = a.floats(std::vector<float>(shape.head_width, 1.0f));
        w.key_gains = w.query_gains;
        w.index_query_gains = a.floats(std::vector<float>(shape.index_width, 1.0f));
        w.index_key_gains = w.index_query_gains;
        w.frequencies = a.floats(rotary_frequencies(shape.rotary_width, 10000.0f));

        const auto vx = a.floats(x_h);
        g.begin();
        encode_qsa_prefill_indexers(g, w, scratch, {vx, n, shape.channels, uint64_t(in_stride) * sizeof(float)}, shape);
        need(g.submit().dispatches == 2u, "QSA indexer dispatch count mismatch");

        g.write_bytes(cache.keys, 0, std::as_bytes(std::span(init_k)));
        g.write_bytes(cache.values, 0, std::as_bytes(std::span(init_v)));
        g.write_bytes(cache.index_keys, 0, std::as_bytes(std::span(init_i)));
        g.write(scratch.projected.packed.view, std::as_bytes(std::span(raw_packed)));
        g.write(scratch.projected.key.view, std::as_bytes(std::span(raw_k)));
        g.write(scratch.projected.value.view, std::as_bytes(std::span(raw_v)));

        const auto accepted = a.zeros(uint64_t(shape.index_width) * sizeof(float));
        const auto candidate = a.zeros(uint64_t(shape.index_width) * sizeof(float));
        g.begin();
        const auto out = encode_qsa_prefill_projected(g, w, scratch, cache, accepted, candidate, base, n, shape, policy);
        static_cast<void>(g.submit());

        QsaRunOut res;
        res.iq.resize(scratch.projected.index_query.view.bytes / sizeof(float));
        res.ik.resize(scratch.projected.index_key.view.bytes / sizeof(float));
        res.attn.resize(uint64_t(n) * q_dim);
        g.read(scratch.projected.index_query.view, std::as_writable_bytes(std::span(res.iq)));
        g.read(scratch.projected.index_key.view, std::as_writable_bytes(std::span(res.ik)));
        g.read(g.slice(out.view, 0, uint64_t(n) * q_dim * sizeof(float)), std::as_writable_bytes(std::span(res.attn)));
        return res;
    };

    const auto m32 = run_qsa(isolated_owned, false);
    const uint32_t iq_cols = shape.index_heads * shape.index_width;
    std::vector<float> ref_iq(uint64_t(n) * iq_cols), ref_ik(uint64_t(n) * shape.index_width);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t o = 0; o < iq_cols; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0; c < shape.channels; ++c) {
                acc += double(x_h[uint64_t(r) * in_stride + c]) * double(bf16_to_f32(iq_bf16[uint64_t(o) * shape.channels + c]));
            }
            ref_iq[uint64_t(r) * iq_cols + o] = float(acc);
        }
        for (uint32_t o = 0; o < shape.index_width; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0; c < shape.channels; ++c) {
                acc += double(x_h[uint64_t(r) * in_stride + c]) * double(bf16_to_f32(ik_bf16[uint64_t(o) * shape.channels + c]));
            }
            ref_ik[uint64_t(r) * shape.index_width + o] = float(acc);
        }
    }
    need(nmse_f32(m32.iq, ref_iq) <= 1e-10, "Metal 3.2 qsa_prefill_bf16_project index_query NMSE exceeded 1e-10");
    need(nmse_f32(m32.ik, ref_ik) <= 1e-10, "Metal 3.2 qsa_prefill_bf16_project index_key NMSE exceeded 1e-10");

    if (host_nax) {
        const auto nax = run_qsa(full_owned, true);
        need(nmse_f32(m32.iq, nax.iq) <= 1e-9, "Metal 3.2 qsa_prefill_bf16_project diverged from NAX index_query");
        need(nmse_f32(m32.ik, nax.ik) <= 1e-9, "Metal 3.2 qsa_prefill_bf16_project diverged from NAX index_key");
        need(nmse_f32(m32.attn, nax.attn) <= 1e-8, "Metal 3.2 QSA prefill attention diverged from Metal 4 NAX");
    }
    std::cout << "PASS Metal 3.2 qsa_prefill_bf16_project and QSA prefill projected pipeline\n";
}

// 5. Verify planar_grouped_moe_gate_up_swiglu_v3_m32, planar_grouped_moe_down_v3_m32, and encode_moe_mm_many.
void test_planar_grouped_moe_m32(const std::filesystem::path& full_owned,
                                 const std::filesystem::path& isolated_owned,
                                 bool host_nax) {
    constexpr uint32_t experts = 4u, selected = 2u;
    constexpr float sentinel = -9876.5f;
    const std::array<std::pair<uint32_t, uint32_t>, 4> formats{{{12u, 7u}, {13u, 7u}, {8u, 8u}, {12u, 12u}}};

    for (const auto [gu_type, dn_type] : formats) {
        const uint32_t channels = 256u;
        const uint32_t hidden = (dn_type == 12u) ? 256u : 96u;
        constexpr uint32_t capacity = 65u;
        const uint32_t in_stride = channels + 4u, out_stride = channels + 8u;
        const auto fx = make_coloc_planar_fixture(gu_type, dn_type, channels, hidden, experts);

        std::vector<float> input(uint64_t(capacity) * in_stride, sentinel);
        uint32_t rng = 0x2468ace1u + gu_type * 31u + dn_type;
        for (uint32_t r = 0; r < capacity; ++r) {
            for (uint32_t c = 0; c < channels; ++c) {
                rng = rng * 1664525u + 1013904223u;
                input[uint64_t(r) * in_stride + c] = float(int(rng % 1993u) - 996) / 4096.0f;
            }
        }
        std::vector<uint32_t> ids(capacity * selected);
        for (uint32_t r = 0; r < capacity; ++r) {
            ids[r * selected + 0u] = (r * 3u) % experts;
            ids[r * selected + 1u] = ((r * 3u) + 2u) % experts;
        }

        const auto run_planar = [&](const std::filesystem::path& lib, bool use_nax, uint32_t rows) {
            MetalGraph g(lib, 256ull << 20);
            need(g.supports_metal4() == use_nax, "planar grouped MoE graph capability mismatch");
            g.prepare_planar_moe_v3(gu_type, dn_type, true, capacity, experts, selected, channels, hidden);
            Arena a(g);
            const auto lo = a.upload(fx.pair_lo), hi = a.upload(fx.pair_hi), dn = a.upload(fx.down);
            g.register_planar_matrix(lo, {gu_type, uint32_t(fx.gate_kind), channels, hidden, experts});
            g.register_planar_matrix(hi, {gu_type, uint32_t(fx.up_kind), channels, hidden, experts});
            g.register_planar_matrix(dn, {dn_type, uint32_t(fx.down_kind), hidden, channels, experts});

            const auto vx = a.floats(std::span<const float>(input).first(uint64_t(rows) * in_stride));
            const auto vix = a.upload(std::as_bytes(std::span<const uint32_t>(ids).first(rows * selected)));
            const std::vector<float> poison(uint64_t(rows * selected) * out_stride, sentinel);
            const auto vy = a.floats(poison, false);
            const uint32_t max_tasks = (rows * selected) / 32u + experts;
            const auto vmap = a.zeros(uint64_t(experts) * rows * sizeof(uint32_t));
            const auto vcnt = a.zeros(uint64_t(experts) * sizeof(uint32_t));
            const auto vtsk = a.zeros(uint64_t(2u + max_tasks * 2u) * sizeof(uint32_t));

            g.begin();
            g.planar_nax_grouped_moe(lo, hi, dn, vix,
                {vx, rows, channels, uint64_t(in_stride) * sizeof(float)},
                {vy, rows * selected, channels, uint64_t(out_stride) * sizeof(float)},
                vmap, vcnt, vtsk, experts, selected);
            const auto batch = g.submit();
            need(batch.dispatches == (use_nax ? 5u : 4u), "planar grouped MoE dispatch count mismatch");

            std::vector<float> raw_out(poison.size());
            g.read(vy, std::as_writable_bytes(std::span(raw_out)));
            std::vector<float> compact(uint64_t(rows * selected) * channels);
            for (uint32_t rid = 0; rid < rows * selected; ++rid) {
                for (uint32_t c = 0; c < out_stride; ++c) {
                    const float val = raw_out[uint64_t(rid) * out_stride + c];
                    if (c < channels) compact[uint64_t(rid) * channels + c] = val;
                    else need(val == sentinel, "planar grouped MoE overwrote output stride padding");
                }
            }
            return compact;
        };

        for (const uint32_t rows : {1u, 2u, 7u, 16u, 33u, 65u}) {
            std::vector<float> ref_y(uint64_t(rows * selected) * channels);
            for (uint32_t rid = 0; rid < rows * selected; ++rid) {
                const uint32_t tok = rid / selected;
                const uint32_t exp = ids[rid];
                std::vector<float> h(hidden);
                for (uint32_t r = 0; r < hidden; ++r) {
                    double gs = 0.0, us = 0.0;
                    for (uint32_t c = 0; c < channels; ++c) {
                        const double xv = input[uint64_t(tok) * in_stride + c];
                        gs += xv * double(fx.gate_ref[(uint64_t(exp) * hidden + r) * channels + c]);
                        us += xv * double(fx.up_ref[(uint64_t(exp) * hidden + r) * channels + c]);
                    }
                    h[r] = silu_f32(float(gs)) * float(us);
                }
                for (uint32_t r = 0; r < channels; ++r) {
                    double ds = 0.0;
                    for (uint32_t c = 0; c < hidden; ++c) {
                        ds += double(h[c]) * double(fx.down_ref[(uint64_t(exp) * channels + r) * hidden + c]);
                    }
                    ref_y[uint64_t(rid) * channels + r] = float(ds);
                }
            }

            const auto got_m32 = run_planar(isolated_owned, false, rows);
            need(nmse_f32(got_m32, ref_y) <= 2e-5, "Metal 3.2 planar_grouped_moe_*_v3_m32 NMSE exceeded 2e-5");
            if (host_nax) {
                const auto got_nax = run_planar(full_owned, true, rows);
                need(nmse_f32(got_m32, got_nax) <= 2e-3, "Metal 3.2 planar_grouped_moe_*_v3_m32 diverged from NAX");
            }
        }

        // Sticky non-finite activation contract on Metal 3.2 grouped planar kernels: NaN must propagate unmasked.
        {
            MetalGraph g_m32(isolated_owned, 128ull << 20);
            g_m32.prepare_planar_moe_v3(gu_type, dn_type, true, 16u, experts, selected, channels, hidden);
            Arena a(g_m32);
            const auto lo = a.upload(fx.pair_lo), hi = a.upload(fx.pair_hi), dn = a.upload(fx.down);
            g_m32.register_planar_matrix(lo, {gu_type, uint32_t(fx.gate_kind), channels, hidden, experts});
            g_m32.register_planar_matrix(hi, {gu_type, uint32_t(fx.up_kind), channels, hidden, experts});
            g_m32.register_planar_matrix(dn, {dn_type, uint32_t(fx.down_kind), hidden, channels, experts});
            std::vector<float> bad_x(4u * channels, 0.25f);
            bad_x[11] = std::numeric_limits<float>::quiet_NaN();
            const auto vx = a.floats(bad_x);
            const auto vix = a.upload(std::as_bytes(std::span<const uint32_t>(ids).first(4u * selected)));
            const auto vy = a.zeros(4ull * selected * channels * sizeof(float));
            const auto vmap = a.zeros(uint64_t(experts) * 4u * sizeof(uint32_t));
            const auto vcnt = a.zeros(uint64_t(experts) * sizeof(uint32_t));
            const auto vtsk = a.zeros(uint64_t(2u + 8u * 2u) * sizeof(uint32_t));
            g_m32.begin();
            g_m32.planar_nax_grouped_moe(lo, hi, dn, vix,
                {vx, 4u, channels, uint64_t(channels) * sizeof(float)},
                {vy, 4u * selected, channels, uint64_t(channels) * sizeof(float)},
                vmap, vcnt, vtsk, experts, selected);
            static_cast<void>(g_m32.submit());
            std::vector<float> got_bad(4u * selected * channels);
            g_m32.read(vy, std::as_writable_bytes(std::span(got_bad)));
            need(std::any_of(got_bad.begin(), got_bad.end(), [](float v) { return !std::isfinite(v); }),
                 "Metal 3.2 planar_grouped_moe_*_v3_m32 must propagate non-finite activations without zero masking");
        }
    }

    // Also exercise encode_moe_mm_many with planar v3 across n = 8, 16 (routed cap 16 on Metal 3.2), and 35 (> 16 grouped).
    {
        const MoeShape shape{256u, 64u, 8u, 2u};
        const auto fx = make_coloc_planar_fixture(12u, 7u, shape.channels, shape.hidden, shape.experts);
        const auto sg_raw = grouped_fixture::weights({8u, shape.channels, shape.hidden, 1u, 1u, 1u, true});
        const auto su_raw = grouped_fixture::weights({8u, shape.channels, shape.hidden, 1u, 1u, 1u, true});
        const auto sd_raw = grouped_fixture::weights({8u, shape.hidden, shape.channels, 1u, 1u, 1u, true});
        std::vector<float> router_h(uint64_t(shape.channels) * shape.experts), srouter_h(shape.channels);
        for (size_t i = 0; i < router_h.size(); ++i) router_h[i] = float(int((i * 13 + 7) % 61) - 30) / 128.0f;
        for (size_t i = 0; i < srouter_h.size(); ++i) srouter_h[i] = float(int((i * 7 + 3) % 41) - 20) / 128.0f;
        std::vector<float> x_all(35ull * shape.channels);
        for (size_t i = 0; i < x_all.size(); ++i) x_all[i] = float(int((i * 19 + 5) % 83) - 41) / 64.0f;

        const auto run_moe_many = [&](const std::filesystem::path& lib, bool use_nax, uint32_t n) {
            MetalGraph g(lib, 512ull << 20);
            need(g.supports_metal4() == use_nax, "encode_moe_mm_many graph capability mismatch");
            g.configure_prefill_dense_f32(true);
            g.configure_prefill_grouped_f32(true);
            if (use_nax) {
                g.configure_prefill_dense_nax(true);
                g.configure_prefill_grouped_nax(true);
            } else {
                g.configure_prefill_dense_staged_f32(true);
            }
            Arena a(g);
            MoeWeights w{};
            w.router = {a.floats(router_h), 0u};
            w.gate = {a.upload(fx.pair_lo), 12u};
            w.up = {a.upload(fx.pair_hi), 12u};
            w.down = {a.upload(fx.down), 7u};
            g.register_planar_matrix(w.gate.view, {12u, uint32_t(fx.gate_kind), shape.channels, shape.hidden, shape.experts});
            g.register_planar_matrix(w.up.view, {12u, uint32_t(fx.up_kind), shape.channels, shape.hidden, shape.experts});
            g.register_planar_matrix(w.down.view, {7u, uint32_t(fx.down_kind), shape.hidden, shape.channels, shape.experts});
            w.shared_gate = {a.upload(sg_raw), 8u};
            w.shared_up = {a.upload(su_raw), 8u};
            w.shared_down = {a.upload(sd_raw), 8u};
            w.shared_router = {a.floats(srouter_h), 0u};

            prepare_moe_mm_many(g, w, shape);
            auto scratch = allocate_moe_mm_many_scratch(g, shape, 64u, use_nax);
            struct ScratchGuard {
                MetalGraph& g;
                MoeMmManyScratch s;
                ~ScratchGuard() { release_moe_mm_many_scratch(g, s); }
            } sg{g, scratch};

            const auto vx = a.floats(std::span<const float>(x_all).first(uint64_t(n) * shape.channels));
            const auto vy = a.zeros(uint64_t(n) * shape.channels * sizeof(float));
            const uint64_t expected_dispatches = moe_mm_many_dispatches(g, w, shape, n);
            g.begin();
            encode_moe_mm_many(g, w, scratch,
                {vx, n, shape.channels, uint64_t(shape.channels) * sizeof(float)},
                {vy, n, shape.channels, uint64_t(shape.channels) * sizeof(float)},
                shape, RouterMode::softmax, true);
            const auto batch = g.submit();
            need(batch.dispatches == expected_dispatches, "moe_mm_many_dispatches mismatch against executed batch");
            std::vector<float> out(uint64_t(n) * shape.channels);
            g.read(vy, std::as_writable_bytes(std::span(out)));
            return out;
        };

        for (const uint32_t n : {8u, 16u, 35u}) {
            const auto got_m32 = run_moe_many(isolated_owned, false, n);
            for (float v : got_m32) need(std::isfinite(v), "nonfinite output from Metal 3.2 encode_moe_mm_many");
            if (host_nax) {
                const auto got_nax = run_moe_many(full_owned, true, n);
                need(nmse_f32(got_m32, got_nax) <= 2e-3, "Metal 3.2 encode_moe_mm_many diverged from Metal 4 NAX");
            }
        }
    }
    std::cout << "PASS Metal 3.2 planar_grouped_moe_*_v3_m32 (all 4 format pairs, padding, NaN) and encode_moe_mm_many\n";
}

// 6. Verify dflash2 kernels on Metal 3.2 (non-causal Flash-Next & causal Qwen4 attention at rows 8 and 16,
//    dflash2_dense_q8, dflash2_dense_q8_bf16in + NaN refusal, and dflash2_gate_up_swiglu) vs CPU & Metal 4 NAX.
void test_dflash2_kernels(const std::filesystem::path& full_owned,
                          const std::filesystem::path& isolated_owned,
                          bool host_nax) {
    constexpr uint32_t dim = 128u, window = 2048u;
    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)

    // 6A. Both non-causal Flash-Next (kv_heads=8, q_heads=32, rows=8 and 16) and causal Qwen4 (kv_heads=2, q_heads=16, rows=8, 12, 16).
    struct AttnCase {
        uint32_t kv_heads;
        uint32_t q_heads;
        uint32_t rows;
        uint32_t cache_len;
        bool causal;
    };
    const std::array<AttnCase, 5> attn_cases{{
        {8u, 32u, 8u, 37u, false},
        {8u, 32u, 16u, 53u, false},
        {2u, 16u, 8u, 300u, true},
        {2u, 16u, 12u, 41u, true},
        {2u, 16u, 16u, 33u, true},
    }};

    for (const auto& ac : attn_cases) {
        const uint32_t q_width = ac.q_heads * dim;
        const uint32_t kv_width = ac.kv_heads * dim;
        std::mt19937 rng(0xdf1a5200u + ac.kv_heads * 100u + ac.rows * 7u + ac.cache_len);

        std::vector<float> ctx_kv(uint64_t(ac.cache_len) * 2u * kv_width);
        for (auto& v : ctx_kv) v = float(int(rng() % 41) - 20) * 0.0625f;
        std::vector<float> prop_qkv(uint64_t(ac.rows) * (q_width + 2u * kv_width));
        for (auto& v : prop_qkv) v = float(int(rng() % 37) - 18) * 0.0625f;

        std::array<float, 320> qk_norm_freq{};
        for (uint32_t i = 0; i < 256u; ++i) qk_norm_freq[i] = 1.0f + float(int(i % 5u) - 2) * 0.0625f;
        for (uint32_t p = 0; p < 64u; ++p) qk_norm_freq[256u + p] = float(std::pow(10000.0, -2.0 * double(p) / 128.0));

        struct AttnOut {
            std::vector<float> out;
            std::vector<uint16_t> q_bf16, rk_bf16, rv_bf16, qk_bf16, qv_bf16;
            uint64_t attn_dispatches = 0;
        };
        const auto run_attn = [&](const std::filesystem::path& lib, bool expect_nax) -> AttnOut {
            MetalGraph g(lib, 128ull << 20);
            need(g.supports_metal4() == expect_nax, "dflash2 attention graph capability mismatch");
            g.prepare_dflash2();
            Arena a(g);
            const auto v_ctx = a.floats(ctx_kv);
            const auto v_prop = a.floats(prop_qkv);
            const auto v_norm = a.floats(qk_norm_freq);
            const auto ring_k = a.zeros(uint64_t(ac.kv_heads) * window * dim * sizeof(uint16_t));
            const auto ring_v = a.zeros(uint64_t(ac.kv_heads) * window * dim * sizeof(uint16_t));
            const auto q = a.zeros(uint64_t(ac.q_heads) * ac.rows * dim * sizeof(uint16_t));
            const auto qk = a.zeros(uint64_t(ac.kv_heads) * ac.rows * dim * sizeof(uint16_t));
            const auto qv = a.zeros(uint64_t(ac.kv_heads) * ac.rows * dim * sizeof(uint16_t));
            const auto partials = a.zeros(uint64_t(ac.rows) * 16ull * (q_width + 2u * ac.q_heads) * sizeof(float));
            const auto out = a.zeros(uint64_t(ac.rows) * q_width * sizeof(float));

            g.begin();
            g.set_dflash2_scope(true);
            g.dflash2_context_kv_write(v_ctx, v_norm, ring_k, ring_v, ac.cache_len, 0u, window, 1e-6f, ac.kv_heads);
            g.dflash2_qkv_prepare(v_prop, v_norm, q, qk, qv, ac.cache_len, ac.rows, 1e-6f, ac.kv_heads);
            g.set_dflash2_scope(false);
            static_cast<void>(g.submit());

            g.begin();
            g.set_dflash2_scope(true);
            g.dflash2_attention(q, ring_k, ring_v, qk, qv, partials, out, ac.cache_len, window, ac.rows, ac.kv_heads);
            g.set_dflash2_scope(false);
            const auto batch = g.submit();

            AttnOut res;
            res.attn_dispatches = batch.dispatches;
            res.out.resize(uint64_t(ac.rows) * q_width);
            res.q_bf16.resize(uint64_t(ac.q_heads) * ac.rows * dim);
            res.rk_bf16.resize(uint64_t(ac.kv_heads) * window * dim);
            res.rv_bf16.resize(uint64_t(ac.kv_heads) * window * dim);
            res.qk_bf16.resize(uint64_t(ac.kv_heads) * ac.rows * dim);
            res.qv_bf16.resize(uint64_t(ac.kv_heads) * ac.rows * dim);
            g.read(out, std::as_writable_bytes(std::span(res.out)));
            g.read(q, std::as_writable_bytes(std::span(res.q_bf16)));
            g.read(ring_k, std::as_writable_bytes(std::span(res.rk_bf16)));
            g.read(ring_v, std::as_writable_bytes(std::span(res.rv_bf16)));
            g.read(qk, std::as_writable_bytes(std::span(res.qk_bf16)));
            g.read(qv, std::as_writable_bytes(std::span(res.qv_bf16)));
            return res;
        };

        const auto m32 = run_attn(isolated_owned, false);
        need(m32.attn_dispatches == 1u, "Metal 3.2 dflash2 attention fallback must execute in 1 dispatch");

        // Exact CPU online-softmax reference over stored BF16 Q, ring_k, transposed ring_v, query_keys, and transposed query_values.
        const uint32_t group_ratio = ac.q_heads / ac.kv_heads;
        std::vector<float> ref_out(uint64_t(ac.rows) * q_width, 0.0f);
        for (uint32_t r = 0; r < ac.rows; ++r) {
            const uint32_t total = ac.causal ? (ac.cache_len + r + 1u) : (ac.cache_len + ac.rows);
            for (uint32_t qh = 0; qh < ac.q_heads; ++qh) {
                const uint32_t kvh = qh / group_ratio;
                const uint16_t* q_vec = m32.q_bf16.data() + (uint64_t(qh) * ac.rows + r) * dim;
                std::vector<double> scores(total);
                double max_s = -std::numeric_limits<double>::infinity();
                for (uint32_t t = 0; t < total; ++t) {
                    const uint16_t* k_vec = (t < ac.cache_len)
                        ? (m32.rk_bf16.data() + (uint64_t(kvh) * window + t) * dim)
                        : (m32.qk_bf16.data() + (uint64_t(kvh) * ac.rows + (t - ac.cache_len)) * dim);
                    double dot = 0.0;
                    for (uint32_t d = 0; d < dim; ++d) {
                        dot += double(bf16_to_f32(q_vec[d])) * double(bf16_to_f32(k_vec[d]));
                    }
                    scores[t] = dot * double(scale);
                    max_s = std::max(max_s, scores[t]);
                }
                double denom = 0.0;
                std::vector<double> probs(total);
                for (uint32_t t = 0; t < total; ++t) {
                    probs[t] = std::exp(scores[t] - max_s);
                    denom += probs[t];
                }
                for (uint32_t d = 0; d < dim; ++d) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t < total; ++t) {
                        uint16_t v_bits = 0;
                        if (ac.kv_heads == 2u) {
                            v_bits = (t < ac.cache_len)
                                ? m32.rv_bf16[(uint64_t(kvh) * window + t) * dim + d]
                                : m32.qv_bf16[(uint64_t(kvh) * ac.rows + (t - ac.cache_len)) * dim + d];
                        } else {
                            v_bits = (t < ac.cache_len)
                                ? m32.rv_bf16[(uint64_t(kvh) * dim + d) * window + t]
                                : m32.qv_bf16[(uint64_t(kvh) * dim + d) * ac.rows + (t - ac.cache_len)];
                        }
                        acc += probs[t] * double(bf16_to_f32(v_bits));
                    }
                    ref_out[(uint64_t(r) * ac.q_heads + qh) * dim + d] = float(acc / denom);
                }
            }
        }
        need(nmse_f32(m32.out, ref_out) <= 1e-9, "Metal 3.2 dflash2 attention differed from CPU softmax reference");

        if (host_nax) {
            const auto nax = run_attn(full_owned, true);
            const uint64_t expected_nax_dispatches =
                (ac.kv_heads == 8u || (ac.kv_heads == 2u && ac.rows == 8u && ac.cache_len >= 256u)) ? 2u : 1u;
            need(nax.attn_dispatches == expected_nax_dispatches, "Metal 4 NAX dflash2 attention dispatch count mismatch");
            need(m32.q_bf16 == nax.q_bf16 && m32.rk_bf16 == nax.rk_bf16 && m32.rv_bf16 == nax.rv_bf16,
                 "Metal 3.2 ushort BF16 bit-cast helpers produced different BF16 bits from Metal 4");
            need(nmse_f32(m32.out, nax.out) <= 1e-7, "Metal 3.2 dflash2 attention diverged from Metal 4 NAX");
        }
    }

    // NaN propagation check on Metal 3.2 non-causal dflash2_noncausal_attention (both rows=8 and rows=16).
    for (const uint32_t rows : {8u, 16u}) {
        MetalGraph g_m32(isolated_owned, 64ull << 20);
        g_m32.prepare_dflash2();
        Arena a(g_m32);
        std::vector<uint16_t> q_nan(32ull * rows * dim, f32_to_bf16(0.5f));
        q_nan[0] = 0x7fc0u;
        const auto q = a.upload(std::as_bytes(std::span(q_nan)));
        const auto rk = a.zeros(8ull * window * dim * sizeof(uint16_t));
        const auto rv = a.zeros(8ull * window * dim * sizeof(uint16_t));
        const auto qk = a.zeros(8ull * rows * dim * sizeof(uint16_t));
        const auto qv = a.zeros(8ull * rows * dim * sizeof(uint16_t));
        const auto partials = a.zeros(uint64_t(rows) * 16ull * (32ull * 128ull + 64ull) * sizeof(float));
        const auto out = a.zeros(uint64_t(rows) * 4096ull * sizeof(float));
        g_m32.begin();
        g_m32.set_dflash2_scope(true);
        g_m32.dflash2_attention(q, rk, rv, qk, qv, partials, out, 4u, window, rows, 8u);
        g_m32.set_dflash2_scope(false);
        static_cast<void>(g_m32.submit());
        std::vector<float> got(uint64_t(rows) * 4096ull);
        g_m32.read(out, std::as_writable_bytes(std::span(got)));
        need(std::isnan(got[0]), "dflash2_noncausal_attention must propagate NaN without collapsing to 0.0f");
    }

    // 6B. dflash2_dense_q8, dflash2_dense_q8_bf16in (+ BF16 NaN refusal), and dflash2_gate_up_swiglu on Metal 3.2 vs NAX.
    {
        constexpr uint32_t cols = 256u, rows = 64u;
        const auto gguf_gate = grouped_fixture::weights({8u, cols, rows, 1u, 1u, 1u, true});
        auto gguf_up = grouped_fixture::weights({8u, cols, rows, 1u, 1u, 1u, true});
        for (size_t i = 2; i < gguf_up.size(); i += 34) gguf_up[i] = std::byte(std::to_integer<uint8_t>(gguf_up[i]) ^ 0x1fu);
        std::vector<float> gate_ref(uint64_t(cols) * rows), up_ref(uint64_t(cols) * rows);
        dequantize(8u, gguf_gate, gate_ref);
        dequantize(8u, gguf_up, up_ref);
        std::vector<std::byte> lane_gate(gguf_gate.size()), lane_up(gguf_up.size());
        lanes::pack_rows(lanes::row_layout(8u, cols), gguf_gate, lane_gate);
        lanes::pack_rows(lanes::row_layout(8u, cols), gguf_up, lane_up);

        for (const uint32_t tokens : {1u, 8u, 16u}) {
            std::vector<uint16_t> x_bf16(uint64_t(tokens) * cols);
            std::vector<float> x_f32(uint64_t(tokens) * cols);
            for (size_t i = 0; i < x_f32.size(); ++i) {
                x_bf16[i] = f32_to_bf16(float(int((i * 11 + 3) % 43) - 21) * 0.125f);
                x_f32[i] = bf16_to_f32(x_bf16[i]);
            }

            std::vector<float> ref_lin(uint64_t(tokens) * rows), ref_sw(uint64_t(tokens) * rows);
            for (uint32_t t = 0; t < tokens; ++t) {
                for (uint32_t r = 0; r < rows; ++r) {
                    double gs = 0.0, us = 0.0;
                    for (uint32_t c = 0; c < cols; ++c) {
                        const double xv = x_f32[uint64_t(t) * cols + c];
                        gs += xv * double(gate_ref[uint64_t(r) * cols + c]);
                        us += xv * double(up_ref[uint64_t(r) * cols + c]);
                    }
                    ref_lin[uint64_t(t) * rows + r] = float(gs);
                    ref_sw[uint64_t(t) * rows + r] = silu_f32(float(gs)) * float(us);
                }
            }

            const auto run_dflash_dense = [&](const std::filesystem::path& lib, bool use_nax) {
                MetalGraph g(lib, 512ull << 20);
                need(g.supports_metal4() == use_nax, "dflash2 dense Q8 graph capability mismatch");
                if (use_nax) {
                    g.configure_verify_nax(true);
                    g.configure_verify_nax_m8(true);
                }
                g.prepare_dflash2();
                Arena a(g);
                const auto w_gate = a.upload(lane_gate);
                const auto w_up = a.upload(lane_up);
                g.register_lane_matrix(w_gate, {8u, cols, rows, 1u});
                g.register_lane_matrix(w_up, {8u, cols, rows, 1u});
                const auto vx_f32 = a.floats(x_f32);
                const auto vx_bf16 = a.upload(std::as_bytes(std::span(x_bf16)), false);
                const auto vy_q8 = a.zeros(ref_lin.size() * sizeof(float));
                const auto vy_bf16in = a.zeros(ref_lin.size() * sizeof(float));
                const auto vy_sw = a.zeros(ref_sw.size() * sizeof(float));

                g.begin();
                g.set_dflash2_scope(true);
                g.dflash2_dense_q8(w_gate,
                    {vx_f32, tokens, cols, uint64_t(cols) * sizeof(float)},
                    {vy_q8, tokens, rows, uint64_t(rows) * sizeof(float)}, false);
                g.dflash2_dense_q8_bf16in(w_gate,
                    {vx_bf16, tokens, cols, uint64_t(cols) * sizeof(uint16_t)},
                    {vy_bf16in, tokens, rows, uint64_t(rows) * sizeof(float)}, false);
                g.dflash2_gate_up_swiglu(w_gate, w_up,
                    {vx_f32, tokens, cols, uint64_t(cols) * sizeof(float)},
                    {vy_sw, tokens, rows, uint64_t(rows) * sizeof(float)}, false);
                g.set_dflash2_scope(false);
                static_cast<void>(g.submit());

                std::vector<float> got_q8(ref_lin.size()), got_bf16in(ref_lin.size()), got_sw(ref_sw.size());
                g.read(vy_q8, std::as_writable_bytes(std::span(got_q8)));
                g.read(vy_bf16in, std::as_writable_bytes(std::span(got_bf16in)));
                g.read(vy_sw, std::as_writable_bytes(std::span(got_sw)));

                if (!use_nax) {
                    // Verify Metal 3.2 dflash2_dense_q8_bf16in refuses non-finite BF16 input via GPU error flag.
                    auto bad_bf16 = x_bf16;
                    bad_bf16[cols / 2u] = 0x7fc0u;
                    g.write(vx_bf16, std::as_bytes(std::span(bad_bf16)));
                    refuses([&] {
                        struct ScopeGuard {
                            MetalGraph& graph;
                            ~ScopeGuard() { try { graph.set_dflash2_scope(false); } catch (...) {} }
                        } sg{g};
                        g.begin();
                        g.set_dflash2_scope(true);
                        g.dflash2_dense_q8_bf16in(w_gate,
                            {vx_bf16, tokens, cols, uint64_t(cols) * sizeof(uint16_t)},
                            {vy_bf16in, tokens, rows, uint64_t(rows) * sizeof(float)}, false);
                        static_cast<void>(g.submit());
                    }, "Metal 3.2 dflash2_dense_q8_bf16in must refuse non-finite BF16 input");
                }
                return std::tuple{std::move(got_q8), std::move(got_bf16in), std::move(got_sw)};
            };

            const auto [m32_q8, m32_bf16in, m32_sw] = run_dflash_dense(isolated_owned, false);
            need(nmse_f32(m32_q8, ref_lin) <= 1e-10, "Metal 3.2 dflash2_dense_q8 NMSE exceeded 1e-10");
            need(nmse_f32(m32_bf16in, ref_lin) <= 1e-10, "Metal 3.2 dflash2_dense_q8_bf16in NMSE exceeded 1e-10");
            need(m32_q8 == m32_bf16in, "Metal 3.2 dflash2_dense_q8_bf16in differed from exact BF16-as-F32 dflash2_dense_q8");
            need(nmse_f32(m32_sw, ref_sw) <= 1e-9, "Metal 3.2 dflash2_gate_up_swiglu NMSE exceeded 1e-9");

            if (host_nax) {
                const auto [nax_q8, nax_bf16in, nax_sw] = run_dflash_dense(full_owned, true);
                need(nmse_f32(m32_q8, nax_q8) <= 2e-4, "Metal 3.2 dflash2_dense_q8 diverged from Metal 4 NAX");
                need(nmse_f32(m32_bf16in, nax_bf16in) <= 2e-4, "Metal 3.2 dflash2_dense_q8_bf16in diverged from Metal 4 NAX");
                need(nmse_f32(m32_sw, nax_sw) <= 3e-4, "Metal 3.2 dflash2_gate_up_swiglu diverged from Metal 4 NAX");
            }
        }
    }
    std::cout << "PASS Metal 3.2 dflash2 (causal Qwen4 & non-causal Flash-Next attention, dense_q8, bf16in, SwiGLU)\n";
}

// Helper to write a compact synthetic DFlash2DraftModel directory (config.json + model.safetensors)
// supporting either Qwen4 causal (2048/6144/16/2) or Flash-Next non-causal (2560/7680/32/8).
void write_synthetic_dflash2_checkpoint(const std::filesystem::path& dir, bool qwen4_causal) {
    const uint32_t hidden = qwen4_causal ? 2048u : 2560u;
    const uint32_t inter = qwen4_causal ? 6144u : 7680u;
    const uint32_t q_heads = qwen4_causal ? 16u : 32u;
    const uint32_t kv_heads = qwen4_causal ? 2u : 8u;
    const char* layers_json = qwen4_causal ? "[19, 23, 27, 31, 35]" : "[5, 15, 25, 35, 45]";

    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
        << "  \"is_causal\": " << (qwen4_causal ? "true" : "false") << ",\n"
        << "  \"attention_bias\": false,\n"
        << "  \"hidden_act\": \"silu\",\n"
        << "  \"hidden_size\": " << hidden << ",\n"
        << "  \"intermediate_size\": " << inter << ",\n"
        << "  \"num_hidden_layers\": 5,\n"
        << "  \"num_attention_heads\": " << q_heads << ",\n"
        << "  \"num_key_value_heads\": " << kv_heads << ",\n"
        << "  \"head_dim\": 128,\n"
        << "  \"sliding_window\": 2048,\n"
        << "  \"vocab_size\": 248320,\n"
        << "  \"rms_norm_eps\": 1e-6,\n"
        << "  \"rope_parameters\": {\"rope_theta\": 10000.0},\n"
        << "  \"dflash_config\": {\n"
        << "    \"block_size\": 8,\n"
        << "    \"conv_group_size\": 16,\n"
        << "    \"conv_kernel_size\": 2,\n"
        << "    \"selector_rank\": 256,\n"
        << "    \"selector_top_k\": 16,\n"
        << "    \"mask_token_id\": 248077,\n"
        << "    \"target_layer_ids\": " << layers_json << "\n"
        << "  }\n"
        << "}\n";
    const std::string cfg_s = cfg.str();
    write_all_fd(dir / "config.json", std::as_bytes(std::span(cfg_s)));

    // Compact shared-arena safetensors payload:
    // [0, 65536) holds positive norm gains around 1.0f; [65536, total_bytes) holds deterministic small zero-mean BF16 weights.
    constexpr uint64_t norm_region_bytes = 65536ull;
    constexpr uint64_t weight_arena_bytes = 132ull << 20; // Covers 248320*256*2 = 127.14 MiB + per-tensor shifts.
    const uint64_t total_payload_bytes = norm_region_bytes + weight_arena_bytes;
    std::vector<uint16_t> payload(total_payload_bytes / sizeof(uint16_t));
    for (size_t i = 0; i < norm_region_bytes / 2u; ++i) {
        payload[i] = f32_to_bf16(1.0f + float(int(i % 7u) - 3) * 0.03125f);
    }
    uint32_t rng = qwen4_causal ? 0x13579bdfu : 0x2468ace0u;
    for (size_t i = norm_region_bytes / 2u; i < payload.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        payload[i] = f32_to_bf16(float(int((rng >> 18) % 31u) - 15) * (1.0f / 256.0f));
    }

    struct Entry {
        std::string name;
        std::vector<uint64_t> shape;
        uint64_t begin = 0;
        uint64_t end = 0;
    };
    std::vector<Entry> entries;
    uint64_t norm_cursor = 0;
    uint64_t weight_idx = 0;
    const auto add_norm = [&](std::string name, std::initializer_list<uint64_t> shape) {
        uint64_t elems = 1;
        for (uint64_t d : shape) elems *= d;
        const uint64_t bytes = elems * 2ull;
        const uint64_t begin = norm_cursor;
        norm_cursor += bytes;
        need(norm_cursor <= norm_region_bytes, "norm region overflow in synthetic DFlash2 checkpoint");
        entries.push_back({std::move(name), std::vector<uint64_t>(shape), begin, begin + bytes});
    };
    const auto add_weight = [&](std::string name, std::initializer_list<uint64_t> shape) {
        uint64_t elems = 1;
        for (uint64_t d : shape) elems *= d;
        const uint64_t bytes = elems * 2ull;
        const uint64_t begin = norm_region_bytes + (weight_idx * 4096ull);
        ++weight_idx;
        need(begin + bytes <= total_payload_bytes, "weight arena overflow in synthetic DFlash2 checkpoint");
        entries.push_back({std::move(name), std::vector<uint64_t>(shape), begin, begin + bytes});
    };

    add_weight("fc.weight", {hidden, 5ull * hidden});
    add_norm("hidden_norm.weight", {hidden});
    add_norm("norm.weight", {hidden});
    add_weight("candidate_selector.hidden_projection.weight", {256ull, hidden});
    add_weight("candidate_selector.predecessor_codebook", {248320ull, 256ull});
    add_weight("candidate_selector.successor_codebook", {248320ull, 256ull});
    for (uint32_t l = 0; l < 5u; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_norm(p + "input_layernorm.weight", {hidden});
        add_weight(p + "attention_conv.base_kernel", {2ull, 2ull, hidden});
        add_weight(p + "attention_conv.kernel_projection.weight", {hidden / 4u, hidden});
        add_weight(p + "self_attn.q_proj.weight", {uint64_t(q_heads) * 128ull, hidden});
        add_weight(p + "self_attn.k_proj.weight", {uint64_t(kv_heads) * 128ull, hidden});
        add_weight(p + "self_attn.v_proj.weight", {uint64_t(kv_heads) * 128ull, hidden});
        add_norm(p + "self_attn.q_norm.weight", {128ull});
        add_norm(p + "self_attn.k_norm.weight", {128ull});
        add_weight(p + "self_attn.o_proj.weight", {hidden, uint64_t(q_heads) * 128ull});
        add_norm(p + "post_attention_layernorm.weight", {hidden});
        add_weight(p + "mlp_conv.base_kernel", {2ull, 2ull, hidden});
        add_weight(p + "mlp_conv.kernel_projection.weight", {hidden / 4u, hidden});
        add_weight(p + "mlp.gate_proj.weight", {inter, hidden});
        add_weight(p + "mlp.up_proj.weight", {inter, hidden});
        add_weight(p + "mlp.down_proj.weight", {hidden, inter});
    }

    std::ostringstream hdr;
    hdr << "{";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i) hdr << ",";
        hdr << "\"" << entries[i].name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < entries[i].shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << entries[i].shape[d];
        }
        hdr << "],\"data_offsets\":[" << entries[i].begin << "," << entries[i].end << "]}";
    }
    hdr << "}";
    std::string hdr_s = hdr.str();
    while ((hdr_s.size() % 8u) != 0u) hdr_s.push_back(' ');

    const auto st_path = dir / "model.safetensors";
    const int fd = ::open(st_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) throw FormatError("failed to create synthetic model.safetensors");
    const uint64_t hdr_len = hdr_s.size();
    const auto write_span = [&](const void* ptr, size_t len) {
        const auto* p = static_cast<const std::byte*>(ptr);
        for (size_t at = 0; at < len;) {
            const ssize_t n = ::write(fd, p + at, len - at);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                ::close(fd);
                throw FormatError("failed writing synthetic model.safetensors");
            }
            at += size_t(n);
        }
    };
    write_span(&hdr_len, sizeof(hdr_len));
    write_span(hdr_s.data(), hdr_s.size());
    write_span(payload.data(), payload.size() * sizeof(uint16_t));
    ::close(fd);
}

// 7A. End-to-end synthetic DFlash2Drafter round (both Qwen4 causal and Flash-Next non-causal)
//     comparing pure Metal 3.2 (isolated tokspur-owned.metallib) against Metal 4 NAX.
void test_end_to_end_dflash2_drafter(const std::filesystem::path& full_owned,
                                     const std::filesystem::path& isolated_owned,
                                     bool host_nax) {
    for (const bool qwen4_causal : {true, false}) {
        TempDir dir(qwen4_causal ? "tokspur_m32_dflash2_qwen4" : "tokspur_m32_dflash2_flash");
        write_synthetic_dflash2_checkpoint(dir.path, qwen4_causal);

        const uint32_t hidden = qwen4_causal ? 2048u : 2560u;
        constexpr uint32_t vocab = 248320u, slice_vocab = 256u, context_rows = 20u;
        const uint64_t row_bytes = uint64_t(hidden / 32u) * 34ull;
        // Populate the active 256-token slice with independent LCG Q8_0 rows and 8 higher-gain candidate rows
        // (mimicking a trained output head with separated plausible tokens rather than 256 near-tied white-noise rows).
        std::vector<std::byte> first_256_q8(uint64_t(slice_vocab) * row_bytes);
        for (uint32_t tok = 0; tok < slice_vocab; ++tok) {
            const uint16_t scale_f16 = ((tok % 31u) == 13u) ? 0x2100u : 0x1c00u;
            uint32_t wrng = 0x9e3779b9u ^ (tok * 2654435761u);
            for (uint32_t b = 0; b < hidden / 32u; ++b) {
                std::byte* blk = first_256_q8.data() + uint64_t(tok) * row_bytes + uint64_t(b) * 34ull;
                std::memcpy(blk, &scale_f16, 2);
                for (uint32_t j = 0; j < 32u; ++j) {
                    wrng = wrng * 1664525u + 1013904223u;
                    const int8_t q = int8_t(int((wrng >> 20) % 199u) - 99);
                    blk[2u + j] = static_cast<std::byte>(q);
                }
            }
        }

        std::vector<uint16_t> tap_bf16(uint64_t(context_rows) * 5ull * hidden);
        for (size_t i = 0; i < tap_bf16.size(); ++i) {
            tap_bf16[i] = f32_to_bf16(float(int((i * 17 + 9) % 53) - 26) * 0.03125f);
        }
        std::vector<float> anchor_row(hidden);
        for (uint32_t c = 0; c < hidden; ++c) anchor_row[c] = float(int((c * 11 + 5) % 37) - 18) * 0.0625f;

        const auto embed_fn = [hidden](uint32_t token_id, std::span<float> dst) {
            for (uint32_t c = 0; c < hidden; ++c) {
                dst[c] = float(int(((token_id * 19u + c * 7u) % 43u)) - 21) * 0.03125f;
            }
        };

        const auto run_drafter = [&](const std::filesystem::path& lib, bool use_nax, bool use_m8) -> DFlash2DraftResult {
            MetalGraph g(lib, 2ull << 30);
            need(g.supports_metal4() == use_nax, "DFlash2Drafter graph capability mismatch");
            g.configure_q8_tile64_cache(false);
            g.configure_prefill_dense_f32(true);
            g.configure_prefill_grouped_f32(true);
            if (use_nax) {
                if (use_m8) {
                    g.configure_prefill_dense_nax(true);
                    g.configure_verify_nax(true, qwen4_causal);
                    g.configure_verify_nax_m8(true);
                } else {
                    g.configure_prefill_dense_staged_f32(true);
                }
            } else {
                g.configure_prefill_dense_staged_f32(true);
            }
            std::vector<std::byte> full_out_q8(uint64_t(vocab) * row_bytes, std::byte{0});
            std::memcpy(full_out_q8.data(), first_256_q8.data(), first_256_q8.size());
            const auto borrowed_out = g.upload(full_out_q8, "synthetic dflash2 borrowed output", /*immutable=*/true);
            full_out_q8.clear();
            full_out_q8.shrink_to_fit();
            g.register_q8_matrix(borrowed_out, hidden, vocab);

            const auto tap_gpu = g.upload(std::as_bytes(std::span(tap_bf16)), "synthetic dflash2 bf16 tap");
            DFlash2DraftResult draft{};
            {
                DFlash2Drafter drafter(g, dir.path, borrowed_out, 512u, embed_fn,
                                       DFlash2Precision::q8_0, /*defer_context=*/false,
                                       /*bind_checkpoint_identity=*/false, 8192u,
                                       DFlash2TapDtype::bf16, DFlash2ProposalSchedule::stock);
                drafter.configure_draft_vocab_slice(slice_vocab);
                const auto commit_batch = drafter.commit_context(tap_gpu, context_rows, 0u);
                need(commit_batch.dispatches > 0u && drafter.context_len() == context_rows,
                     "DFlash2Drafter commit_context failed to advance context_len");
                SamplingPolicy greedy{};
                greedy.temperature = 0.0;
                SamplingRng rng(0x123456789abcdef0ull);
                draft = drafter.draft_block(7u, context_rows, 3u, anchor_row, greedy, rng, /*adaptive_budget=*/false, 8u);
            }
            g.release(tap_gpu);
            g.release(borrowed_out);
            return draft;
        };

        const auto draft_m32 = run_drafter(isolated_owned, false, false);
        need(draft_m32.count == 7u && draft_m32.batch.dispatches > 0u, "Metal 3.2 DFlash2Drafter did not produce 7 proposals");
        for (uint32_t i = 0; i < 7u; ++i) {
            need(draft_m32.proposals[i].selected < slice_vocab, "Metal 3.2 DFlash2Drafter proposed token outside slice");
            need(std::isfinite(draft_m32.confidences[i]) && draft_m32.confidences[i] >= 0.0f && draft_m32.confidences[i] <= 1.0f,
                 "Metal 3.2 DFlash2Drafter produced invalid confidence");
        }
        if (host_nax) {
            const auto draft_nax_fp32_dense = run_drafter(full_owned, true, false);
            const auto draft_nax_m8 = run_drafter(full_owned, true, true);
            need(draft_nax_fp32_dense.count == 7u && draft_nax_m8.count == 7u,
                 "Metal 4 NAX DFlash2Drafter did not produce 7 proposals");
            for (uint32_t i = 0; i < 7u; ++i) {
                need(draft_m32.proposals[i].selected == draft_nax_fp32_dense.proposals[i].selected,
                     "Metal 3.2 DFlash2Drafter greedy proposal diverged from Metal 4 NAX attention");
                need(std::fabs(draft_m32.confidences[i] - draft_nax_fp32_dense.confidences[i]) <= 2e-2f,
                     "Metal 3.2 DFlash2Drafter confidence diverged from Metal 4 NAX attention");
                need(draft_m32.proposals[i].selected == draft_nax_m8.proposals[i].selected,
                     "Metal 3.2 DFlash2Drafter greedy proposal diverged from Metal 4 NAX M8 dense");
                need(std::fabs(draft_m32.confidences[i] - draft_nax_m8.confidences[i]) <= 0.30f,
                     "Metal 3.2 DFlash2Drafter confidence diverged from Metal 4 NAX M8 dense");
            }
        }
    }
    std::cout << "PASS Metal 3.2 end-to-end DFlash2Drafter (Qwen4 causal & Flash-Next non-causal) parity vs Metal 4 NAX\n";
}

// Mirror the parent's exact projection boundaries on an independent drafter.
// The reference consumes its checkpoint. The live parent must survive two
// siblings overwriting their own windows and controller state.
void test_dflash2_live_prompt(MetalGraph& g, DFlash2Drafter& live, DFlash2Drafter& solo,
                              GpuView clean, GpuView poison, std::span<const float> anchor_row) {
    const auto image = [](DFlash2Drafter& d) {
        std::vector<std::byte> result(d.ssd_cache_bytes());
        need(d.ring_window_clean() && d.read_ssd_cache_span(0, result), "dirty live DFlash2 image");
        return result;
    };
    need(solo.context_len() == 2049, "missing wrapped DFlash2 seed");
    const auto seed = image(solo);
    for (auto* d : {&live, &solo}) {
        d->reset();
        d->prepare_prefill_point(d->prefill_point_bytes());
    }
    const auto budget = live.live_lane_bytes(3);
    const auto before = g.memory().live_bytes;
    refuses([&] { (void)live.prepare_live_lanes(3, budget - 1); }, "DFlash2 underfunded live snapshots");
    need(g.memory().live_bytes == before, "DFlash2 rejected budget allocated Metal views");
    need(live.prepare_live_lanes(3, budget) <= budget, "DFlash2 live charge escaped budget");
    const auto bytes = g.memory().live_bytes;
    constexpr uint32_t parent = 2;
    const std::array<float, 7> confidence{.2f, .4f, .5f, .6f, .7f, .8f, .9f};
    live.select_live_lane(parent);
    static_cast<void>(live.begin_prefill_point(9, 16));
    live.select_live_lane(0);
    refuses([&] { (void)live.inherit_live_prompt(parent, 9); }, "DFlash2 fork used an unsealed prompt");
    for (const uint32_t base : {0u, 2049u}) {
        const uint32_t cut = base + 9, end = base + 16;
        live.select_live_lane(parent);
        for (auto* d : {&live, &solo}) {
            d->reset();
            if (base) need(d->write_ssd_cache_span(1, 2048, 0, seed), "wrapped live prompt seed");
            d->observe_verify_round(confidence, 8, 7, 5.0);
            static_cast<void>(d->begin_prefill_point(cut, end));
            static_cast<void>(d->commit_context(clean, 16, base));
            need(d->prefill_point_position() == cut, "missing DFlash2 prompt marker");
        }
        need(solo.restore_prefill_point() == cut, "missing isolated DFlash2 marker");
        const auto expected = image(solo);
        live.reset_controller_state();
        static_cast<void>(live.commit_context(poison, 13, end));
        const auto advanced = image(live);
        for (uint32_t child : {0u, 1u}) {
            live.select_live_lane(child);
            live.reset();
            const auto inherit = [&](uint32_t slot, uint32_t at) {
                return live.inherit_live_prompt(slot, at);
            };
            refuses([&] { (void)inherit(child, cut); }, "DFlash2 admitted a self-fork");
            refuses([&] { (void)inherit(3, cut); }, "DFlash2 admitted an invalid parent lane");
            refuses([&] { (void)inherit(parent, cut + 1); }, "DFlash2 admitted the wrong cut");
            need(!live.context_len() && live.ring_window_clean(), "rejected fork changed DFlash2 child");
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
            const auto dispatches = g.lifetime_dispatches();
#endif
            need(inherit(parent, cut) == live.ssd_cache_bytes(live.sliding_window()),
                 "inherited DFlash2 copy charge");
#ifdef TOKSPUR_PRIVATE_CONCURRENT_DISPATCH
            need(g.lifetime_dispatches() == dispatches + 10, "DFlash2 fork expected five K/V copy pairs");
#endif
            need(live.context_len() == cut && !live.prefill_point_position() && image(live) == expected,
                 "inherited DFlash2 bytes differ from isolated restore");
            need(live.verify_budget().cycles() == 1 && live.verify_budget().label_count() == 7 &&
                 live.verify_budget().costs() == solo.verify_budget().costs() &&
                 live.consecutive_full_accepts() == 1 && live.optimistic_burst(),
                 "lost inherited DFlash2 controller");
            refuses([&] { (void)inherit(parent, cut); }, "DFlash2 overwrote a live child");
            live.reset_controller_state();
            static_cast<void>(live.commit_context(poison, 8, cut));
        }
        live.select_live_lane(parent);
        need(live.context_len() == end + 13 && !live.verify_budget().cycles() && image(live) == advanced,
             "DFlash2 child changed the live parent");
        need(live.restore_prefill_point() == cut && image(live) == expected && live.verify_budget().cycles() == 1,
             "DFlash2 child consumed the parent checkpoint");
        live.capture_live_repeat_point();
        live.select_live_lane(0);
        live.reset();
        refuses([&] { (void)live.inherit_live_prompt(parent, cut); }, "DFlash2 fork accepted a repeat point");
        need(g.memory().live_bytes == bytes, "DFlash2 prompt fork grew the Metal allocation");
    }
    live.select_live_lane(parent);
    live.reset();
    need(live.write_ssd_cache_span(0, 2048, 0, seed), "live document seed");
    live.observe_verify_round(confidence, 8, 7, 5.0);
    const auto document = image(live);
    static_cast<void>(live.begin_prefill_point(2057, 2064));
    live.capture_live_page();
    refuses([&] { live.capture_live_page(); }, "overwrote a reserved document checkpoint");
    static_cast<void>(live.commit_context(clean, 16, 2048));
    need(live.prefill_point_position() == 2057, "document capture displaced header marker");
    const auto source = image(live);
    live.select_live_lane(0);
    live.reset();
    need(live.restore_live_page() == 2048 && image(live) == document &&
         live.verify_budget().label_count() == 7 && live.consecutive_full_accepts() == 1,
         "foreign document missed ring or controller");
    refuses([&] { live.capture_live_page(); }, "overwrote foreign document");
    static_cast<void>(live.commit_context(poison, 13, 2048));
    live.select_live_lane(parent);
    need(live.prefill_point_position() == 2057 && image(live) == source,
         "foreign restore changed original marker or ring");
    live.reset();
    need(live.live_page_position() == 2048, "recycling source revoked a shared page");
    for (int i = 0; i < 2; ++i) {
        live.set_verify_budget({});
        need(live.restore_live_page() == 2048 && image(live) == document &&
             !live.prefill_point_position() && live.verify_budget().cycles() == 1 &&
             live.verify_budget().label_count() == 7 && live.consecutive_full_accepts() == 1,
             "document restore changed DFlash2 ring or controller");
        static_cast<void>(live.commit_context(poison, 13, 2048));
    }
    live.reset();
    live.select_live_lane(0);
    need(live.restore_live_page() == 2048 && image(live) == document, "lost detached document");
    live.discard_live_page();
    refuses([&] { (void)live.restore_live_page(); }, "restored a discarded document");
    live.capture_live_page();
    live.discard_live_page();
    need(!live.live_page_position() && g.memory().live_bytes == bytes, "live document leak");

    // Compare snapshot-time materialization with an ordinary inline draft.
    // Keep the pre-header checkpoint alive across both sibling restores.
    constexpr uint32_t marker = 2057, prompt = 2064, latest = prompt + 5;
    live.select_live_lane(parent);
    for (auto* d : {&live, &solo}) {
        d->reset();
        need(d->write_ssd_cache_span(1, 2048, 0, seed), "wrapped DFlash2 latest seed");
        static_cast<void>(d->begin_prefill_point(marker, prompt));
        static_cast<void>(d->commit_context(clean, 15, 2049));
    }
    live.capture_live_latest_point();
    need(live.live_latest_point_position() == prompt, "missing materialized latest frontier");
    for (auto* d : {&live, &solo}) {
        d->stage_context_commit(poison, 5, prompt);
        d->observe_verify_round(confidence, 8, 7, 5.0);
    }
    live.capture_live_latest_point();
    need(!live.deferred_context_rows() && solo.deferred_context_rows() == 5 &&
         live.live_latest_point_position() == latest && live.prefill_point_position() == marker &&
         live.context_len() == latest, "latest capture moved the frontier or displaced the prompt");
    SamplingPolicy greedy{};
    greedy.temperature = 0;
    const SamplingRng rng(0x55aa1234deadbeefull);
    const auto a = live.draft_block(7, latest, 3, anchor_row, greedy, rng, false);
    const auto b = solo.draft_block(7, latest, 3, anchor_row, greedy, rng, false);
    need(a.count == 7 && b.count == a.count, "latest capture changed draft depth");
    for (uint32_t i = 0; i < a.count; ++i) {
        need(a.proposals[i].selected == b.proposals[i].selected && a.confidences[i] == b.confidences[i],
             "latest capture changed parent continuation");
    }
    const auto snapshot = image(solo);
    need(image(live) == snapshot && live.verify_budget().costs() == solo.verify_budget().costs(),
         "latest materialization changed parent ring or controller");
    const auto costs = solo.verify_budget().costs();
    need(solo.restore_prefill_point() == marker, "isolated DFlash2 prompt lost");
    const auto original = image(solo);
    live.reset_controller_state();
    static_cast<void>(live.commit_context(clean, 13, latest));
    const auto continuation = image(live);
    for (uint32_t child : {0u, 1u}) {
        live.select_live_lane(child);
        live.reset();
        refuses([&] { (void)live.inherit_live_prompt(parent, prompt, true); }, "obsolete latest accepted");
        refuses([&] { (void)live.inherit_live_prompt(parent, latest); }, "latest used as prompt");
        need(live.inherit_live_prompt(parent, latest, true) == live.ssd_cache_bytes(live.sliding_window()) &&
             image(live) == snapshot && !live.deferred_context_rows() && !live.live_latest_point_position() &&
             live.verify_budget().costs() == costs && live.verify_budget().label_count() == 7 &&
             live.consecutive_full_accepts() == 1, "latest sibling missed draft state");
        static_cast<void>(live.commit_context(poison, 8, latest));
    }
    live.select_live_lane(parent);
    need(live.live_latest_point_position() == latest && image(live) == continuation &&
         live.restore_prefill_point() == marker && image(live) == original &&
         !live.live_latest_point_position(), "latest sibling damaged parent or prompt");
    live.reset();
    refuses([&] { live.capture_live_latest_point(); }, "empty slot captured latest");
    live.select_live_lane(0);
    live.reset();
    refuses([&] { (void)live.inherit_live_prompt(parent, latest, true); }, "released latest accepted");
    need(g.memory().live_bytes == bytes, "latest grew the DFlash2 Metal allocation");
}

// 7A-2. Hardware checkpoint & failure-transaction regressions (#126 / #133 / #136):
//   - Full-2048-slot-poisoned partial & wrapped V-cache restores across 2-head (Qwen4) and 8-head (Flash-Next),
//     lengths {1, 512, 2047, 2048, 2049}, and Metal 3.2 / NAX / NAX M8.
//   - P0 wrapped FLT_MAX failed GPU submit across direct, deferred flush, and inline draft_block paths.
//   - P1 transactional multi-span write_ssd_cache_span (ordered, skipped hole, duplicate, empty trailer, same-length tail)
//     and restore_shared_prefix_checkpoint rollback preserving all five DFlash2ControllerState fields.
//   - P1 low-confidence Qwen4 M8 optimistic_burst_ restore determinism (width, laws, RNG words, selected tokens).
//   - P2 dirty wrapped draft_block refusal, skipped-interval valid prefix retention, sealed execution config, and
//     4,096-row prompt-vocabulary overflow fallback.
void test_dflash2_checkpoint_and_failure_transactions(const std::filesystem::path& full_owned,
                                                      const std::filesystem::path& isolated_owned,
                                                      bool host_nax) {
    const auto expect_throw = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        need(threw, msg);
    };

    // 1. 2-head / 8-head full-2048-slot-poisoned partial & wrapped restores across Metal 3.2, NAX, and NAX M8.
    for (const bool qwen4_causal : {true, false}) {
        TempDir dir(qwen4_causal ? "tokspur_ckpt_m32_qwen4" : "tokspur_ckpt_m32_flash");
        write_synthetic_dflash2_checkpoint(dir.path, qwen4_causal);
        const uint32_t hidden = qwen4_causal ? 2048u : 2560u;
        constexpr uint32_t vocab = 248320u, slice_vocab = 256u;
        const uint64_t row_bytes = uint64_t(hidden / 32u) * 34ull;

        std::vector<std::byte> first_256_q8(uint64_t(slice_vocab) * row_bytes);
        for (uint32_t tok = 0; tok < slice_vocab; ++tok) {
            const uint16_t scale_f16 = ((tok % 29u) == 7u) ? 0x2200u : 0x1b00u;
            uint32_t wrng = 0x85ebca6bu ^ (tok * 2246822519u);
            for (uint32_t b = 0; b < hidden / 32u; ++b) {
                std::byte* blk = first_256_q8.data() + uint64_t(tok) * row_bytes + uint64_t(b) * 34ull;
                std::memcpy(blk, &scale_f16, 2);
                for (uint32_t j = 0; j < 32u; ++j) {
                    wrng = wrng * 1664525u + 1013904223u;
                    blk[2u + j] = static_cast<std::byte>(int8_t(int((wrng >> 20) % 199u) - 99));
                }
            }
        }

        constexpr uint32_t kChunk = 512u;
        std::vector<uint16_t> clean_tap_bf16(uint64_t(kChunk) * 5ull * hidden);
        std::vector<uint16_t> poison_tap_bf16(uint64_t(kChunk) * 5ull * hidden);
        for (size_t i = 0; i < clean_tap_bf16.size(); ++i) {
            clean_tap_bf16[i] = f32_to_bf16(float(int((i * 19 + 5) % 61) - 30) * 0.03125f);
            poison_tap_bf16[i] = f32_to_bf16(float(int((i * 37 + 17) % 83) - 41) * 0.25f + 1.5f);
        }
        std::vector<float> anchor_row(hidden);
        for (uint32_t c = 0; c < hidden; ++c) anchor_row[c] = float(int((c * 13 + 7) % 41) - 20) * 0.0625f;
        const auto embed_fn = [hidden](uint32_t token_id, std::span<float> dst) {
            for (uint32_t c = 0; c < hidden; ++c) {
                dst[c] = float(int(((token_id * 23u + c * 7u) % 47u)) - 23) * 0.03125f;
            }
        };

        for (int mode = 0; mode < 3; ++mode) {
            if (mode > 0 && !host_nax) continue;
            const auto& lib = (mode == 0) ? isolated_owned : full_owned;
            MetalGraph g(lib, 4ull << 30);
            g.configure_q8_tile64_cache(false);
            g.configure_prefill_dense_f32(true);
            g.configure_prefill_grouped_f32(true);
            if (mode == 2) {
                g.configure_prefill_dense_nax(true);
                g.configure_verify_nax(true, qwen4_causal);
                g.configure_verify_nax_m8(true);
            } else {
                g.configure_prefill_dense_staged_f32(true);
            }
            std::vector<std::byte> full_out_q8(uint64_t(vocab) * row_bytes, std::byte{0});
            std::memcpy(full_out_q8.data(), first_256_q8.data(), first_256_q8.size());
            const auto borrowed_out = g.upload(full_out_q8, "ckpt test borrowed output", /*immutable=*/true);
            full_out_q8.clear();
            full_out_q8.shrink_to_fit();
            g.register_q8_matrix(borrowed_out, hidden, vocab);

            const auto clean_gpu = g.upload(std::as_bytes(std::span(clean_tap_bf16)), "ckpt clean tap");
            const auto poison_gpu = g.upload(std::as_bytes(std::span(poison_tap_bf16)), "ckpt poison tap");
            {
                DFlash2Drafter src(g, dir.path, borrowed_out, 512u, embed_fn,
                                   DFlash2Precision::q8_0, /*defer_context=*/true,
                                   /*bind_checkpoint_identity=*/true, 8192u,
                                   DFlash2TapDtype::bf16, DFlash2ProposalSchedule::stock);
                DFlash2Drafter dst(g, dir.path, borrowed_out, 512u, embed_fn,
                                   DFlash2Precision::q8_0, /*defer_context=*/true,
                                   /*bind_checkpoint_identity=*/true, 8192u,
                                   DFlash2TapDtype::bf16, DFlash2ProposalSchedule::stock);
                src.configure_draft_vocab_slice(slice_vocab);
                dst.configure_draft_vocab_slice(slice_vocab);

                SamplingPolicy greedy{};
                greedy.temperature = 0.0;
                const SamplingRng rng(0x55aa1234deadbeefull);

                uint32_t cur_pos = 0u;
                for (const uint32_t target_len : {1u, 512u, 2047u, 2048u, 2049u}) {
                    while (cur_pos < target_len) {
                        const uint32_t step = std::min<uint32_t>(kChunk, target_len - cur_pos);
                        static_cast<void>(src.commit_context(clean_gpu, step, cur_pos));
                        cur_pos += step;
                    }
                    need(src.context_len() == target_len && src.ring_window_clean(),
                         "src ring window unexpectedly dirty after sequential commit");
                    const auto ref_draft = src.draft_block(7u, target_len, 3u, anchor_row, greedy, rng, /*adaptive_budget=*/false, 8u);
                    std::vector<std::byte> snap(src.ssd_cache_bytes());
                    need(src.read_ssd_cache_span(0u, snap), "src read_ssd_cache_span failed");

                    // Poison all 2,048 physical slots of dst before restoring!
                    dst.reset();
                    for (uint32_t p = 0u; p < 2048u; p += kChunk) {
                        static_cast<void>(dst.commit_context(poison_gpu, kChunk, p));
                    }
                    need(dst.write_ssd_cache_span(src.first_absolute_position(), src.cache_rows(), 0u, snap),
                         "dst write_ssd_cache_span into poisoned 2048-slot ring failed");
                    need(dst.context_len() == target_len && dst.ring_window_clean(),
                         "dst ring_window_clean false after complete restore");

                    std::vector<std::byte> got_snap(dst.ssd_cache_bytes());
                    need(dst.read_ssd_cache_span(0u, got_snap) && got_snap == snap,
                         "dst restored K/V ring bytes diverged from src snapshot");
                    const auto got_draft = dst.draft_block(7u, target_len, 3u, anchor_row, greedy, rng, /*adaptive_budget=*/false, 8u);
                    need(got_draft.count == 7u && ref_draft.count == 7u, "restored draft count mismatch");
                    for (uint32_t i = 0; i < 7u; ++i) {
                        need(got_draft.proposals[i].selected == ref_draft.proposals[i].selected &&
                             got_draft.confidences[i] == ref_draft.confidences[i],
                             "poisoned partial/wrapped restore changed greedy draft output");
                    }
                }
                test_dflash2_live_prompt(g, src, dst, clean_gpu, poison_gpu, anchor_row);
            }
            g.release(poison_gpu);
            g.release(clean_gpu);
            g.release(borrowed_out);
        }
    }

    // 2. P0 wrapped FLT_MAX failed GPU write, P1 transactional restore cursor + rollback + controller symmetry,
    //    and P2 dirty draft refusal + skipped-interval valid prefix retention + sealed execution configuration.
    {
        TempDir q4_dir("tokspur_p0_p1_p2_qwen4");
        write_synthetic_dflash2_checkpoint(q4_dir.path, /*qwen4_causal=*/true);
        constexpr uint32_t hidden = 2048u, vocab = 248320u, slice_vocab = 256u;
        const uint64_t row_bytes = uint64_t(hidden / 32u) * 34ull;

        MetalGraph g(full_owned, 5ull << 30);
        g.configure_q8_tile64_cache(false);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        if (host_nax) {
            g.configure_prefill_dense_nax(true);
            g.configure_verify_nax(true, /*qwen4=*/true);
            g.configure_verify_nax_m8(true);
        } else {
            g.configure_prefill_dense_staged_f32(true);
        }

        // Low-confidence uniform-scale output head slice so cold vs post-step optimistic_burst_ selects 8 vs <8 rows!
        std::vector<std::byte> full_out_q8(uint64_t(vocab) * row_bytes, std::byte{0});
        for (uint32_t tok = 0; tok < 53248u; ++tok) {
            constexpr uint16_t tiny_scale_f16 = 0x1000u;
            uint32_t wrng = 0xc2b2ae35u ^ (tok * 2654435761u);
            for (uint32_t b = 0; b < hidden / 32u; ++b) {
                std::byte* blk = full_out_q8.data() + uint64_t(tok) * row_bytes + uint64_t(b) * 34ull;
                std::memcpy(blk, &tiny_scale_f16, 2);
                for (uint32_t j = 0; j < 32u; ++j) {
                    wrng = wrng * 1664525u + 1013904223u;
                    blk[2u + j] = static_cast<std::byte>(int8_t(int((wrng >> 24) % 9u) - 4));
                }
            }
        }
        const auto borrowed_out = g.upload(full_out_q8, "p0_p1_p2 gguf borrowed output", /*immutable=*/true);
        full_out_q8.clear();
        full_out_q8.shrink_to_fit();
        g.register_q8_matrix(borrowed_out, hidden, vocab);

        constexpr uint32_t kChunk = 512u;
        std::vector<float> clean_f32(uint64_t(kChunk) * 5ull * hidden);
        for (size_t i = 0; i < clean_f32.size(); ++i) {
            clean_f32[i] = float(int((i * 17 + 3) % 59) - 29) * 0.03125f;
        }
        std::vector<float> bad6_f32(6ull * 5ull * hidden);
        for (size_t i = 0; i < 5ull * 5ull * hidden; ++i) {
            bad6_f32[i] = float(int((i * 13 + 1) % 31) - 15) * 0.03125f;
        }
        for (size_t i = 5ull * 5ull * hidden; i < 6ull * 5ull * hidden; ++i) {
            bad6_f32[i] = std::numeric_limits<float>::max(); // Finite FLT_MAX passes finite_bits, overflows projection!
        }

        const auto clean_gpu = g.upload(std::as_bytes(std::span(clean_f32)), "p0 clean f32 tap");
        const auto bad6_gpu = g.upload(std::as_bytes(std::span(bad6_f32)), "p0 flt_max 6-row tap");

        std::vector<float> anchor_row(hidden);
        for (uint32_t c = 0; c < hidden; ++c) anchor_row[c] = float(int((c * 11 + 5) % 37) - 18) * 0.0625f;
        const auto embed_fn = [](uint32_t token_id, std::span<float> dst) {
            for (size_t c = 0; c < dst.size(); ++c) {
                dst[c] = float(int(((token_id * 19u + uint32_t(c) * 7u) % 43u)) - 21) * 0.03125f;
            }
        };

        {
            DFlash2Drafter d_direct(g, q4_dir.path, borrowed_out, 512u, embed_fn,
                                    DFlash2Precision::q8_0, /*defer_context=*/false,
                                    /*bind_checkpoint_identity=*/true, 8192u,
                                    DFlash2TapDtype::fp32, DFlash2ProposalSchedule::stock);
            DFlash2Drafter d_deferred(g, q4_dir.path, borrowed_out, 512u, embed_fn,
                                      DFlash2Precision::bf16, /*defer_context=*/true,
                                      /*bind_checkpoint_identity=*/true, 8192u,
                                      DFlash2TapDtype::fp32, DFlash2ProposalSchedule::stock);
            DFlash2Drafter d_inline(g, q4_dir.path, borrowed_out, 512u, embed_fn,
                                    DFlash2Precision::q8_0, /*defer_context=*/true,
                                    /*bind_checkpoint_identity=*/true, 8192u,
                                    DFlash2TapDtype::fp32, DFlash2ProposalSchedule::stock);
            DFlash2Drafter d_horizon(g, q4_dir.path, borrowed_out, 512u, embed_fn,
                                     DFlash2Precision::q8_0, /*defer_context=*/false,
                                     /*bind_checkpoint_identity=*/true, 8192u,
                                     DFlash2TapDtype::fp32, DFlash2ProposalSchedule::horizon);

            d_direct.configure_draft_vocab_slice(slice_vocab);
            d_deferred.configure_draft_vocab_slice(slice_vocab);
            d_inline.configure_draft_vocab_slice(slice_vocab);

            SamplingPolicy greedy{};
            greedy.temperature = 0.0;
            const SamplingRng rng(0x13572468ace0bdf1ull);

            const auto fill_to = [&](DFlash2Drafter& d, uint32_t target) {
                uint32_t pos = d.context_len();
                while (pos < target) {
                    const uint32_t step = std::min<uint32_t>(kChunk, target - pos);
                    static_cast<void>(d.commit_context(clean_gpu, step, pos));
                    pos += step;
                }
            };

            // --- P0: Failed GPU write (FLT_MAX overflow) on Direct, Deferred, and Inline paths ---
            fill_to(d_direct, 2100u);
            fill_to(d_deferred, 2100u);
            fill_to(d_inline, 2100u);
            std::vector<std::byte> saved2100(d_direct.ssd_cache_bytes());
            need(d_direct.ring_window_clean() && d_direct.read_ssd_cache_span(0u, saved2100),
                 "failed saving baseline 2100-token snapshot");
            const auto ref2100 = d_direct.draft_block(7u, 2100u, 3u, anchor_row, greedy, rng, /*adaptive_budget=*/false, 8u);

            // (a) Direct path
            expect_throw([&] { static_cast<void>(d_direct.commit_context(bad6_gpu, 6u, 2100u)); },
                         "Direct FLT_MAX commit_context did not throw non-finite GPU error");
            std::vector<std::byte> probe_buf(saved2100.size());
            need(d_direct.context_len() == 2100u && !d_direct.ring_window_clean() && !d_direct.read_ssd_cache_span(0u, probe_buf),
                 "Direct failed GPU write left corrupted wrapped ring marked clean");
            expect_throw([&] { static_cast<void>(d_direct.draft_block(7u, 2100u, 3u, anchor_row, greedy, rng, false, 8u)); },
                         "Direct failed GPU write allowed draft_block on faulted ring");
            // Partial fresh write (< 2048 rows) must NOT clear the fault latch.
            static_cast<void>(d_direct.commit_context(clean_gpu, 40u, 2100u));
            need(!d_direct.ring_window_clean() && !d_direct.read_ssd_cache_span(0u, probe_buf),
                 "Partial 40-row write cleared faulted ring before full window replacement");
            // Verified full restore recovers exact bytes and 7/7 draft parity.
            need(d_direct.write_ssd_cache_span(52u, 2048u, 0u, saved2100) && d_direct.ring_window_clean(),
                 "Full write_ssd_cache_span failed to clear direct ring fault");
            need(d_direct.read_ssd_cache_span(0u, probe_buf) && probe_buf == saved2100,
                 "Restored 2100-row bytes diverged after direct ring fault");
            const auto got2100 = d_direct.draft_block(7u, 2100u, 3u, anchor_row, greedy, rng, /*adaptive_budget=*/false, 8u);
            for (uint32_t i = 0; i < 7u; ++i) {
                need(got2100.proposals[i].selected == ref2100.proposals[i].selected &&
                     got2100.confidences[i] == ref2100.confidences[i],
                     "Direct fault + full restore changed greedy draft");
            }

            // (b) Deferred flush path + recovery via a complete fresh 2,048-row window
            d_deferred.stage_context_commit(bad6_gpu, 6u, 2100u);
            expect_throw([&] { static_cast<void>(d_deferred.flush_context()); },
                         "Deferred FLT_MAX flush_context did not throw non-finite GPU error");
            d_deferred.truncate(2100u);
            need(!d_deferred.ring_window_clean() && !d_deferred.read_ssd_cache_span(0u, probe_buf),
                 "Deferred failed flush + truncate(2100) left corrupted ring marked clean");
            expect_throw([&] { static_cast<void>(d_deferred.draft_block(7u, 2100u, 3u, anchor_row, greedy, rng, false, 8u)); },
                         "Deferred failed flush + truncate(2100) allowed draft_block");
            static_cast<void>(d_deferred.commit_context(clean_gpu, 512u, 2100u));
            need(!d_deferred.ring_window_clean(), "512 fresh rows prematurely cleared deferred ring fault");
            for (uint32_t p = 2612u; p < 4148u; p += 512u) {
                static_cast<void>(d_deferred.commit_context(clean_gpu, 512u, p));
            }
            need(d_deferred.context_len() == 4148u && d_deferred.ring_window_clean() &&
                 d_deferred.read_ssd_cache_span(0u, probe_buf),
                 "Complete fresh 2048-row window did not recover deferred ring fault");

            // (c) Inline draft_block flush path (including Qwen4 commit_partial()) + recovery via reset()
            d_inline.stage_context_commit(bad6_gpu, 6u, 2100u);
            expect_throw([&] { static_cast<void>(d_inline.draft_block(7u, 2106u, 3u, anchor_row, greedy, rng, false, 8u)); },
                         "Inline FLT_MAX draft_block did not throw non-finite GPU error");
            d_inline.truncate(2100u);
            need(!d_inline.ring_window_clean() && !d_inline.read_ssd_cache_span(0u, probe_buf),
                 "Inline failed draft_block + truncate(2100) left corrupted ring marked clean");
            expect_throw([&] { static_cast<void>(d_inline.draft_block(7u, 2100u, 3u, anchor_row, greedy, rng, false, 8u)); },
                         "Inline failed draft_block + truncate(2100) allowed subsequent draft_block");
            d_inline.reset();
            need(d_inline.context_len() == 0u && d_inline.ring_window_clean(),
                 "reset() did not clear inline ring fault");

            // --- P1: Controller restore determinism (Qwen4 M8 low-confidence optimistic_burst_ A/B test) ---
            if (host_nax) {
                d_direct.reset();
                fill_to(d_direct, 512u);
                std::vector<std::byte> snap512(d_direct.ssd_cache_bytes(512u));
                need(d_direct.read_ssd_cache_span(0u, snap512), "failed reading 512-row snapshot for controller test");
                const SamplingPolicy sampled08{0.8, 0u, 1.0, 0.0};
                const SamplingRng srng(0x777788889999aaaaull);
                const auto cold_draft = d_direct.draft_block(7u, 512u, 3u, anchor_row, sampled08, srng, /*adaptive_budget=*/false, 8u);
                need(cold_draft.count == 7u && (cold_draft.random_after.words_consumed() - srng.words_consumed()) == 7u,
                     "Cold Qwen4 M8 optimistic_burst_ path did not select 8 rows / 7 proposal words");

                // Mutate outgoing controller state (ordinary 1-token step clears optimistic_burst_).
                d_direct.reset_burst_streak();
                need(!d_direct.optimistic_burst(), "reset_burst_streak did not clear optimistic_burst");
                const auto narrowed = d_direct.draft_block(7u, 512u, 3u, anchor_row, sampled08, srng, /*adaptive_budget=*/false, 8u);
                need(narrowed.count < 7u, "Low-confidence Qwen4 M8 fixture did not narrow when optimistic_burst is false");

                // Simulate outgoing learned budget + restore + reset_controller_state() / reset_verify_budget().
                const std::array<float, 7> obs_conf{0.20f, 0.18f, 0.16f, 0.15f, 0.14f, 0.13f, 0.12f};
                d_direct.observe_verify_round(obs_conf, 4u, 1u, 15.0, true);
                need(d_direct.write_ssd_cache_span(0u, 512u, 0u, snap512), "512-row restore failed in controller A/B test");
                d_direct.reset_verify_budget();
                need(d_direct.optimistic_burst() && d_direct.consecutive_full_accepts() == 0u &&
                     d_direct.verify_budget().cycles() == 0u,
                     "reset_verify_budget did not restore cold controller state");
                const auto restored_draft = d_direct.draft_block(7u, 512u, 3u, anchor_row, sampled08, srng, /*adaptive_budget=*/false, 8u);
                need(restored_draft.count == cold_draft.count && restored_draft.random_after == cold_draft.random_after,
                     "Restored Qwen4 width or RNG consumption diverged from cold drafter");
                for (uint32_t i = 0; i < cold_draft.count; ++i) {
                    const auto& qa = restored_draft.proposals[i].actual_q;
                    const auto& qb = cold_draft.proposals[i].actual_q;
                    need(restored_draft.proposals[i].selected == cold_draft.proposals[i].selected &&
                         qa.vocabulary() == qb.vocabulary() &&
                         std::ranges::equal(qa.identifiers(), qb.identifiers()) &&
                         std::ranges::equal(qa.mass_units(), qb.mass_units()),
                         "Restored Qwen4 proposal token or law diverged from cold drafter");
                }
            }

            // --- P1: Transactional multi-span write_ssd_cache_span + restore_shared_prefix_checkpoint rollback ---
            {
                d_direct.reset();
                fill_to(d_direct, 512u);
                const uint64_t total_b = d_direct.ssd_cache_bytes(512u); // 2,621,440 bytes
                std::vector<std::byte> img512(total_b);
                need(d_direct.read_ssd_cache_span(0u, img512), "read 512-row image failed");
                const auto ref512 = d_direct.draft_block(7u, 512u, 3u, anchor_row, greedy, rng, false, 8u);

                // Tail-only write on an already-clean same-length 512-row lane must be refused without corrupting it!
                const auto span512 = std::span<const std::byte>(img512);
                std::vector<std::byte> junk123(123u, std::byte{0xa5});
                need(!d_direct.write_ssd_cache_span(0u, 512u, total_b - 123u, junk123),
                     "Tail-only write on clean same-length lane was not refused");
                std::vector<std::byte> check512(total_b);
                need(d_direct.ring_window_clean() && d_direct.read_ssd_cache_span(0u, check512) && check512 == img512,
                     "Refused tail-only write corrupted clean 512-row lane");

                // Skipped middle hole [0, 123) then [total_b - 123, total_b) must fail and stay dirty.
                d_inline.reset();
                need(d_inline.write_ssd_cache_span(0u, 512u, 0u, span512.first(123u)), "chunk 0 [0, 123) failed");
                need(!d_inline.ring_window_clean() && d_inline.context_len() == 0u && !d_inline.read_ssd_cache_span(0u, check512),
                     "Partial restore prematurely published frontier or clean status");
                expect_throw([&] { static_cast<void>(d_inline.draft_block(7u, 0u, 3u, anchor_row, greedy, rng, false, 8u)); },
                             "draft_block allowed while restore_cursor_ is active");
                need(!d_inline.write_ssd_cache_span(0u, 512u, total_b - 123u, span512.subspan(total_b - 123u)),
                     "Skipped middle hole [123, total_b-123) was not refused");
                need(!d_inline.ring_window_clean() && d_inline.context_len() == 0u,
                     "Failed hole restore left clean status or nonzero frontier");

                // Duplicate / overlapping offset [0, 123) then [60, 200) must fail.
                need(d_inline.write_ssd_cache_span(0u, 512u, 0u, span512.first(123u)), "restart at offset 0 failed");
                need(!d_inline.write_ssd_cache_span(0u, 512u, 60u, span512.subspan(60u, 140u)),
                     "Overlapping continuation offset 60 != 123 was not refused");

                // Empty trailer at offset == total_b (and empty initial chunk on rows > 0) must fail.
                need(!d_inline.write_ssd_cache_span(0u, 512u, 0u, {}), "Empty chunk for non-empty 512-row image was not refused");
                need(d_inline.write_ssd_cache_span(0u, 512u, 0u, span512.first(123u)), "restart at offset 0 failed");
                need(!d_inline.write_ssd_cache_span(0u, 512u, total_b, {}), "Empty trailer at end offset certified incomplete image");
                need(!d_inline.ring_window_clean(), "Empty trailer failure left ring clean");

                // Ordered 3-piece restore [0, 700000) + [700000, 1900000) + [1900000, total_b) must succeed and match every byte!
                constexpr uint64_t p1 = 700000ull, p2 = 1900000ull;
                need(d_inline.write_ssd_cache_span(0u, 512u, 0u, span512.first(p1)) && !d_inline.ring_window_clean(),
                     "Ordered piece 1 failed");
                need(d_inline.write_ssd_cache_span(0u, 512u, p1, span512.subspan(p1, p2 - p1)) && !d_inline.ring_window_clean(),
                     "Ordered piece 2 failed");
                need(d_inline.write_ssd_cache_span(0u, 512u, p2, span512.subspan(p2)) &&
                     d_inline.ring_window_clean() && d_inline.context_len() == 512u,
                     "Ordered piece 3 failed to publish complete 512-row restore");
                need(d_inline.read_ssd_cache_span(0u, check512) && check512 == img512,
                     "Ordered 3-piece restore bytes diverged from source image");
                const auto got512 = d_inline.draft_block(7u, 512u, 3u, anchor_row, greedy, rng, false, 8u);
                for (uint32_t i = 0; i < 7u; ++i) {
                    need(got512.proposals[i].selected == ref512.proposals[i].selected &&
                         got512.confidences[i] == ref512.confidences[i],
                         "Ordered 3-piece restore changed greedy draft");
                }

                // Transactional restore_shared_prefix_checkpoint rollback preserving bytes AND all 5 DFlash2ControllerState fields
                // (tested from both a 48-row outgoing lane and an empty 0-row outgoing lane!).
                struct MockStack {
                    uint32_t pos = 0;
                    std::vector<std::byte> bytes;
                    uint32_t position() const { return pos; }
                    uint64_t ssd_checkpoint_payload_bytes(uint32_t p) const { return uint64_t(p) * 16ull; }
                    bool read_ssd_checkpoint_span(uint64_t off, std::span<std::byte> out) const {
                        if (off + out.size() > bytes.size()) return false;
                        std::copy_n(bytes.begin() + ptrdiff_t(off), out.size(), out.begin());
                        return true;
                    }
                    bool write_ssd_checkpoint_span(uint32_t p, uint64_t off, std::span<const std::byte> in) {
                        const uint64_t need_b = ssd_checkpoint_payload_bytes(p);
                        if (off + in.size() > need_b) return false;
                        if (off == 0u) { pos = p; bytes.assign(size_t(need_b), std::byte{0}); }
                        std::copy(in.begin(), in.end(), bytes.begin() + ptrdiff_t(off));
                        return true;
                    }
                    void reset() { pos = 0; bytes.clear(); }
                };

                for (const uint32_t prev_rows : {48u, 0u}) {
                    d_inline.reset();
                    if (prev_rows > 0u) static_cast<void>(d_inline.commit_context(clean_gpu, prev_rows, 0u));
                    std::vector<std::byte> prev_kv(d_inline.ssd_cache_bytes());
                    if (prev_rows > 0u) need(d_inline.read_ssd_cache_span(0u, prev_kv), "snapshot prev_kv failed");

                    // Give outgoing controller non-default values across all 5 components (fit, costs, cycles, streak, optimism).
                    const std::array<float, 7> c7{0.92f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.60f};
                    for (uint32_t r = 0; r < 64u; ++r) {
                        d_inline.observe_verify_round(c7, 8u, 7u, 12.0 + double(r % 3u), true);
                    }
                    d_inline.reset_burst_streak();
                    d_inline.note_lookup_round(7u, 7u, false); // consecutive_full_accepts = 1, optimistic_burst = true
                    d_inline.observe_verify_round(c7, 4u, 1u, 9.0, true); // consecutive_full_accepts = 0, optimistic_burst = false
                    DFlash2ControllerState custom_ctrl = d_inline.controller_state();
                    custom_ctrl.consecutive_full_accepts = 3u;
                    custom_ctrl.optimistic_burst = false;
                    d_inline.set_controller_state(custom_ctrl);
                    const auto saved_ctrl = d_inline.controller_state();

                    MockStack mstack;
                    std::vector<std::byte> prev_stack_b(size_t(mstack.ssd_checkpoint_payload_bytes(prev_rows)), std::byte{0x3c});
                    if (prev_rows > 0u) need(mstack.write_ssd_checkpoint_span(prev_rows, 0u, prev_stack_b), "seed mock stack");
                    CheckpointDrafter owner{nullptr, &d_inline};

                    // Target prefix 512 with invalid target_mtp_first = 99 (violates DFlash2CheckpointLayout::valid() after stack write succeeds!)
                    // triggers transactional rollback of both stack and drafter!
                    std::vector<std::byte> next_stack_b(size_t(mstack.ssd_checkpoint_payload_bytes(512u)), std::byte{0x7e});
                    need(!restore_shared_prefix_checkpoint(mstack, 512u, next_stack_b, &owner, /*target_mtp_first=*/99u, 512u, img512),
                         "Invalid DFlash2 layout geometry did not fail restore_shared_prefix_checkpoint");
                    need(mstack.position() == prev_rows && mstack.bytes == prev_stack_b,
                         "MockStack did not roll back cleanly");
                    need(d_inline.context_len() == prev_rows && d_inline.ring_window_clean(),
                         "DFlash2Drafter did not roll back frontier and cleanliness cleanly");
                    if (prev_rows > 0u) {
                        std::vector<std::byte> got_prev(prev_kv.size());
                        need(d_inline.read_ssd_cache_span(0u, got_prev) && got_prev == prev_kv,
                             "DFlash2Drafter rolled-back K/V bytes diverged");
                    }
                    const auto after_ctrl = d_inline.controller_state();
                    need(after_ctrl.verify_budget.cycles() == saved_ctrl.verify_budget.cycles() &&
                         after_ctrl.verify_budget.acceptance().slope == saved_ctrl.verify_budget.acceptance().slope &&
                         after_ctrl.verify_budget.acceptance().intercepts == saved_ctrl.verify_budget.acceptance().intercepts &&
                         after_ctrl.verify_budget.costs() == saved_ctrl.verify_budget.costs() &&
                         after_ctrl.consecutive_full_accepts == 3u &&
                         after_ctrl.optimistic_burst == false,
                         "Rollback mutated outgoing DFlash2ControllerState");
                }
            }

            // --- P2: Dirty wrapped draft_block refusal & skipped-interval valid prefix retention ---
            {
                d_direct.reset();
                fill_to(d_direct, 2100u);
                d_direct.truncate(2060u);
                std::vector<std::byte> tmp2048(d_direct.ssd_cache_bytes());
                need(!d_direct.ring_window_clean() && !d_direct.read_ssd_cache_span(0u, tmp2048),
                     "Wrapped truncate(2060) failed to mark ring dirty");
                expect_throw([&] { static_cast<void>(d_direct.draft_block(7u, 2060u, 3u, anchor_row, greedy, rng, false, 8u)); },
                             "Wrapped truncate(2060) allowed draft_block over stale slots 12..51");
                static_cast<void>(d_direct.commit_context(clean_gpu, 40u, 2060u));
                need(d_direct.ring_window_clean() && d_direct.read_ssd_cache_span(0u, tmp2048),
                     "Writing 40 replacement rows [2060, 2100) did not restore ring cleanliness");
                const auto recovered_draft = d_direct.draft_block(7u, 2100u, 3u, anchor_row, greedy, rng, false, 8u);
                need(recovered_draft.count == 7u, "Recovered 2100-row window failed draft_block");

                // Skipped interval: commit 40 at 0, 40 at 20 (-> 60), then 40 at 60 with remaining_after = 2028 (skips [60, 80), writes [80, 100)).
                // Truncating back to 60 must recognise [0, 60) is still 100% intact!
                d_direct.reset();
                static_cast<void>(d_direct.commit_context(clean_gpu, 40u, 0u));
                static_cast<void>(d_direct.commit_context(clean_gpu, 40u, 20u));
                need(d_direct.context_len() == 60u && d_direct.ring_window_clean(), "Overlapping [0,40)+[20,60) not clean");
                std::vector<std::byte> snap60(d_direct.ssd_cache_bytes());
                need(d_direct.read_ssd_cache_span(0u, snap60), "read snap60 failed");
                const auto ref60 = d_direct.draft_block(7u, 60u, 3u, anchor_row, greedy, rng, false, 8u);

                static_cast<void>(d_direct.commit_context(clean_gpu, 40u, 60u, /*remaining_after=*/2028u));
                need(d_direct.context_len() == 100u && !d_direct.ring_window_clean(),
                     "Skipped [60, 80) interval was not marked dirty at frontier 100");
                d_direct.truncate(60u);
                std::vector<std::byte> got60(d_direct.ssd_cache_bytes());
                need(d_direct.ring_window_clean() && d_direct.read_ssd_cache_span(0u, got60) && got60 == snap60,
                     "Truncate(60) after skipped [60, 80) failed to retain still-valid [0, 60) prefix");
                const auto got60_draft = d_direct.draft_block(7u, 60u, 3u, anchor_row, greedy, rng, false, 8u);
                for (uint32_t i = 0; i < 7u; ++i) {
                    need(got60_draft.proposals[i].selected == ref60.proposals[i].selected,
                         "Truncate(60) after skipped [60, 80) changed greedy draft");
                }

                // Whole-skipped chunk at 2048 (no physical write) + truncate(2048) also retains valid [0, 2048) window!
                d_direct.reset();
                fill_to(d_direct, 2048u);
                need(d_direct.ring_window_clean(), "2048-row ring not clean");
                static_cast<void>(d_direct.commit_context(clean_gpu, 40u, 2048u, /*remaining_after=*/2048u));
                need(d_direct.context_len() == 2088u && !d_direct.ring_window_clean(), "Skipped [2048, 2088) marked clean");
                d_direct.truncate(2048u);
                need(d_direct.ring_window_clean(), "Truncate(2048) after whole-skipped [2048, 2088) lost valid [0, 2048) window");
            }

            // --- P2: K/V state_identity_sha256 vs execution-configuration sealing & 4,096-row prompt-vocab overflow fallback ---
            {
                need(!d_direct.state_identity_sha256().empty() &&
                     d_direct.state_identity_sha256() == d_horizon.state_identity_sha256() &&
                     d_direct.state_identity_sha256() != d_deferred.state_identity_sha256(),
                     "state_identity_sha256 K/V ring identity semantics mismatch across schedule/precision");

                // Unsealed schedule switch resets controller state.
                const std::array<float, 7> c7{0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f};
                d_horizon.observe_verify_round(c7, 4u, 1u, 10.0, true);
                need(d_horizon.verify_budget().cycles() == 1u && !d_horizon.optimistic_burst(), "pre-switch controller mutation failed");
                d_horizon.set_proposal_schedule(DFlash2ProposalSchedule::stock);
                need(d_horizon.proposal_schedule() == DFlash2ProposalSchedule::stock &&
                     d_horizon.verify_budget().cycles() == 0u && d_horizon.optimistic_burst(),
                     "set_proposal_schedule did not discard controller state from old schedule");

                // Configure 49,152-row prompt_delta gathered vocabulary before sealing, then seal and verify 4,096-row overflow fallback!
                std::vector<uint32_t> base48k(49152u);
                for (uint32_t i = 0; i < 49152u; ++i) base48k[i] = i;
                d_horizon.configure_draft_vocab_gather(base48k, /*prompt_delta=*/true);
                need(d_horizon.active_output_vocabulary() == 49152u && d_horizon.prompt_full_head() && d_horizon.prompt_vocab_rows() == 0u,
                     "initial prompt_delta gather state mismatch");
                const std::string kv_id_before = d_horizon.state_identity_sha256();

                d_horizon.seal_execution_configuration();
                need(d_horizon.execution_configuration_sealed(), "seal_execution_configuration did not latch");
                expect_throw([&] { d_horizon.set_proposal_schedule(DFlash2ProposalSchedule::horizon); },
                             "sealed drafter allowed set_proposal_schedule");
                expect_throw([&] { d_horizon.configure_draft_vocab_slice(256u); },
                             "sealed drafter allowed configure_draft_vocab_slice");
                expect_throw([&] { d_horizon.configure_draft_vocab_gather(std::span<const uint32_t>(base48k).first(256u)); },
                             "sealed drafter allowed configure_draft_vocab_gather");
                expect_throw([&] { d_horizon.set_max_drafts(4u); },
                             "sealed drafter allowed set_max_drafts");

                // Per-prompt vocabulary refresh stays allowed when sealed: <= 4,096 out-of-shortlist tokens uses delta; > 4,096 falls back to full head!
                std::vector<uint32_t> prompt_100(100u);
                for (uint32_t i = 0; i < 100u; ++i) prompt_100[i] = 49152u + i;
                d_horizon.refresh_prompt_vocab(prompt_100);
                need(!d_horizon.prompt_full_head() && d_horizon.prompt_vocab_rows() == 100u &&
                     d_horizon.state_identity_sha256() == kv_id_before,
                     "100-token prompt delta refresh failed or altered K/V identity");

                std::vector<uint32_t> prompt_4096(4096u);
                for (uint32_t i = 0; i < 4096u; ++i) prompt_4096[i] = 49152u + i;
                d_horizon.refresh_prompt_vocab(prompt_4096);
                need(!d_horizon.prompt_full_head() && d_horizon.prompt_vocab_rows() == 4096u,
                     "exact 4096-token prompt delta refresh prematurely fell back to full head");

                std::vector<uint32_t> prompt_4097(4097u);
                for (uint32_t i = 0; i < 4097u; ++i) prompt_4097[i] = 49152u + i;
                d_horizon.refresh_prompt_vocab(prompt_4097);
                need(d_horizon.prompt_full_head() && d_horizon.prompt_vocab_rows() == 0u &&
                     d_horizon.state_identity_sha256() == kv_id_before,
                     "4097-token prompt overflow did not fall back to full head");
            }
        }
        g.release(bad6_gpu);
        g.release(clean_gpu);
        g.release(borrowed_out);
    }
    std::cout << "PASS DFlash2 checkpoint 2-head/8-head poisoned restores, FLT_MAX failure guard, transactional cursor, and controller symmetry\n";
}

// 7B. End-to-end synthetic TextStack (chunked prefill + planar v3 MoE + QSA + GDN + BF16 DFlash2 tap +
//     DFlash2ContextStage + verify_sampled8 with partial rollback + continuation decode) Metal 3.2 vs Metal 4 NAX.
void test_end_to_end_text_stack_speculative_round(const std::filesystem::path& full_owned,
                                                  const std::filesystem::path& isolated_owned,
                                                  bool host_nax) {
    const StackShape shape{
        {4u, 256u, 32u},
        {256u, 1u, 2u, 128u, 32u, 4u},
        {256u, 4u, 2u, 32u, 2u, 32u, 32u, 4u, 16u, 1024u},
        {256u, 64u, 8u, 2u},
        {4u, 256u, 4u, 4u, 3u},
        64u,
        1u,
    };
    const NgramSpec ngram{3u, 2u, 1u, 64u, 11u, 12u, {3u, 5u, 7u}, {0u, 7u, 18u, 31u}, {7u, 11u, 13u, 17u}};
    const StackPolicy policy{
        {0.08838835f, 1e-6f, L2Mode::add_squared_epsilon, 1e-6f},
        {QueryPacking::head_query_gate, RotaryPairs::split_half, 1e-6f},
        RouterMode::softmax,
        true,
        {HashOrder::newest_first, NgramBoundary(0), true},
    };

    // Deterministic host weight payloads shared identically across Metal 3.2 and Metal 4 NAX runs.
    std::mt19937 rng(0x57ac4032u);
    const auto make_f32 = [&](size_t n, float bias = 0.0f) {
        std::vector<float> out(n);
        for (auto& x : out) x = float(int(rng() % 2001) - 1000) / 50000.0f + bias;
        return out;
    };
    const auto make_q8 = [&](uint32_t cols, uint32_t rows) {
        std::vector<std::byte> data(uint64_t(cols / 32u) * rows * 34ull);
        for (uint64_t b = 0; b < data.size() / 34ull; ++b) {
            const uint16_t d = 0x1400u;
            std::memcpy(data.data() + b * 34ull, &d, 2);
            for (uint32_t j = 0; j < 32u; ++j) {
                const int8_t q = int8_t(int((b * 17u + j * 11u + (rng() % 5u)) % 15u) - 7);
                data[b * 34ull + 2ull + j] = static_cast<std::byte>(q);
            }
        }
        return data;
    };
    const auto make_bf16 = [&](size_t n) {
        std::vector<uint16_t> out(n);
        for (auto& x : out) x = f32_to_bf16(float(int(rng() % 31) - 15) * 0.015625f);
        return out;
    };

    struct LayerHost {
        bool is_attention = false;
        std::vector<float> r1_gain, r1_inj, r2_gain, r2_inj, router, srouter;
        std::vector<std::byte> r1_down, r1_up, r2_down, r2_up, sg, su, sd;
        ColocPlanarFixture moe_planar;
        // Recurrent
        std::vector<std::byte> gdn_qkv, gdn_gate, gdn_out;
        std::vector<float> gdn_alpha, gdn_beta, gdn_conv, gdn_rates, gdn_dt, gdn_gain;
        // Attention
        std::vector<std::byte> qsa_qg, qsa_k, qsa_v, qsa_out;
        std::vector<uint16_t> qsa_iq, qsa_ik;
        std::vector<float> qsa_qn, qsa_kn, qsa_iqn, qsa_ikn, qsa_freq;
    };

    const uint32_t res_width = shape.residual.branches * shape.residual.channels; // 1024
    std::vector<LayerHost> host_layers(5);
    for (uint32_t i = 0; i < 5u; ++i) {
        auto& L = host_layers[i];
        L.is_attention = (i == 1u || i == 3u);
        L.r1_gain = make_f32(res_width, 1.0f);
        L.r1_down = make_q8(res_width, shape.residual.rank);
        L.r1_up = make_q8(shape.residual.rank, res_width);
        L.r1_inj = make_f32(res_width * shape.residual.branches);
        L.r2_gain = make_f32(res_width, 1.0f);
        L.r2_down = make_q8(res_width, shape.residual.rank);
        L.r2_up = make_q8(shape.residual.rank, res_width);
        L.r2_inj = make_f32(res_width * shape.residual.branches);
        L.router = make_f32(shape.experts.channels * shape.experts.experts);
        L.srouter = make_f32(shape.experts.channels);
        L.moe_planar = make_coloc_planar_fixture(12u, 7u, shape.experts.channels, shape.experts.hidden, shape.experts.experts);
        L.sg = make_q8(shape.experts.channels, shape.experts.hidden);
        L.su = make_q8(shape.experts.channels, shape.experts.hidden);
        L.sd = make_q8(shape.experts.hidden, shape.experts.channels);
        if (!L.is_attention) {
            const uint32_t qkv_rows = uint32_t(gdn_qkv_count(shape.recurrent));
            const uint32_t val_dim = shape.recurrent.value_heads * shape.recurrent.value_width;
            L.gdn_qkv = make_q8(shape.recurrent.channels, qkv_rows);
            L.gdn_gate = make_q8(shape.recurrent.channels, val_dim);
            L.gdn_alpha = make_f32(shape.recurrent.channels * shape.recurrent.value_heads);
            L.gdn_beta = make_f32(shape.recurrent.channels * shape.recurrent.value_heads);
            L.gdn_out = make_q8(val_dim, shape.recurrent.channels);
            L.gdn_conv = make_f32(qkv_rows * shape.recurrent.kernel);
            L.gdn_rates = make_f32(shape.recurrent.value_heads, -1.0f);
            L.gdn_dt = make_f32(shape.recurrent.value_heads);
            L.gdn_gain = make_f32(shape.recurrent.value_width, 1.0f);
        } else {
            L.qsa_qg = make_q8(shape.attention.channels, shape.attention.query_heads * shape.attention.head_width * 2u);
            L.qsa_k = make_q8(shape.attention.channels, shape.attention.kv_heads * shape.attention.head_width);
            L.qsa_v = make_q8(shape.attention.channels, shape.attention.kv_heads * shape.attention.head_width);
            L.qsa_out = make_q8(shape.attention.query_heads * shape.attention.head_width, shape.attention.channels);
            L.qsa_iq = make_bf16(uint64_t(shape.attention.index_heads * shape.attention.index_width) * shape.attention.channels);
            L.qsa_ik = make_bf16(uint64_t(shape.attention.index_width) * shape.attention.channels);
            L.qsa_qn = make_f32(shape.attention.head_width, 1.0f);
            L.qsa_kn = make_f32(shape.attention.head_width, 1.0f);
            L.qsa_iqn = make_f32(shape.attention.index_width, 1.0f);
            L.qsa_ikn = make_f32(shape.attention.index_width, 1.0f);
            L.qsa_freq = rotary_frequencies(shape.attention.rotary_width, 10000000.0f);
        }
    }
    const auto ple_key = make_f32(shape.memory.embedding * res_width);
    const auto ple_val = make_f32(shape.memory.embedding * shape.memory.channels);
    const auto ple_kn = make_f32(res_width, 1.0f), ple_qn = make_f32(res_width, 1.0f), ple_cn = make_f32(res_width, 1.0f);
    const auto ple_conv = make_f32(res_width * shape.memory.kernel);
    const auto mix_norm = make_f32(res_width, 1.0f), mix_down = make_f32(res_width * shape.residual.rank), mix_up = make_f32(shape.residual.rank * res_width);
    const auto out_q8 = make_q8(shape.residual.channels, shape.vocabulary);

    constexpr uint32_t total_tokens = 44u, prefill_n = 35u, verify_n = 8u;
    std::vector<uint32_t> tokens(total_tokens);
    std::vector<float> token_rows(uint64_t(total_tokens) * 256u);
    for (uint32_t t = 0; t < total_tokens; ++t) {
        tokens[t] = (t * 7u + 3u) % shape.vocabulary;
        for (uint32_t c = 0; c < 256u; ++c) {
            token_rows[uint64_t(t) * 256u + c] = float(int((t * 17u + c * 11u) % 131u) - 65) / 512.0f;
        }
    }
    const auto memory_for_rows = [](std::span<const uint64_t> row_ids) {
        std::vector<float> mem(4u);
        for (uint32_t j = 0; j < 4u; ++j) mem[j] = float(int(row_ids[j] % 17u) - 8) / 32.0f;
        return mem;
    };

    struct StackRoundOut {
        std::vector<float> prefill_logits;
        std::vector<uint16_t> prefill_tap_bf16;
        std::vector<float> verify_eval_logits;
        std::vector<float> verify_committed_logits;
        std::vector<uint16_t> staged_pending_tap;
        std::vector<float> continuation_logits;
    };

    const auto run_stack_round = [&](const std::filesystem::path& lib, bool use_nax) -> StackRoundOut {
        MetalGraph g(lib, 1024ull << 20);
        need(g.supports_metal4() == use_nax, "TextStack graph capability mismatch");
        g.configure_small_gemv(16u);
        g.configure_block_gemv(3u);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        if (use_nax) {
            g.configure_prefill_dense_nax(true);
            g.configure_prefill_grouped_nax(true);
            g.configure_verify_nax(true);
        } else {
            g.configure_prefill_dense_staged_f32(true);
        }
        Arena a(g);
        StackWeights sw{};
        for (const auto& L : host_layers) {
            ResidualWeights r1{a.floats(L.r1_gain), {a.upload(L.r1_down), 8u}, {a.upload(L.r1_up), 8u}, {a.floats(L.r1_inj), 0u}};
            ResidualWeights r2{a.floats(L.r2_gain), {a.upload(L.r2_down), 8u}, {a.upload(L.r2_up), 8u}, {a.floats(L.r2_inj), 0u}};
            MoeWeights mw{
                {a.floats(L.router), 0u},
                {a.upload(L.moe_planar.pair_lo), 12u},
                {a.upload(L.moe_planar.pair_hi), 12u},
                {a.upload(L.moe_planar.down), 7u},
                {a.upload(L.sg), 8u},
                {a.upload(L.su), 8u},
                {a.upload(L.sd), 8u},
                {a.floats(L.srouter), 0u},
            };
            g.register_planar_matrix(mw.gate.view, {12u, uint32_t(L.moe_planar.gate_kind), shape.experts.channels, shape.experts.hidden, shape.experts.experts});
            g.register_planar_matrix(mw.up.view, {12u, uint32_t(L.moe_planar.up_kind), shape.experts.channels, shape.experts.hidden, shape.experts.experts});
            g.register_planar_matrix(mw.down.view, {7u, uint32_t(L.moe_planar.down_kind), shape.experts.hidden, shape.experts.channels, shape.experts.experts});
            if (!L.is_attention) {
                GdnWeights gw{
                    {a.upload(L.gdn_qkv), 8u}, {a.upload(L.gdn_gate), 8u},
                    {a.floats(L.gdn_alpha), 0u}, {a.floats(L.gdn_beta), 0u},
                    {a.upload(L.gdn_out), 8u},
                    a.floats(L.gdn_conv), a.floats(L.gdn_rates), a.floats(L.gdn_dt), a.floats(L.gdn_gain),
                };
                sw.layers.emplace_back(RecurrentWeights{r1, r2, gw, mw});
            } else {
                QsaWeights qw{
                    {a.upload(L.qsa_qg), 8u}, {a.upload(L.qsa_k), 8u}, {a.upload(L.qsa_v), 8u}, {a.upload(L.qsa_out), 8u},
                    {a.upload(std::as_bytes(std::span(L.qsa_iq))), 30u},
                    {a.upload(std::as_bytes(std::span(L.qsa_ik))), 30u},
                    a.floats(L.qsa_qn), a.floats(L.qsa_kn), a.floats(L.qsa_iqn), a.floats(L.qsa_ikn), a.floats(L.qsa_freq),
                };
                sw.layers.emplace_back(AttentionLayerWeights{r1, r2, qw, mw});
            }
        }
        sw.memory = {{a.floats(ple_key), 0u}, {a.floats(ple_val), 0u}, a.floats(ple_kn), a.floats(ple_qn), a.floats(ple_cn), a.floats(ple_conv)};
        sw.mixer = {a.floats(mix_norm), {a.floats(mix_down), 0u}, {a.floats(mix_up), 0u}};
        sw.output = {a.upload(out_q8), 8u};

        TextStack stack(g, sw, shape, policy, ngram, StackExecution::direct, 512u, true);
        stack.prepare_chunked_prefill(GdnChunkMode::cs64, 256ull << 20);
        stack.prepare_final_hc_tap(maximum_stack_final_hc_tap_budget);
        const std::array<uint32_t, 5> tap_layers{0u, 1u, 2u, 3u, 4u};
        stack.prepare_dflash_tap(tap_layers, 32ull << 20, 8u, DFlash2TapDtype::bf16);
        stack.prepare_sampled_verification2(maximum_stack_verification_budget);

        std::vector<float> prefill_mem;
        auto hist = empty_ngram_history(ngram);
        for (uint32_t t = 0; t < prefill_n; ++t) {
            const auto step_ids = ngram_step(ngram, policy.ngram, hist, tokens[t]);
            hist = step_ids.next;
            const auto m = memory_for_rows(step_ids.rows);
            prefill_mem.insert(prefill_mem.end(), m.begin(), m.end());
        }

        StackRoundOut res;
        const auto prefill_res = stack.step_known(
            std::span<const uint32_t>(tokens).first(prefill_n),
            std::span<const float>(token_rows).first(uint64_t(prefill_n) * 256u),
            prefill_mem);
        need(stack.position() == prefill_n && prefill_res.logits.size() == shape.vocabulary, "TextStack prefill position mismatch");
        res.prefill_logits = prefill_res.logits;

        const auto prefill_cap = stack.last_dflash_capture();
        need(prefill_cap.count == prefill_n && prefill_cap.slot_count == 5u && prefill_cap.slot_width == 256u,
             "TextStack DFlash2 prefill capture geometry mismatch");
        res.prefill_tap_bf16.resize(uint64_t(prefill_n) * 5u * 256u);
        g.read_bytes(prefill_cap.rows, 0, std::as_writable_bytes(std::span(res.prefill_tap_bf16)));

        // Verify 8 proposed tokens with partial acceptance (commit 5, rollback 3) and stage accepted BF16 tap rows into DFlash2ContextStage.
        const auto prop_ids = std::span<const uint32_t>(tokens).subspan(prefill_n, verify_n);
        const auto lookups = stack.sampled_verification8_lookups(prop_ids);
        std::vector<float> verify_mem;
        for (uint32_t t = 0; t < verify_n; ++t) {
            const auto m = memory_for_rows(lookups[t].rows);
            verify_mem.insert(verify_mem.end(), m.begin(), m.end());
        }
        struct Capture8 {
            std::vector<float>* eval_out = nullptr;
            static uint32_t choose(void* ctx, const StackSampledVerificationRows& rows) {
                auto& self = *static_cast<Capture8*>(ctx);
                need(rows.count == 8u, "verify_sampled8 expected 8 evaluated rows");
                for (uint32_t r = 0; r < 8u; ++r) {
                    self.eval_out->insert(self.eval_out->end(), rows.logits[r].begin(), rows.logits[r].end());
                }
                return 5u;
            }
        } selector{&res.verify_eval_logits};

        const auto verified = stack.verify_sampled8(
            prop_ids,
            std::span<const float>(token_rows).subspan(uint64_t(prefill_n) * 256u, uint64_t(verify_n) * 256u),
            verify_mem, prefill_n, {Capture8::choose, &selector});
        need(verified.committed == 5u && stack.position() == prefill_n + 5u, "verify_sampled8 partial commit mismatch");
        res.verify_committed_logits.assign(verified.logits.begin(), verified.logits.end());

        const auto verify_cap = stack.last_dflash_capture();
        need(verify_cap.count == 5u, "DFlash2 tap capture count after partial commit must equal committed rows");
        DFlash2ContextStage stage;
        const auto pending_buf = a.zeros(8ull * 5ull * 256ull * sizeof(uint16_t));
        stage.prepare(pending_buf, 5u * 256u, 8u, DFlash2TapDtype::bf16);
        stage.stage(g, verify_cap.rows, verify_cap.count, prefill_n);
        res.staged_pending_tap.resize(uint64_t(verify_cap.count) * 5u * 256u);
        g.read_bytes(stage.storage(), 0, std::as_writable_bytes(std::span(res.staged_pending_tap)));

        // Continuation single-token decode step after speculative rollback.
        const uint32_t next_tok = tokens[prefill_n + 5u];
        const auto next_lookup = stack.lookup(next_tok);
        const auto next_mem = memory_for_rows(next_lookup.rows);
        const auto cont = stack.step(next_tok,
            std::span<const float>(token_rows).subspan(uint64_t(prefill_n + 5u) * 256u, 256u),
            next_mem);
        res.continuation_logits = cont.logits;
        return res;
    };

    std::optional<StackRoundOut> nax_opt;
    if (host_nax) {
        nax_opt = run_stack_round(full_owned, true);
    }

    const auto m32 = run_stack_round(isolated_owned, false);
    for (float v : m32.prefill_logits) need(std::isfinite(v), "nonfinite Metal 3.2 TextStack prefill logit");
    for (float v : m32.verify_eval_logits) need(std::isfinite(v), "nonfinite Metal 3.2 TextStack verify_sampled8 logit");
    for (float v : m32.continuation_logits) need(std::isfinite(v), "nonfinite Metal 3.2 TextStack continuation logit");

    if (nax_opt.has_value()) {
        const auto& nax = *nax_opt;
        need(nmse_f32(m32.prefill_logits, nax.prefill_logits) <= 2e-4,
             "Metal 3.2 TextStack chunked prefill logits diverged from Metal 4 NAX");
        need(nmse_f32(m32.verify_eval_logits, nax.verify_eval_logits) <= 2e-4,
             "Metal 3.2 TextStack verify_sampled8 evaluated logits diverged from Metal 4 NAX");
        need(nmse_f32(m32.verify_committed_logits, nax.verify_committed_logits) <= 2e-4,
             "Metal 3.2 TextStack verify_sampled8 committed logits diverged from Metal 4 NAX");
        need(nmse_f32(m32.continuation_logits, nax.continuation_logits) <= 2e-4,
             "Metal 3.2 TextStack post-rollback continuation logits diverged from Metal 4 NAX");

        std::vector<float> tap_m32(m32.staged_pending_tap.size()), tap_nax(nax.staged_pending_tap.size());
        for (size_t i = 0; i < tap_m32.size(); ++i) {
            tap_m32[i] = bf16_to_f32(m32.staged_pending_tap[i]);
            tap_nax[i] = bf16_to_f32(nax.staged_pending_tap[i]);
        }
        need(nmse_f32(tap_m32, tap_nax) <= 2e-4,
             "Metal 3.2 TextStack staged BF16 DFlash2 tap rows diverged from Metal 4 NAX");
    }
    std::cout << "PASS Metal 3.2 end-to-end TextStack + DFlash2 BF16 tap + verify_sampled8 speculative round\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr << "usage: test-metal32_portability <tokspur-owned.metallib>\n";
            return 2;
        }
        const std::filesystem::path full_owned(argv[1]);
        bool host_nax = false;
        {
            MetalGraph probe(full_owned, 64ull << 20);
            host_nax = probe.supports_metal4();
        }

        // Copy ONLY tokspur-owned.metallib into an isolated directory with zero tokspur-nax.metallib.
        TempDir isolated_dir("tokspur_m32_only_lib");
        const auto isolated_owned = isolated_dir.path / "tokspur-owned.metallib";
        std::filesystem::copy_file(full_owned, isolated_owned);

        const auto check_admission = [](const auto& path, bool expected) {
            const bool capable = MetalGraph::metal4_available(path);
            need(capable == expected, "preflight capability differs from the graph");
            constexpr uint64_t gib = uint64_t(1) << 30;
            for (const auto budget : {36 * gib, 48 * gib}) {
                const auto overhead = tokspur::admission_overhead(true, budget >= 36 * gib && capable, 0);
                need((overhead.host <= 3 * gib) == !expected, "Tile64 admission at intermediate headroom");
            }
        };
        check_admission(full_owned, host_nax);
        check_admission(isolated_owned, false);
        const char* saved = std::getenv("TOKSPUR_FORCE_METAL32");
        const std::string prior = saved ? saved : "";
        need(::setenv("TOKSPUR_FORCE_METAL32", "1", 1) == 0, "force Metal 3.2");
        check_admission(full_owned, false);
        need((prior.empty() ? ::unsetenv("TOKSPUR_FORCE_METAL32") : ::setenv("TOKSPUR_FORCE_METAL32", prior.c_str(), 1)) == 0,
            "restore Metal selector");
        test_isolated_library_and_capability_gating(full_owned, isolated_owned, host_nax);
        test_dense_q8_kernels(full_owned, isolated_owned, host_nax);
        test_grouped_mm_and_router_kernels(full_owned, isolated_owned, host_nax);
        test_qsa_prefill_kernels(full_owned, isolated_owned, host_nax);
        test_planar_grouped_moe_m32(full_owned, isolated_owned, host_nax);
        test_dflash2_kernels(full_owned, isolated_owned, host_nax);
        test_end_to_end_dflash2_drafter(full_owned, isolated_owned, host_nax);
        test_dflash2_checkpoint_and_failure_transactions(full_owned, isolated_owned, host_nax);
        test_end_to_end_text_stack_speculative_round(full_owned, isolated_owned, host_nax);

        std::cout << "PASS test-metal32_portability (" << total_checks << " checks; host_metal4_nax="
                  << (host_nax ? "true" : "false") << ")\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL test-metal32_portability: " << error.what() << '\n';
        return 1;
    }
}
