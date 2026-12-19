#pragma once
#include <metal_stdlib>

// One 512-element BF16 row uses 64 groups of eight sign/mantissa bytes
// and eight exponent nibbles, 15 verbatim outliers and two per-KV-head
// 8-bit exponent bases packed into row[399] (low byte head 0, high byte head 1).
// Code 15 in an exponent nibble means an escape. Escape 15 is signed zero.
namespace qsa_kv {
using namespace metal;
inline ushort decode(device const ushort* row, ushort base, ushort low, ushort exponent) {
    const ushort sign = (low & 128u) << 8;
    if (exponent == 15) {
        const ushort index = low & 15u;
        return index == 15 ? sign : row[384 + index];
    }
    return sign | (base + (exponent << 7)) | (low & 127u);
}

inline ushort read(device const ushort* source, ulong index, bool compact) {
    if (!compact) return source[index];
    const ulong row_idx = index >> 9;
    const uint col = uint(index & 511ul);
    const uint head = col >> 8;
    device const ushort* row = source + row_idx * 400ul;
    device const uchar* block = reinterpret_cast<device const uchar*>(row) + ((col >> 3) & 63u) * 12u;
    const uint i = col & 7u;
    const ushort base = ushort(((uint(row[399]) >> (head * 8u)) & 0xffu) << 7);
    return decode(row, base, block[i], (block[8 + (i >> 1)] >> ((i & 1u) * 4u)) & 15u);
}

inline ushort4 decode4(device const ushort* row, ushort base, uint bytes, uint exponents) {
    const ushort4 lo = ushort4(as_type<uchar4>(bytes));
    const ushort4 exp = ushort4((uint4(exponents) >> uint4(0, 4, 8, 12)) & 15u);
    const ushort4 sign = (lo & 128u) << 8;
    const ushort4 idx = lo & 15u;
    const bool4 esc = (exp == 15u);
    ushort4 values = select(sign | (base + (exp << 7)) | (lo & 127u), sign, esc);
    if (any(esc & (idx != 15u))) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (esc[i] && idx[i] != 15u) values[i] = row[384 + idx[i]];
    }
    return values;
}

inline uint4 decode8(device const ushort* row, ushort base, uint3 raw) {
    return uint4(as_type<uint2>(decode4(row, base, raw.x, raw.z)),
                 as_type<uint2>(decode4(row, base, raw.y, raw.z >> 16)));
}

inline uint4 read8(device const ushort* source, uint token, uint width, uint channel, bool compact) {
    if (!compact) return uint4(*reinterpret_cast<device const packed_uint4*>(source + ulong(token) * ulong(width) + channel));
    device const ushort* row = source + ulong(token) * 400ul;
    const uint3 raw = uint3(reinterpret_cast<device const packed_uint3*>(row)[channel >> 3]);
    const ushort base = ushort(((uint(row[399]) >> ((channel >> 8) * 8u)) & 0xffu) << 7);
    return decode8(row, base, raw);
}

inline void pack(thread const ushort (&data)[16], device ushort* dst, device atomic_uint* error, ushort lane) {
    ushort peak = 0;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        peak = max(peak, ushort((data[i] >> 7) & 255u));
    }
    const uint row_peak = simd_max(uint(peak));
    peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
    peak = max(peak, simd_shuffle_xor(peak, ushort(2)));
    peak = max(peak, simd_shuffle_xor(peak, ushort(4)));
    peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
    const uint base = max(14u, uint(peak)) - 14u;
    uint count = 0;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        const uint mag = data[i] & 32767u;
        const uint raw_exp = mag >> 7;
        count += uint(mag != 0u && (raw_exp < base || raw_exp >= base + 15u));
    }
    uint slot = simd_prefix_exclusive_sum(count);
    const uint base1 = simd_shuffle(base, ushort(16));
    if (row_peak == 255u || simd_sum(count) > 15u) {
        if (!lane) atomic_fetch_or_explicit(error, row_peak == 255u ? 1u : 4u, memory_order_relaxed);
        return;
    }
    if (lane < 15) dst[384 + lane] = 0;
    if (lane == 0) dst[399] = ushort(base | (base1 << 8));
    simdgroup_barrier(mem_flags::mem_device);
    #pragma unroll
    for (uint half_row = 0; half_row < 2; ++half_row) {
        uint3 words = 0;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const ushort bits = data[half_row * 8 + i];
            const uint mag = bits & 32767u;
            const uint raw_exp = mag >> 7;
            uint low = ((bits >> 8) & 128u) | (bits & 127u);
            uint exp;
            if (!mag) {
                exp = 15;
                low |= 15;
            } else if (raw_exp < base || raw_exp >= base + 15u) {
                dst[384 + slot] = bits;
                low = slot++;
                exp = 15;
            } else {
                exp = raw_exp - base;
            }
            words[i / 4] |= low << ((i & 3) * 8);
            words.z |= exp << (i * 4);
        }
        reinterpret_cast<device packed_uint3*>(dst)[lane * 2 + half_row] = packed_uint3(words);
    }
}
}
