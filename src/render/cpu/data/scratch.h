#pragma once

// The memory kernels work in, which frame/scratch.h owns and sizes.

#include "src/render/cpu/data/tile.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // What resolve_fragments sorts in, each list with room for every run of the arena.
    struct ResolveScratch
    {
        // A fragment of one pixel: its run and its index in the planes.
        struct Entry
        {
            uint32_t run = 0;
            uint32_t at = 0;
        };

        uint32_t *order = nullptr; // the runs by group
        uint64_t *keys = nullptr;  // one group's runs by depth
        Entry *pixel = nullptr;    // one pixel's fragments by depth
    };

    // What backdrop_mip_rows keeps of a level's rows: one row of the level below unpacked, then ROWS
    // of its rows filtered to the level's width. Each is CHANNELS planes, the radiance's three and
    // the transmittance's.
    struct MipScratch
    {
        static constexpr size_t CHANNELS = 6;
        static constexpr uint32_t ROWS = 4; // the tent's taps

        float *floats = nullptr;

        // The stride of the filtered planes for a level `width` texels wide.
        static constexpr size_t padded(uint32_t width) noexcept
        {
            return (size_t{ width } + MAX_LANES - 1) / MAX_LANES * MAX_LANES;
        }
        // The stride of the unpacked planes, with a vector on both sides for the taps past the ends.
        static constexpr size_t unpacked_stride(uint32_t width) noexcept
        {
            return (2 * padded(width)) + (2 * MAX_LANES);
        }
        static constexpr size_t floats_for(uint32_t width) noexcept
        {
            return CHANNELS * (unpacked_stride(width) + (ROWS * padded(width)));
        }
    };
} // namespace render::cpu
