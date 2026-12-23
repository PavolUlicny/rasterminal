#pragma once

// The memory kernels work in, which frame/scratch.h owns and sizes.

#include "src/render/cpu/data/tile.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // The entries of an order that one program shades.
    struct ProgramRange
    {
        uint32_t first = 0;
        uint32_t end = 0;
        uint32_t next = 0; // the program that showed up after this one
    };

    // A tile's surface pixels in the order they shade in: by program, then by triangle, and row-major
    // in each triangle. Fixed in size, for tiles whose every pixel shows its own triangle.
    struct PixelStream
    {
        static constexpr size_t ENTRIES = TILE_PIXELS + MAX_LANES; // a vector may start at the last one
        static constexpr size_t HASH_SIZE = size_t{ 2 } * TILE_PIXELS;

        uint16_t pixel[ENTRIES] = {};    // its index in the tile
        uint16_t triangle[ENTRIES] = {}; // and that of its triangle in `ids`
        uint64_t ids[TILE_PIXELS] = {};  // draw-instance in the high half, primitive in the low one
        // What the sort works in: per pixel its triangle, by hash a triangle, and per triangle its
        // program, its pixels and where the next one goes.
        uint16_t triangle_of[TILE_PIXELS] = {};
        uint16_t by_hash[HASH_SIZE] = {};
        uint32_t program[TILE_PIXELS] = {};
        uint16_t count[TILE_PIXELS] = {};
        uint16_t place[TILE_PIXELS] = {};
    };

    // What shade_tile and shade_fragments order their pixels in.
    struct ShadeScratch
    {
        PixelStream *stream = nullptr;
        ProgramRange *programs = nullptr; // one per program of the scene, all empty between calls
        uint32_t *runs = nullptr;         // room for every run of the arena
    };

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
