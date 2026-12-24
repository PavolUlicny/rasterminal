#pragma once

// The memory a tile's passes work in, one SlotScratch per slot of the thread pool.

#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/frame/frame_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace render::cpu
{
    // Allocates for the widest vector any level loads: malloc aligns to 8 bytes on 32-bit systems.
    template <class T> struct LaneAllocator
    {
        using value_type = T;
        static constexpr std::align_val_t ALIGNMENT{ sizeof(float) * MAX_LANES };

        LaneAllocator() = default;
        // cppcheck-suppress noExplicitConstructor
        template <class U> constexpr explicit(false) LaneAllocator(const LaneAllocator<U> & /*other*/) noexcept {}

        // The standard library's containers call both.
        // cppcheck-suppress unusedFunction
        [[nodiscard]] T *allocate(size_t count)
        {
            return static_cast<T *>(::operator new(count * sizeof(T), ALIGNMENT));
        }
        // cppcheck-suppress unusedFunction
        void deallocate(T *p, size_t /*count*/) noexcept { ::operator delete(p, ALIGNMENT); }

        template <class U> constexpr bool operator==(const LaneAllocator<U> & /*other*/) const noexcept { return true; }
    };
    template <class T> using LaneVector = std::vector<T, LaneAllocator<T>>;

    // Frees a vector's buffer: assigning {} would keep it.
    template <class Vector> void release(Vector &values)
    {
        Vector().swap(values);
    }

    // Sizes `values` to `count` elements, allocating no more than that, or frees the buffer for 0.
    template <class Vector> void fit(Vector &values, size_t count)
    {
        if (count == 0)
        {
            release(values);
            return;
        }
        values.reserve(count);
        values.resize(count);
    }

    // One tile's visibility targets, row-major with a stride of TILE_SIZE.
    struct alignas(sizeof(float) * MAX_LANES) TileTargets
    {
        std::array<float, TILE_PIXELS> depth{};
        std::array<uint32_t, TILE_PIXELS> instance{};
        std::array<uint32_t, TILE_PIXELS> primitive{};
    };

    // The back end's passes, which each slot times, in the order of the frame stats.
    enum class Pass : uint8_t
    {
        Raster,
        AoPrepass,
        AoMain,
        AoRaster, // the tile's raster again before shading it
        AoDenoise,
        Shading,
        Transparency,
        Backdrop,
        BackdropMips,
        Composite,
        Average,
        Fxaa,
        Count
    };
    inline constexpr size_t PASSES = static_cast<size_t>(Pass::Count);

    // How much an arena holds, or what a tile needs.
    struct ArenaRoom
    {
        uint32_t fragments = 0;
        uint32_t runs = 0;

        // The memory of the fragments' `planes` planes, the runs and the resolve's lists.
        [[nodiscard]] uint64_t bytes(size_t planes) const noexcept;
        // This room if it takes at most `limit` bytes, or else the largest in its proportions that
        // does, but at least one whole run.
        [[nodiscard]] ArenaRoom within(uint64_t limit, size_t planes) const noexcept;

        bool operator==(const ArenaRoom &) const = default;
    };

    // What one pool slot keeps between the passes of its tiles, a cache line apart from the next
    // slot.
    struct alignas(64) SlotScratch
    {
        TileTargets targets;
        // The frame's planes (FramePlan::planes) in the order of Plane, TILE_PIXELS each.
        LaneVector<float> plane_buffer;
        std::array<float *, PLANES> plane_at{};
        // The denoise's scratch (AO_HALO_FLOATS) and the final codes of the slot's tile, while
        // frames render with AO.
        LaneVector<float> ao_halo;
        LaneVector<uint8_t> ao_codes;
        // The order the tile's pixels shade in, and per program its share of an order.
        alignas(sizeof(float) * MAX_LANES) PixelStream stream;
        std::vector<ProgramRange> programs;
        // The transparent fragments of one tile, `arena_planes` planes of `room` fragments each, their
        // runs and the resolve's lists, sized to the most any tile has had since the scene was
        // uploaded, up to the cap; empty while no frame had blend draws.
        ArenaRoom room;
        size_t arena_planes = 0;
        LaneVector<float> fragments;
        std::vector<FragmentRun> runs;
        std::vector<uint32_t> run_order;
        std::vector<uint64_t> run_keys;
        std::vector<ResolveScratch::Entry> pixel_list;
        // MipScratch's floats for the backdrop's widest built mip, while frames refract.
        LaneVector<float> mip_rows;
        bool truncated = false;          // this frame dropped fragments of a row past the cap
        std::array<double, PASSES> ms{}; // this frame's, by pass

        // Fits the slot to a frame of a scene with `program_count` programs. Planes the frame does not
        // use are freed.
        void begin(const FramePlan &plan, size_t program_count);

        // Gives the arena exactly `wanted`, without its contents.
        void fit_arena(const ArenaRoom &wanted, size_t planes);

        // The planes of `set`, a subset of the frame's, and null for the rest.
        [[nodiscard]] TilePlanes planes(PlaneSet set) const noexcept;

        [[nodiscard]] FragmentArena arena(uint32_t row_begin, uint32_t row_end) noexcept;
        // Shading and the resolve order the arena's runs in the same list, one after the other.
        [[nodiscard]] ShadeScratch shade_lists() noexcept;
        [[nodiscard]] ResolveScratch resolve_lists() noexcept;

        [[nodiscard]] double &time(Pass pass) noexcept { return ms[static_cast<size_t>(pass)]; }
    };
} // namespace render::cpu
