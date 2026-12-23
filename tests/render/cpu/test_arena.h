#pragma once

// The memory of a fragment arena, for tests that call the transparency kernels by hand.

#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/kernels.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace render::cpu::checks
{
    struct TestArena
    {
        std::vector<float> floats;
        std::vector<FragmentRun> runs;
        std::vector<uint32_t> order;
        std::vector<uint64_t> keys;
        std::vector<ResolveScratch::Entry> pixel;
        FragmentArena arena;

        // `value` fills the planes.
        TestArena(uint32_t fragments, uint32_t run_count, size_t planes, float value)
            : floats(planes * (size_t{ fragments } + MAX_LANES), value), runs(run_count), order(run_count),
              keys(run_count), pixel(run_count)
        {
            for (size_t p = 0; p < planes; ++p)
            {
                arena.planes.at(p) = floats.data() + (p * (size_t{ fragments } + MAX_LANES));
            }
            arena.runs = runs.data();
            arena.fragment_room = fragments;
            arena.run_room = run_count;
        }

        ~TestArena() = default;
        // A copy's views would point into the original.
        TestArena(const TestArena &) = delete;
        TestArena &operator=(const TestArena &) = delete;
        TestArena(TestArena &&) = default;
        TestArena &operator=(TestArena &&) = default;

        [[nodiscard]] ResolveScratch lists() { return { order.data(), keys.data(), pixel.data() }; }
    };

    // The job's transparent fragments, all of them, with their depths.
    inline TestArena rastered(const Kernels &kernels, const TileJob &job, size_t planes = LAYER_PLANES)
    {
        FragmentArena counted;
        kernels.raster_blend_tile(job, counted);
        TestArena out(counted.fragments, counted.run_count, planes, 0.0f);
        kernels.raster_blend_tile(job, out.arena);
        return out;
    }
} // namespace render::cpu::checks
