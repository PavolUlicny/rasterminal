#include "src/render/cpu/frame/scratch.h"

#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/frame/frame_plan.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    namespace
    {
        // Floats from one fragment plane to the next, with what FragmentArena asks for past the room.
        size_t plane_stride(uint32_t fragments) noexcept
        {
            return ((size_t{ fragments } + MAX_LANES - 1) / MAX_LANES * MAX_LANES) + MAX_LANES;
        }

        constexpr uint64_t RUN_BYTES =
            sizeof(FragmentRun) + sizeof(uint32_t) + sizeof(uint64_t) + sizeof(ResolveScratch::Entry);
    } // namespace

    uint64_t ArenaRoom::bytes(size_t planes) const noexcept
    {
        return (uint64_t{ fragments } * planes * sizeof(float)) + (uint64_t{ runs } * RUN_BYTES);
    }

    ArenaRoom ArenaRoom::within(uint64_t limit, size_t planes) const noexcept
    {
        const uint64_t needed = bytes(planes);
        if (needed <= limit)
        {
            return *this;
        }
        const double share = static_cast<double>(limit) / static_cast<double>(needed);
        const auto part = [share](uint32_t count, uint32_t least)
        { return std::max(static_cast<uint32_t>(static_cast<double>(count) * share), least); };
        return { .fragments = part(fragments, RUN_PIXELS), .runs = part(runs, 1) };
    }

    void SlotScratch::begin(const FramePlan &plan, size_t program_count)
    {
        const size_t floats = static_cast<size_t>(std::popcount(plan.planes)) * TILE_PIXELS;
        if (plane_buffer.size() != floats)
        {
            release(plane_buffer);
            fit(plane_buffer, floats);
        }
        float *next = plane_buffer.data();
        for (size_t p = 0; p < PLANES; ++p)
        {
            const bool used = (plan.planes >> p & 1U) != 0;
            plane_at.at(p) = used ? next : nullptr;
            next += used ? TILE_PIXELS : 0;
        }
        fit(ao_halo, plan.occluded ? AO_HALO_FLOATS : 0);
        fit(ao_codes, plan.occluded ? TILE_PIXELS : 0);
        fit(programs, program_count);
        truncated = false;
        ms = {};
    }

    void SlotScratch::fit_arena(const ArenaRoom &wanted, size_t planes)
    {
        if (wanted == room && planes == arena_planes)
        {
            return;
        }
        // The old buffers go first, so that no moment holds both.
        release(fragments);
        release(runs);
        release(run_order);
        release(run_keys);
        release(pixel_list);
        room = wanted;
        arena_planes = planes;
        fit(fragments, planes * plane_stride(room.fragments));
        fit(runs, room.runs);
        fit(run_order, room.runs);
        fit(run_keys, room.runs);
        fit(pixel_list, room.runs);
    }

    TilePlanes SlotScratch::planes(PlaneSet set) const noexcept
    {
        TilePlanes out;
        for (size_t p = 0; p < PLANES; ++p)
        {
            out.at[p] = (set >> p & 1U) != 0 ? plane_at[p] : nullptr;
        }
        return out;
    }

    FragmentArena SlotScratch::arena(uint32_t row_begin, uint32_t row_end) noexcept
    {
        FragmentArena out{ .runs = runs.data(),
                           .fragment_room = room.fragments,
                           .run_room = room.runs,
                           .row_begin = row_begin,
                           .row_end = row_end };
        for (size_t p = 0; p < arena_planes; ++p)
        {
            out.planes.at(p) = fragments.data() + (p * plane_stride(room.fragments));
        }
        return out;
    }

    ShadeScratch SlotScratch::shade_lists() noexcept
    {
        return { .stream = &stream, .programs = programs.data(), .runs = run_order.data() };
    }

    ResolveScratch SlotScratch::resolve_lists() noexcept
    {
        return { .order = run_order.data(), .keys = run_keys.data(), .pixel = pixel_list.data() };
    }
} // namespace render::cpu
