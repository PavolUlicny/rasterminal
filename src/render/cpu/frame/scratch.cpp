#include "src/render/cpu/frame/scratch.h"

#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/frame/frame_plan.h"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    void SlotScratch::begin(const FramePlan &plan)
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
        truncated = false;
        ms = {};
    }

    void SlotScratch::fit_arena(size_t records, bool transmission)
    {
        fit(fragments, records);
        fit(order, records);
        fit(extras, transmission ? records : 0);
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
        return { .fragments = fragments.data(),
                 .order = order.data(),
                 .capacity = fragments.size(),
                 .row_begin = row_begin,
                 .row_end = row_end,
                 .extras = extras.empty() ? nullptr : extras.data() };
    }
} // namespace render::cpu
