#include "src/render/cpu/frame/tile_runner.h"

#include "src/platform/thread_pool.h"
#include "src/render/backend.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/frame/frame_plan.h"
#include "src/render/cpu/frame/scratch.h"
#include "src/render/cpu/front/front_end.h"
#include "src/render/cpu/kernels.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <ratio>
#include <vector>

namespace render::cpu
{
    namespace
    {
        // Rows of a backdrop level one range of the pool fills.
        constexpr size_t MIP_ROWS = 8;

        constexpr PlaneSet OVERLAY =
            plane_set(Plane::OverlayR, Plane::OverlayG, Plane::OverlayB, Plane::OverlayCoverage);
        constexpr PlaneSet BACKDROP_DEPTHS = plane_set(Plane::BackdropDepth, Plane::RefractingDepth);
        // What a tile without transparent fragments lacks.
        constexpr PlaneSet TRANSPARENCY_PLANES =
            plane_set(Plane::TransmittanceG, Plane::TransmittanceB) | BACKDROP_DEPTHS;

        ArenaRoom larger(const ArenaRoom &a, const ArenaRoom &b) noexcept
        {
            return { .fragments = std::max(a.fragments, b.fragments), .runs = std::max(a.runs, b.runs) };
        }

        double ms_between(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to)
        {
            return std::chrono::duration<double, std::milli>(to - from).count();
        }

        const char *name_of(Pass pass)
        {
            switch (pass)
            {
            case Pass::Raster:
                return "raster";
            case Pass::AoPrepass:
                return "ao prepass";
            case Pass::AoMain:
                return "ao";
            case Pass::AoRaster:
                return "ao raster";
            case Pass::AoDenoise:
                return "ao denoise";
            case Pass::Shading:
                return "shading";
            case Pass::Transparency:
                return "transparency";
            case Pass::Backdrop:
                return "backdrop";
            case Pass::BackdropMips:
                return "backdrop mips";
            case Pass::Composite:
                return "composite";
            case Pass::Average:
                return "average";
            case Pass::Fxaa:
                return "fxaa";
            case Pass::Count:
                break;
            }
            return "";
        }

        bool has_pass(const FrameJob &job, Pass pass)
        {
            switch (pass)
            {
            case Pass::AoPrepass:
            case Pass::AoMain:
            case Pass::AoRaster:
            case Pass::AoDenoise:
                return job.plan->occluded;
            case Pass::Transparency:
                return job.plan->blended;
            case Pass::Backdrop:
                return job.plan->refracts;
            case Pass::BackdropMips:
                return job.plan->refracts && job.inputs->backdrop->built_top > 0;
            case Pass::Average:
                return !job.plan->direct;
            case Pass::Fxaa:
                return job.inputs->output.encoded != nullptr;
            case Pass::Raster:
            case Pass::Shading:
            case Pass::Composite:
            case Pass::Count:
                break;
            }
            return true;
        }

        // Whether a Wireframe segment reaches the tile, without which a Wireframe frame's tile
        // neither draws nor composites an overlay.
        bool reaches_wire(const TileJob &tile)
        {
            return std::any_of(
                tile.wire_chunks, tile.wire_chunks + tile.wire_chunk_count, [&tile](const BinChunk &chunk)
                { return chunk.tile_start[tile.tile + 1] != chunk.tile_start[tile.tile]; }
            );
        }

        // Fills `floor` for the second run's transparency: the tile's depth, raised at each
        // refracting pixel to just behind the refracting fragment. The fragments behind it are in
        // the backdrop, so the blend raster leaves them out, and the fragments in front and the
        // refracting one stay as the first run found them.
        void refracting_floor(const FrameInputs &inputs, const TileJob &tile, float *floor)
        {
            const Backdrop &backdrop = *inputs.backdrop;
            std::copy_n(tile.depth, TILE_PIXELS, floor);
            const uint32_t columns = std::min(TILE_SIZE, inputs.view.width - tile.x);
            const uint32_t rows = std::min(TILE_SIZE, inputs.view.height - tile.y);
            for (uint32_t y = 0; y < rows; ++y)
            {
                const float *refracting =
                    backdrop.refracting_depth + (size_t{ tile.y + y } * backdrop.depth_stride) + tile.x;
                for (uint32_t x = 0; x < columns; ++x)
                {
                    const float j = refracting[x];
                    float &d = floor[(size_t{ y } * TILE_SIZE) + x];
                    if (j > 0.0f)
                    {
                        d = std::max(d, std::nextafter(j, 0.0f));
                    }
                }
            }
        }
    } // namespace

    TileJob tile_job(const FrontEnd &front_end, size_t tile, TileTargets &targets, const FrameInputs &inputs) noexcept
    {
        const uint32_t tiles_x = front_end.tiles_x();
        return { .chunks = front_end.chunks().data(),
                 .chunk_count = front_end.chunks().size(),
                 .blend_chunks = front_end.blend_chunks().data(),
                 .blend_chunk_count = front_end.blend_chunks().size(),
                 .tile = static_cast<uint32_t>(tile),
                 .x = static_cast<uint32_t>(tile % tiles_x) * TILE_SIZE,
                 .y = static_cast<uint32_t>(tile / tiles_x) * TILE_SIZE,
                 .depth = targets.depth.data(),
                 .instance = targets.instance.data(),
                 .primitive = targets.primitive.data(),
                 .inputs = &inputs,
                 .element_draws = front_end.element_draws().data(),
                 .element_draw_count = front_end.element_draws().size(),
                 .wire_chunks = front_end.wire_chunks().data(),
                 .wire_chunk_count = front_end.wire_chunks().size(),
                 .wire_draws = front_end.wire_draws().data(),
                 .wire_draw_count = front_end.wire_draws().size() };
    }

    void TileRunner::new_scene(uint64_t arena_bytes, bool transmission)
    {
        // The slots' arenas hold the old scene's deepest tile.
        release_memory();
        m_arena_bytes = arena_bytes;
        m_fragment_planes = transmission ? FRAGMENT_PLANES : LAYER_PLANES;
    }

    void TileRunner::release_memory()
    {
        release(m_slots);
        release(m_tile_refracts);
        release(m_refracting);
    }

    void TileRunner::run(const FrameJob &job)
    {
        const uint32_t tiles_x = job.front_end->tiles_x();
        const uint32_t tiles_y = job.front_end->tiles_y();
        const size_t tile_count = size_t{ tiles_x } * tiles_y;
        m_slots.resize(m_pool.concurrency());
        for (SlotScratch &slot : m_slots)
        {
            slot.begin(*job.plan, job.inputs->scene.program_count);
            const bool mips = job.plan->refracts && job.inputs->backdrop->built_top > 0;
            fit(slot.mip_rows, mips ? MipScratch::floats_for(job.inputs->backdrop->levels.at(1).width) : 0);
        }
        for (const Step step : job.plan->sequence())
        {
            switch (step)
            {
            case Step::OcclusionDepth:
                occlusion_depth(job);
                break;
            case Step::Occlusion:
                occlusion(job);
                break;
            case Step::Tiles:
                if (job.plan->refracts)
                {
                    m_tile_refracts.assign(tile_count, 0);
                }
                tiles(job, step, tile_count);
                break;
            case Step::BackdropMips:
                backdrop_mips(*job.inputs->backdrop);
                break;
            case Step::RefractingTiles:
                m_refracting.clear();
                for (size_t t = 0; t < tile_count; ++t)
                {
                    if (m_tile_refracts[t] != 0)
                    {
                        m_refracting.push_back(static_cast<uint32_t>(t));
                    }
                }
                tiles(job, step, m_refracting.size());
                break;
            case Step::Seams:
                seams(job.inputs->output, tiles_x, tiles_y);
                break;
            case Step::Fxaa:
                fxaa(job.inputs->output);
                break;
            }
        }
        if (job.plan->blended)
        {
            // The pool hands tiles to slots in no fixed order, so every slot keeps the most room any
            // slot needed, at most the cap; otherwise the next frame could still grow one.
            const ArenaRoom most = std::accumulate(
                m_slots.begin(), m_slots.end(), ArenaRoom{},
                [](const ArenaRoom &room, const SlotScratch &slot) { return larger(room, slot.room); }
            );
            for (SlotScratch &slot : m_slots)
            {
                slot.fit_arena(most.within(m_arena_bytes, m_fragment_planes), m_fragment_planes);
            }
        }
    }

    void TileRunner::report(const FrameJob &job, double wall_ms, FrameStats &stats) const
    {
        std::array<double, PASSES> sums{};
        for (const SlotScratch &slot : m_slots)
        {
            for (size_t p = 0; p < PASSES; ++p)
            {
                sums.at(p) += slot.ms.at(p);
            }
        }
        const double total = std::accumulate(sums.begin(), sums.end(), 0.0);
        const double share = total > 0.0 ? wall_ms / total : 0.0;
        stats.truncated = std::ranges::any_of(m_slots, &SlotScratch::truncated);
        for (size_t p = 0; p < PASSES; ++p)
        {
            const Pass pass = static_cast<Pass>(p);
            if (has_pass(job, pass))
            {
                stats.passes.push_back({ .pass = name_of(pass), .ms = sums.at(p) * share });
            }
        }
    }

    void TileRunner::occlusion_depth(const FrameJob &job)
    {
        m_pool.parallel_for(
            size_t{ job.front_end->tiles_x() } * job.front_end->tiles_y(), 1,
            [this, &job](size_t first, size_t end, size_t slot)
            {
                SlotScratch &scratch = m_slots[slot];
                for (size_t t = first; t < end; ++t)
                {
                    const TileJob tile = tile_job(*job.front_end, t, scratch.targets, *job.inputs);
                    const Clock::time_point begin = Clock::now();
                    m_kernels.raster_tile(tile);
                    const Clock::time_point rastered = Clock::now();
                    m_kernels.ao_prepass_tile(*job.inputs, *job.ao, tile);
                    scratch.time(Pass::Raster) += ms_between(begin, rastered);
                    scratch.time(Pass::AoPrepass) += ms_between(rastered, Clock::now());
                }
            }
        );
    }

    void TileRunner::occlusion(const FrameJob &job)
    {
        m_pool.parallel_for(
            size_t{ job.front_end->tiles_x() } * job.front_end->tiles_y(), 1,
            [this, &job](size_t first, size_t end, size_t slot)
            {
                SlotScratch &scratch = m_slots[slot];
                const Clock::time_point begin = Clock::now();
                for (size_t t = first; t < end; ++t)
                {
                    m_kernels.ao_tile(*job.ao, tile_job(*job.front_end, t, scratch.targets, *job.inputs));
                }
                scratch.time(Pass::AoMain) += ms_between(begin, Clock::now());
            }
        );
    }

    void TileRunner::tiles(const FrameJob &job, Step step, size_t count)
    {
        m_pool.parallel_for(
            count, 1,
            [this, &job, step](size_t first, size_t end, size_t slot)
            {
                for (size_t i = first; i < end; ++i)
                {
                    run_tile(job, step, step == Step::RefractingTiles ? m_refracting[i] : i, m_slots[slot]);
                }
            }
        );
    }

    // The AO steps drew the tile too, but a slot keeps one tile's targets.
    void TileRunner::run_tile(const FrameJob &job, Step step, size_t t, SlotScratch &scratch)
    {
        TileJob tile = tile_job(*job.front_end, t, scratch.targets, *job.inputs);
        const Clock::time_point begin = Clock::now();
        m_kernels.raster_tile(tile);
        const Clock::time_point rastered = Clock::now();
        if (!job.plan->occluded)
        {
            scratch.time(Pass::Raster) += ms_between(begin, rastered);
            finish_tile(job, step, tile, scratch, rastered);
            return;
        }
        m_kernels.ao_denoise_tile(*job.ao, tile, scratch.ao_halo.data(), scratch.ao_codes.data());
        tile.ao = scratch.ao_codes.data();
        const Clock::time_point denoised = Clock::now();
        scratch.time(Pass::AoRaster) += ms_between(begin, rastered);
        scratch.time(Pass::AoDenoise) += ms_between(rastered, denoised);
        finish_tile(job, step, tile, scratch, denoised);
    }

    void TileRunner::finish_tile(
        const FrameJob &job, Step step, const TileJob &tile, SlotScratch &scratch, Clock::time_point ready
    )
    {
        const FrameInputs &inputs = *job.inputs;
        const bool again = step == Step::RefractingTiles;
        PlaneSet used = job.plan->planes;
        if (inputs.overlay.wire && !reaches_wire(tile))
        {
            used &= ~OVERLAY;
        }
        if (again)
        {
            used &= ~BACKDROP_DEPTHS;
        }
        const TilePlanes gray = scratch.planes(used & ~TRANSPARENCY_PLANES);
        m_kernels.shade_tile(inputs, tile, scratch.shade_lists(), gray);
        const Clock::time_point shaded = Clock::now();

        Resolved resolved;
        const TilePlanes tinted = scratch.planes(used);
        if (job.plan->blended)
        {
            TileJob blend = tile;
            Resolve mode = Resolve::Layers;
            if (again)
            {
                blend.depth = tinted[Plane::DepthFloor];
                refracting_floor(inputs, tile, blend.depth);
                mode = Resolve::Refract;
            }
            else if (job.plan->refracts)
            {
                mode = Resolve::Backdrop;
            }
            resolved = transparency(inputs, blend, tinted, scratch, mode);
        }
        const TilePlanes &planes = resolved.tinted ? tinted : gray;
        Clock::time_point drawn = Clock::now();
        scratch.time(Pass::Shading) += ms_between(ready, shaded);
        scratch.time(Pass::Transparency) += ms_between(shaded, drawn);

        if (job.plan->refracts && !again)
        {
            m_kernels.store_backdrop(inputs, tile, planes);
            const Clock::time_point stored = Clock::now();
            scratch.time(Pass::Backdrop) += ms_between(drawn, stored);
            drawn = stored;
            if (resolved.refracting)
            {
                m_tile_refracts[tile.tile] = 1;
                return;
            }
        }
        m_kernels.composite_tile(inputs, tile, planes);
        const Clock::time_point composited = Clock::now();
        scratch.time(Pass::Composite) += ms_between(drawn, composited);
        if (!job.plan->direct)
        {
            m_kernels.average_tile(inputs, tile, planes);
            scratch.time(Pass::Average) += ms_between(composited, Clock::now());
        }
    }

    FragmentArena
    TileRunner::fragments_of(const TileJob &tile, SlotScratch &scratch, uint32_t begin, uint32_t end) const
    {
        FragmentArena arena = scratch.arena(begin, end);
        m_kernels.raster_blend_tile(tile, arena);
        const ArenaRoom needed{ .fragments = arena.fragments, .runs = arena.run_count };
        if (arena.kept_runs == arena.run_count || needed.bytes(m_fragment_planes) > m_arena_bytes)
        {
            return arena;
        }
        // Room for this and for what the slot had room for, unless that breaks the cap.
        const ArenaRoom both = larger(needed, scratch.room);
        scratch.fit_arena(both.bytes(m_fragment_planes) <= m_arena_bytes ? both : needed, m_fragment_planes);
        arena = scratch.arena(begin, end);
        m_kernels.raster_blend_tile(tile, arena);
        return arena;
    }

    TileRunner::Resolved TileRunner::transparency(
        const FrameInputs &inputs, const TileJob &tile, const TilePlanes &planes, SlotScratch &scratch, Resolve mode
    ) const
    {
        Resolved resolved;
        // Bands of rows still to composite, the next one last. A band with more fragments than the
        // cap splits in two; a single row keeps the runs that fit.
        struct Band
        {
            uint32_t begin = 0;
            uint32_t end = 0;
        };
        std::array<Band, TILE_SIZE> bands{};
        size_t pending = 0;
        bands.at(pending++) = { .begin = 0, .end = TILE_SIZE };
        while (pending > 0)
        {
            const Band band = bands.at(--pending);
            FragmentArena arena = fragments_of(tile, scratch, band.begin, band.end);
            if (arena.run_count == 0 && !resolved.tinted)
            {
                return resolved;
            }
            resolved.tinted = true;
            if (arena.kept_runs < arena.run_count)
            {
                if (band.end - band.begin > 1)
                {
                    const uint32_t middle = band.begin + ((band.end - band.begin) / 2);
                    bands.at(pending++) = { .begin = middle, .end = band.end };
                    bands.at(pending++) = { .begin = band.begin, .end = middle };
                    continue;
                }
                const ArenaRoom needed{ .fragments = arena.fragments, .runs = arena.run_count };
                scratch.fit_arena(needed.within(m_arena_bytes, m_fragment_planes), m_fragment_planes);
                arena = scratch.arena(band.begin, band.end);
                m_kernels.raster_blend_tile(tile, arena);
                scratch.truncated = true;
            }
            if (arena.kept > 0)
            {
                m_kernels.shade_fragments(inputs, tile, scratch.shade_lists(), arena);
            }
            // A band without fragments still sets its rows' transmittance planes.
            const bool refracting =
                m_kernels.resolve_fragments(inputs, tile, arena, scratch.resolve_lists(), planes, mode);
            resolved.refracting = resolved.refracting || refracting;
        }
        return resolved;
    }

    // Each level above 0 comes from the one below, once every row of it is done.
    void TileRunner::backdrop_mips(const Backdrop &backdrop)
    {
        for (uint32_t k = 1; k <= backdrop.built_top; ++k)
        {
            m_pool.parallel_for(
                backdrop.levels.at(k).height, MIP_ROWS,
                [this, &backdrop, k](size_t first, size_t end, size_t slot)
                {
                    const Clock::time_point begin = Clock::now();
                    m_kernels.backdrop_mip_rows(
                        backdrop, k, static_cast<uint32_t>(first), static_cast<uint32_t>(end),
                        { .floats = m_slots[slot].mip_rows.data() }
                    );
                    m_slots[slot].time(Pass::BackdropMips) += ms_between(begin, Clock::now());
                }
            );
        }
    }

    void TileRunner::seams(const Output &output, uint32_t tiles_x, uint32_t tiles_y)
    {
        const uint32_t columns = seam_count(tiles_x);
        m_pool.parallel_for(
            size_t{ columns } + seam_count(tiles_y), 1,
            [this, &output, columns](size_t first, size_t end, size_t slot)
            {
                const Clock::time_point begin = Clock::now();
                for (size_t j = first; j < end; ++j)
                {
                    const bool row = j >= columns;
                    m_kernels.average_seam(output, static_cast<uint32_t>(row ? j - columns : j), row);
                }
                m_slots[slot].time(Pass::Average) += ms_between(begin, Clock::now());
            }
        );
    }

    // In tiles of the output, not of the render.
    void TileRunner::fxaa(const Output &output)
    {
        const uint32_t across = (output.width + TILE_SIZE - 1) / TILE_SIZE;
        const uint32_t down = (output.height + TILE_SIZE - 1) / TILE_SIZE;
        m_pool.parallel_for(
            size_t{ across } * down, 1,
            [this, &output, across](size_t first, size_t end, size_t slot)
            {
                const Clock::time_point begin = Clock::now();
                for (size_t t = first; t < end; ++t)
                {
                    m_kernels.fxaa_tile(
                        output, static_cast<uint32_t>(t % across) * TILE_SIZE,
                        static_cast<uint32_t>(t / across) * TILE_SIZE
                    );
                }
                m_slots[slot].time(Pass::Fxaa) += ms_between(begin, Clock::now());
            }
        );
    }
} // namespace render::cpu
