#pragma once

// Runs the steps of a frame's plan over its tiles and its output on the thread pool, and owns the
// memory they work in.

#include "src/render/backend.h"
#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/frame/frame_plan.h"
#include "src/render/cpu/frame/scratch.h"
#include "src/render/cpu/kernels.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ratio>
#include <vector>

namespace platform
{
    class ThreadPool;
}

namespace render::cpu
{
    class FrontEnd;

    [[nodiscard]] inline double
    ms_between(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to)
    {
        return std::chrono::duration<double, std::milli>(to - from).count();
    }

    // Tile `tile` of the front end's last run, drawn into `targets`.
    [[nodiscard]] TileJob
    tile_job(const FrontEnd &front_end, size_t tile, TileTargets &targets, const FrameInputs &inputs) noexcept;

    // What the steps of one frame read.
    struct FrameJob
    {
        const FramePlan *plan = nullptr;
        const FrameInputs *inputs = nullptr; // with the backdrop when the plan refracts
        const FrontEnd *front_end = nullptr;
        const AoFrame *ao = nullptr; // set when the plan is occluded
    };

    class TileRunner
    {
      public:
        TileRunner(platform::ThreadPool &pool, const Kernels &kernels) : m_pool(pool), m_kernels(kernels) {}
        ~TileRunner() = default;

        TileRunner(const TileRunner &) = delete;
        TileRunner &operator=(const TileRunner &) = delete;
        TileRunner(TileRunner &&) = delete;
        TileRunner &operator=(TileRunner &&) = delete;

        // Starts over for a new scene: each slot may hold `arena_bytes` of transparent fragments,
        // which need more of FragmentPlane when a material transmits, and all of it when one disperses.
        void new_scene(uint64_t arena_bytes, const prep::TransmissionFacts &transmission);

        // Frees everything the slots hold.
        void release_memory();

        // Runs the plan's steps in order.
        void run(const FrameJob &job);

        // Appends the last run's passes to `stats`, splitting `wall_ms` between them in proportion
        // to the thread time each took, and says whether it dropped fragments. Lists the passes the
        // plan has, whatever time they took.
        void report(const FrameJob &job, double wall_ms, FrameStats &stats) const;

      private:
        using Clock = std::chrono::steady_clock;

        void occlusion_depth(const FrameJob &job);
        void occlusion(const FrameJob &job);
        // Runs `count` tiles through `step`: every tile of the frame, or those in m_refracting.
        void tiles(const FrameJob &job, Step step, size_t count);
        void backdrop_mips(const Backdrop &backdrop);
        void seams(const Output &output, uint32_t tiles_x, uint32_t tiles_y);
        void fxaa(const Output &output);

        void run_tile(const FrameJob &job, Step step, size_t tile, SlotScratch &scratch);
        // The passes after the tile's visibility targets are drawn, timed from `ready`.
        void
        finish_tile(const FrameJob &job, Step step, const TileJob &tile, SlotScratch &scratch, Clock::time_point ready);

        // What transparency left of a tile.
        struct Resolved
        {
            bool tinted = false;     // it has fragments, and the planes their transmittance
            bool refracting = false; // a pixel has a refracting fragment
        };
        // Rasters the transparent fragments of rows [begin, end) of the tile, with more room when they
        // need it and the cap allows.
        [[nodiscard]] FragmentArena
        fragments_of(const TileJob &tile, SlotScratch &scratch, uint32_t begin, uint32_t end) const;
        // Rasters the tile's transparent fragments against tile.depth, shades them and resolves them
        // as `mode` says over what shade_tile wrote to `planes`, unless the tile has none.
        Resolved transparency(
            const FrameInputs &inputs, const TileJob &tile, const TilePlanes &planes, SlotScratch &scratch, Resolve mode
        ) const;

        platform::ThreadPool &m_pool;
        const Kernels &m_kernels;
        std::vector<SlotScratch> m_slots; // per pool slot
        uint64_t m_arena_bytes = 0;       // of transparent fragments per slot, at most
        size_t m_fragment_planes = LAYER_PLANES;
        // Per tile of a refracting frame, whether a pixel has a refracting fragment, and those tiles.
        std::vector<uint8_t> m_tile_refracts;
        std::vector<uint32_t> m_refracting;
    };
} // namespace render::cpu
