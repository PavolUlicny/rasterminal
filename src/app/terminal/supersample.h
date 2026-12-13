#pragma once

#include "src/output/protocol.h"
#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <cstdint>
#include <optional>
#include <string>

namespace app
{
    struct SupersampleFit
    {
        uint32_t factor = 1;
        // Why the factor is below the requested one, for the note; empty when it is not.
        std::string reduced_by;
    };

    // PLAN 5.9: the largest factor at or below `requested` for which a width * factor by
    // height * factor render fits `limits`, in both its largest dimension and its target memory
    // budget. Fails naming the limit when even factor 1 does not fit.
    [[nodiscard]] platform::Expected<SupersampleFit, std::string>
    fit_supersample(uint32_t requested, uint32_t width, uint32_t height, const render::Limits &limits);

    // Render samples per frame of a width x height output at `factor`.
    [[nodiscard]] constexpr uint64_t samples(uint32_t width, uint32_t height, uint32_t factor) noexcept
    {
        return uint64_t{ width } * height * factor * factor;
    }

    // --supersample auto is the largest factor whose samples per frame fit a budget measured per
    // output and backend kind. Factor F met the rule at the output's reference size W0xH0 (frame,
    // render and encode, under 33 ms on five scenes; error against a 256-sample render at least
    // 10% below F - 1's), so the budget is W0 * H0 * F^2 samples. Blocks were measured at
    // 200x112 cells (200x224 pixels), sixel and kitty at 1280x720. CPU frames come from the CPU
    // backend, GPU frames from an integrated GPU (Radeon 780M). On the CPU, blocks at 4 take at
    // most 10 ms and factor 2 at 1280x720 takes 38 to 42 ms on Sponza's interior; on the 780M
    // every output at 4 stays under 25 ms, so the GPU budgets and the CPU blocks budget are
    // lower bounds.
    struct SampleBudgets
    {
        uint64_t cpu = 0;
        uint64_t gpu = 0;
    };
    inline constexpr SampleBudgets KITTY_SAMPLE_BUDGETS = { .cpu = samples(1280, 720, 1),
                                                            .gpu = samples(1280, 720, 4) };
    inline constexpr SampleBudgets BLOCKS_SAMPLE_BUDGETS = { .cpu = samples(200, 224, 4), .gpu = samples(200, 224, 4) };
    inline constexpr SampleBudgets SIXEL_SAMPLE_BUDGETS = { .cpu = samples(1280, 720, 1),
                                                            .gpu = samples(1280, 720, 4) };
    // --output writes one image, so no frame time bounds it: every factor fits.
    inline constexpr uint64_t PNG_SAMPLE_BUDGET = UINT64_MAX;

    // The budget --supersample auto has with `protocol` on `backend`. A GPU backend on a CPU-type
    // Vulkan device takes the CPU budget: lavapipe renders 2 to 8 times slower than the CPU
    // backend.
    [[nodiscard]] uint64_t sample_budget(output::Protocol protocol, const render::Info &backend);

    // The largest factor up to `max_factor` whose samples at width x height fit `budget`, and at
    // least 1.
    [[nodiscard]] uint32_t budget_factor(uint64_t budget, uint32_t width, uint32_t height, uint32_t max_factor);

    // The factor a run renders at for --supersample (unset: the factor `auto_budget` gives at
    // this size) and the output size,
    // capped to the backend's largest factor, with the note to show when it is below the asked
    // one.
    struct SupersampleChoice
    {
        uint32_t factor = 1;
        std::optional<std::string> note;
    };

    [[nodiscard]] platform::Expected<SupersampleChoice, std::string> choose_supersample(
        std::optional<uint32_t> requested,
        uint64_t auto_budget,
        uint32_t width,
        uint32_t height,
        const render::Limits &limits
    );
} // namespace app
