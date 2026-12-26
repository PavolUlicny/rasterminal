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

    // The largest factor at or below `requested` for which a width * factor by height * factor
    // render fits `limits`: its largest dimension, its pixel count and its target memory budget. Fails
    // naming the limit when even factor 1 does not fit.
    [[nodiscard]] platform::Expected<SupersampleFit, std::string>
    fit_supersample(uint32_t requested, uint32_t width, uint32_t height, const render::Limits &limits);

    // Render samples per frame of a width x height output at `factor`.
    [[nodiscard]] constexpr uint64_t samples(uint32_t width, uint32_t height, uint32_t factor) noexcept
    {
        return uint64_t{ width } * height * factor * factor;
    }

    // --supersample auto is the largest factor whose samples per frame fit a budget measured per
    // output and backend kind. The rule (frame, render and encode, under 33 ms on five scenes;
    // error against a 256-sample render at least 10% below F - 1's) picked factor F at the
    // output's reference size, blocks at 200x112 cells (200x224 pixels), sixel and kitty at
    // 1280x720, with a slowest frame of T ms. The budget is the samples whose frame, scaled from
    // T in proportion to samples, reaches 33 ms: the encode does not grow with the factor, so the
    // scaling overestimates the time and the budget stays under the limit. CPU frames come from
    // the CPU backend, GPU frames from an integrated GPU (Radeon 780M).
    [[nodiscard]] constexpr uint64_t
    sample_budget_at(uint32_t width, uint32_t height, uint32_t factor, uint32_t slowest_ms_tenths) noexcept
    {
        return samples(width, height, factor) * 330 / slowest_ms_tenths;
    }

    struct SampleBudgets
    {
        uint64_t cpu = 0;
        uint64_t gpu = 0;
    };
    inline constexpr SampleBudgets BLOCKS_SAMPLE_BUDGETS = { .cpu = sample_budget_at(200, 224, 4, 94),
                                                             .gpu = sample_budget_at(200, 224, 4, 26) };
    inline constexpr SampleBudgets SIXEL_SAMPLE_BUDGETS = { .cpu = sample_budget_at(1280, 720, 1, 127),
                                                            .gpu = sample_budget_at(1280, 720, 4, 191) };
    inline constexpr SampleBudgets KITTY_SAMPLE_BUDGETS = { .cpu = sample_budget_at(1280, 720, 1, 170),
                                                            .gpu = sample_budget_at(1280, 720, 4, 243) };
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

    // The same for a session that is already drawing. A larger window or another look must not end
    // it over the memory budget, which is an estimate, so factor 1 goes past the budget with a note.
    // Only the limits a frame cannot be drawn beyond are an error.
    [[nodiscard]] platform::Expected<SupersampleChoice, std::string> rechoose_supersample(
        std::optional<uint32_t> requested, uint64_t auto_budget, uint32_t width, uint32_t height, render::Limits limits
    );
} // namespace app
