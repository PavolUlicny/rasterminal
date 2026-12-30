#pragma once

// What the settings and the terminal's answers mean for the presenter, and what the viewer takes from
// the presenter it gets.

#include "src/app/common/supersample.h"
#include "src/output/adapt/frame_sender.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>

namespace app
{
    [[nodiscard]] ColorMode color_mode(const viewer::Settings &settings, const terminal::Capabilities &caps);

    // --graphics, or the terminal's best for auto.
    [[nodiscard]] output::Protocol
    choose_protocol(viewer::Graphics option, const terminal::Capabilities &caps, terminal::CellMetrics cell);

    // A forced protocol the terminal did not answer for still runs, since some terminals show
    // it without saying so, but the bar says why the screen may fill with text or stay blank.
    [[nodiscard]] std::optional<std::string>
    undetected_protocol(viewer::Graphics option, const terminal::Capabilities &caps);

    [[nodiscard]] output::PresenterOptions presenter_options(const viewer::Settings &settings, ColorMode color);

    // --target-fps, --motion-quality, how the terminal can be timed, and what its answers so far say
    // about the link.
    [[nodiscard]] output::FrameSender::Options
    sender_options(const viewer::Settings &settings, output::Protocol protocol, const terminal::Capabilities &caps);

    // Frame rate limits from --max-fps, which a higher --target-fps raises. None: no limit.
    struct FrameLimits
    {
        std::optional<uint32_t> animation; // the scene moves by itself
        std::optional<uint32_t> drag;      // only the user moves it
    };
    [[nodiscard]] FrameLimits frame_limits(const viewer::Settings &settings);

    struct CloseFile
    {
        // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the unique_ptr below owns it
        void operator()(std::FILE *file) const { std::fclose(file); }
    };
    using OutputLog = std::unique_ptr<std::FILE, CloseFile>;

    // The file named by RASTERMINAL_OUTPUT_LOG, for every decision the sender takes. None when it is
    // unset or cannot be opened.
    [[nodiscard]] OutputLog open_output_log();

    // The look defaults `protocol` shows with; `color` is the blocks presenter's mode.
    [[nodiscard]] viewer::PresenterDefaults presenter_defaults(output::Protocol protocol, ColorMode color);

    inline constexpr SampleBudgets BLOCKS_SAMPLE_BUDGETS = { .cpu = sample_budget_at(200, 224, 4, 94),
                                                             .gpu = sample_budget_at(200, 224, 4, 26) };
    inline constexpr SampleBudgets SIXEL_SAMPLE_BUDGETS = { .cpu = sample_budget_at(1280, 720, 1, 127),
                                                            .gpu = sample_budget_at(1280, 720, 4, 191) };
    inline constexpr SampleBudgets KITTY_SAMPLE_BUDGETS = { .cpu = sample_budget_at(1280, 720, 1, 170),
                                                            .gpu = sample_budget_at(1280, 720, 4, 243) };
    [[nodiscard]] constexpr SampleBudgets sample_budgets(output::Protocol protocol) noexcept
    {
        switch (protocol)
        {
        case output::Protocol::Blocks:
            return BLOCKS_SAMPLE_BUDGETS;
        case output::Protocol::Sixel:
            return SIXEL_SAMPLE_BUDGETS;
        case output::Protocol::Kitty:
            break;
        }
        return KITTY_SAMPLE_BUDGETS;
    }
    [[nodiscard]] Sampling sampling(output::Protocol protocol, const output::Traits &traits) noexcept;
} // namespace app
