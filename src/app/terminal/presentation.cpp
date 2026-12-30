#include "src/app/terminal/presentation.h"

#include "src/app/common/supersample.h"
#include "src/output/adapt/frame_sender.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/query.h"
#include "src/terminal/terminals.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

namespace app
{
    namespace
    {
        // Follows the hand more closely than motion that runs by itself needs.
        constexpr uint32_t DRAG_FPS = 120;
        // In percent. A smaller picture no longer shows what the shape is.
        constexpr viewer::IntegerRange AUTO_MOTION_QUALITY{ .min = 3, .max = 100 };
        // Where nothing tells how far behind the terminal is.
        constexpr uint32_t BLIND_FPS = 10;
        constexpr uint32_t BLIND_BYTES = 5000; // of a moving frame, together 50 KB/s
    } // namespace

    ColorMode color_mode(const viewer::Settings &settings, const terminal::Capabilities &caps)
    {
        switch (settings.color)
        {
        case viewer::ColorDepth::Truecolor:
            return ColorMode::TrueColor;
        case viewer::ColorDepth::Palette256:
            return ColorMode::Palette256;
        case viewer::ColorDepth::Auto:
            break;
        }
        return caps.truecolor ? ColorMode::TrueColor : ColorMode::Palette256;
    }

    output::Protocol
    choose_protocol(viewer::Graphics option, const terminal::Capabilities &caps, terminal::CellMetrics cell)
    {
        switch (option)
        {
        case viewer::Graphics::Auto:
            break;
        case viewer::Graphics::Blocks:
            return output::Protocol::Blocks;
        case viewer::Graphics::Kitty:
            return output::Protocol::Kitty;
        case viewer::Graphics::Sixel:
            return output::Protocol::Sixel;
        }
        return output::auto_protocol(caps, cell);
    }

    std::optional<std::string> undetected_protocol(viewer::Graphics option, const terminal::Capabilities &caps)
    {
        if (option == viewer::Graphics::Kitty && !caps.kitty_graphics)
        {
            return caps.multiplexer == terminal::Multiplexer::TmuxOrScreen
                       ? "--graphics kitty: not passed through tmux or screen"
                       : "--graphics kitty: the terminal did not report kitty graphics";
        }
        if (option == viewer::Graphics::Sixel && !caps.sixel)
        {
            return "--graphics sixel: the terminal did not report sixel";
        }
        return std::nullopt;
    }

    output::PresenterOptions presenter_options(const viewer::Settings &settings, ColorMode color)
    {
        output::PresenterOptions options;
        options.color = color;
        if (settings.glyphs != viewer::Glyphs::Auto)
        {
            options.glyphs =
                settings.glyphs == viewer::Glyphs::Full ? terminal::BlockGlyphs::Full : terminal::BlockGlyphs::Reduced;
        }
        if (settings.sixel_colors)
        {
            options.sixel_colors = { .min = static_cast<int>(settings.sixel_colors->min),
                                     .max = static_cast<int>(settings.sixel_colors->max) };
        }
        return options;
    }

    FrameLimits frame_limits(const viewer::Settings &settings)
    {
        FrameLimits limits{ .animation = settings.max_fps,
                            .drag = settings.max_fps_given ? settings.max_fps : DRAG_FPS };
        const uint32_t target = settings.target_fps.value_or(0);
        for (std::optional<uint32_t> *limit : { &limits.animation, &limits.drag })
        {
            if (*limit)
            {
                *limit = std::max(**limit, target);
            }
        }
        return limits;
    }

    output::FrameSender::Options
    sender_options(const viewer::Settings &settings, output::Protocol protocol, const terminal::Capabilities &caps)
    {
        output::FrameSender::Options options;
        options.target_fps = settings.target_fps;
        if (settings.max_fps_given)
        {
            options.max_fps = settings.max_fps;
        }
        const viewer::IntegerRange quality = settings.motion_quality.value_or(AUTO_MOTION_QUALITY);
        options.worst = quality.min;
        options.best = quality.max;
        options.local = protocol == output::Protocol::Kitty && caps.kitty_shared_memory;
        if (caps.hides_link)
        {
            options.target_fps =
                settings.target_fps.value_or(std::min(BLIND_FPS, settings.max_fps.value_or(BLIND_FPS)));
            if (!settings.target_fps && !settings.motion_quality)
            {
                options.most_per_frame = BLIND_BYTES;
            }
        }
        else if (caps.answers_status)
        {
            options.question = output::Question::Status;
        }
        else if (caps.answers_attributes)
        {
            options.question = output::Question::DeviceAttributes;
        }
        if (caps.passes_color_question)
        {
            options.carrier = terminal::QUERY_COLOR;
        }
        options.most_per_cell = caps.quirks.most_bytes_per_cell;
        // The answer covers what the environment does not name, as after sudo or in a container.
        options.starts_small = !options.local && (caps.over_ssh || caps.slow_answer);
        return options;
    }

    Sampling sampling(output::Protocol protocol, const output::Traits &traits) noexcept
    {
        return { .budgets = sample_budgets(protocol),
                 .most_kept = traits.averages_up_to,
                 .point_scale = traits.point_scale };
    }

    OutputLog open_output_log()
    {
        const char *name = std::getenv("RASTERMINAL_OUTPUT_LOG"); // NOLINT(concurrency-mt-unsafe)
        OutputLog log(name == nullptr ? nullptr : std::fopen(name, "w"));
        if (log)
        {
            constexpr size_t BUFFER = 65536; // more than the sender writes between two flushes
            std::setvbuf(log.get(), nullptr, _IOFBF, BUFFER);
        }
        return log;
    }

    viewer::PresenterDefaults presenter_defaults(output::Protocol protocol, ColorMode color)
    {
        switch (protocol)
        {
        case output::Protocol::Blocks:
            return color == ColorMode::Palette256 ? viewer::BLOCKS_256_DEFAULTS : viewer::BLOCKS_DEFAULTS;
        case output::Protocol::Sixel:
            return viewer::SIXEL_DEFAULTS;
        case output::Protocol::Kitty:
            break;
        }
        return viewer::KITTY_DEFAULTS;
    }
} // namespace app
