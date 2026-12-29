#include "src/app/terminal/presentation.h"

#include "src/output/protocol.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <optional>
#include <string>

namespace app
{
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
        if (settings.sixel_colors)
        {
            options.sixel_colors = { .min = settings.sixel_colors->min, .max = settings.sixel_colors->max };
        }
        return options;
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
