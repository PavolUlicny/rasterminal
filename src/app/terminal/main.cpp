#include "src/app/terminal/bench.h"
#include "src/app/terminal/headless.h"
#include "src/app/terminal/help.h"
#include "src/app/terminal/interactive.h"
#include "src/platform/console.h"
#include "src/platform/memory.h"
#include "src/version.h"
#include "src/viewer/command_line.h"
#include "src/viewer/config.h"
#include "src/viewer/formats.h"
#include "src/viewer/info.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    constexpr int USAGE_ERROR = 2;

    int usage_error(const std::string &message)
    {
        std::fprintf(stderr, "rasterminal: %s\nTry 'rasterminal --help'.\n", message.c_str());
        return USAGE_ERROR;
    }
} // namespace

int main(int argc, char *argv[])
{
    platform::set_allocator_policy();
    // Only Windows consoles need it.
    [[maybe_unused]] const platform::Utf8ConsoleOutput utf8_output;
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    const auto line = viewer::read_command_line(args);
    if (!line)
    {
        return usage_error(line.error());
    }
    // These answer before the config is read, so a broken config cannot block them.
    if (line->help)
    {
        std::fputs(app::help_text().c_str(), stdout);
        return 0;
    }
    if (line->version)
    {
        std::printf("rasterminal %s\n", RASTERMINAL_VERSION);
        return 0;
    }
    if (line->formats)
    {
        std::fputs(viewer::formats_text().c_str(), stdout);
        return 0;
    }
    const auto config = viewer::load_config(*line);
    if (!config)
    {
        return usage_error(config.error());
    }
    const auto settings = viewer::resolve_settings(*config, *line);
    if (!settings)
    {
        return usage_error(settings.error());
    }
    if (const std::optional<std::string> error = viewer::validate(*settings, *line))
    {
        return usage_error(*error);
    }
    // A bad binding in the config fails every mode, as a bad option value does.
    const auto bindings = app::make_bindings(*config);
    if (!bindings)
    {
        return usage_error(bindings.error());
    }
    if (line->info)
    {
        return viewer::print_info(line->files, *settings, stdout, stderr);
    }
    if (settings->output)
    {
        if (const std::optional<std::string> error = app::unsupported_output(*settings->output))
        {
            return usage_error(*error);
        }
    }
    if (settings->bench && line->files.size() > 1)
    {
        return usage_error("--bench takes one file, but " + std::to_string(line->files.size()) + " were given");
    }
    try
    {
        if (const std::optional<std::string> &path = settings->output)
        {
            return app::render_output(*settings, *path, line->files.front());
        }
        if (const std::optional<uint32_t> frames = settings->bench)
        {
            return app::run_bench(*settings, *frames, line->files.front());
        }
        // TODO(6.3): cycle through every file given, and the supported files in a directory.
        return app::run_interactive(*settings, line->files.front(), *bindings);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "rasterminal: %s\n", e.what());
        return 1;
    }
}
