#include "src/app/terminal/help.h"
#include "src/version.h"
#include "src/viewer/command_line.h"
#include "src/viewer/config.h"
#include "src/viewer/formats.h"
#include "src/viewer/info.h"

#include <cstdio>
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

// The viewer is being rewritten. Until the app module lands, the binary parses its options and
// config, answers --help, --version, --formats and --info, and refuses everything else.
int main(int argc, char *argv[])
{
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
    if (line->info)
    {
        return viewer::print_info(line->files, *settings, stdout, stderr);
    }
    std::fputs("rasterminal: not implemented\n", stderr);
    return 1;
}
