#include "src/app/terminal/help.h"
#include "src/version.h"
#include "src/viewer/command_line.h"
#include "src/viewer/settings.h"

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

// The viewer is being rewritten. Until the app module lands, the binary parses its options,
// answers --help and --version, and refuses everything else.
int main(int argc, char *argv[])
{
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    const auto line = viewer::read_command_line(args);
    if (!line)
    {
        return usage_error(line.error());
    }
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
    viewer::Settings settings;
    // The first failing assignment's message is the result, which std::any_of cannot return.
    for (const viewer::Assignment &assignment : line->assignments)
    {
        if (const std::optional<std::string> error = viewer::apply(settings, assignment))
        { // cppcheck-suppress useStlAlgorithm
            return usage_error(*error);
        }
    }
    if (const std::optional<std::string> error = viewer::validate(settings, *line))
    {
        return usage_error(*error);
    }
    std::fputs("rasterminal: not implemented\n", stderr);
    return 1;
}
