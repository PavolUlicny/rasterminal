#include "src/app/terminal/bench.h"
#include "src/app/terminal/bindings.h"
#include "src/app/terminal/headless.h"
#include "src/app/terminal/help.h"
#include "src/app/terminal/interactive.h"
#include "src/platform/console.h"
#include "src/platform/memory.h"
#include "src/version.h"
#include "src/viewer/command_line.h"
#include "src/viewer/config.h"
#include "src/viewer/files.h"
#include "src/viewer/formats.h"
#include "src/viewer/info.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <cstdlib>
#endif

namespace
{
    constexpr int USAGE_ERROR = 2;

    int usage_error(const std::string &message)
    {
        std::fprintf(stderr, "rasterminal: %s\nTry 'rasterminal --help'.\n", message.c_str());
        return USAGE_ERROR;
    }

    // `status`, or a failure when what a mode printed did not reach stdout, as on a full disk.
    int flush_stdout(int status)
    {
        if (std::fflush(stdout) != 0 || std::ferror(stdout) != 0)
        {
            std::fputs("rasterminal: cannot write to standard output\n", stderr);
            return status == 0 ? 1 : status;
        }
        return status;
    }

    // Metal has no validation switch of its own: its layers read the environment when the first
    // device is created, and Metal's messages go to stderr. Only here, before any thread starts,
    // since setenv races getenv on other threads. A variable already set wins.
    void enable_metal_validation([[maybe_unused]] bool on)
    {
#if defined(__APPLE__) && defined(__aarch64__)
        if (!on)
        {
            return;
        }
        const char *const variables[][2] = {
            { "MTL_DEBUG_LAYER", "1" },
            { "MTL_DEBUG_LAYER_ERROR_MODE", "nslog" },
            { "MTL_SHADER_VALIDATION", "1" },
            { "MTL_SHADER_VALIDATION_TEXTURE_USAGE", "1" },
            { "MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1" },
        };
        for (const auto &variable : variables)
        {
            // macOS declares setenv in <_stdlib.h>, a private header that <cstdlib> includes.
            setenv(variable[0], variable[1], 0); // NOLINT(concurrency-mt-unsafe,misc-include-cleaner)
        }
#endif
    }
} // namespace

int main(int argc, char *argv[])
{
    platform::set_allocator_policy();
    // Only Windows consoles need these two.
    [[maybe_unused]] const platform::CrashRestore crash_restore;
    [[maybe_unused]] const platform::Utf8ConsoleOutput utf8_output;
    // Parsing, the config and every mode allocate, and a failure in any of them ends with a
    // message rather than std::terminate.
    try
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
            return flush_stdout(0);
        }
        if (line->version)
        {
            std::printf("rasterminal %s\n", RASTERMINAL_VERSION);
            return flush_stdout(0);
        }
        if (line->formats)
        {
            std::fputs(viewer::formats_text().c_str(), stdout);
            return flush_stdout(0);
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
        enable_metal_validation(settings->gpu_validation);
        // A bad binding in the config fails every mode, as a bad option value does.
        const auto bindings = app::make_bindings(*config);
        if (!bindings)
        {
            return usage_error(bindings.error());
        }
        const auto files = viewer::expand_files(line->files);
        if (!files)
        {
            return usage_error(files.error());
        }
        if (line->info)
        {
            return flush_stdout(viewer::print_info(*files, *settings, stdout, stderr));
        }
        if ((settings->bench || settings->output) && files->size() > 1)
        {
            return usage_error(
                std::string(settings->bench ? "--bench" : "--output") + " takes one file, but the paths given name " +
                std::to_string(files->size())
            );
        }
        if (const std::optional<std::string> &path = settings->output)
        {
            return app::render_output(*settings, *path, files->front());
        }
        if (const std::optional<uint32_t> frames = settings->bench)
        {
            return flush_stdout(app::run_bench(*settings, *frames, files->front()));
        }
        return app::run_interactive(*settings, *files, *bindings);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "rasterminal: %s\n", e.what());
        return 1;
    }
}
