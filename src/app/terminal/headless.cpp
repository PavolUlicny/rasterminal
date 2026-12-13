#include "src/app/terminal/headless.h"

#include "src/app/terminal/launch.h"
#include "src/app/terminal/progress_line.h"
#include "src/app/terminal/startup.h"
#include "src/app/terminal/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/output/png/png.h"
#include "src/platform/terminal_io.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <cstdio>
#include <exception>
#include <optional>
#include <string>

namespace app
{
    namespace
    {
        constexpr viewer::PixelSize DEFAULT_OUTPUT_SIZE = { 1920, 1080 };

        int fail(const std::string &message)
        {
            std::fprintf(stderr, "rasterminal: %s\n", message.c_str());
            return 1;
        }
    } // namespace

    std::optional<std::string> unsupported_output(const std::string &path)
    {
        // TODO(6.3): write the PNG to stdout for "-".
        if (path == "-")
        {
            return "--output -: writing the PNG to standard output is not implemented yet";
        }
        // TODO(6.1): expand {model}, {n}, {frame} and {date}, and render sequences for {frame}.
        if (path.find_first_of("{}") != std::string::npos)
        {
            return "--output " + path + ": filename templates and image sequences ({frame}) are not implemented yet";
        }
        return std::nullopt;
    }

    int render_output(const viewer::Settings &settings, const std::string &path, const std::string &file)
    {
        const viewer::PixelSize size = settings.size.value_or(DEFAULT_OUTPUT_SIZE);
        platform::ThreadPool pool(thread_count(settings));
        frame::Look first_look = viewer::launch_look(settings, viewer::PNG_DEFAULTS);
        first_look.dither = true; // PNG output dithers (PLAN 5.9)

        ProgressLine line(stderr, platform::is_tty(2));
        auto loaded = start(settings, file, first_look, pool, line);
        if (!loaded)
        {
            return fail(loaded.error());
        }
        const auto launched =
            launch(settings, **loaded, first_look, PNG_AUTO_SUPERSAMPLE, size.width, size.height, stderr);
        if (!launched)
        {
            return fail(launched.error());
        }

        frame::Runtime runtime((*loaded)->scene, &pool);
        frame::FrameDesc desc;
        try
        {
            runtime.update(launched->input, desc);
            print_notes(runtime.notes(), stderr);
            const render::Image &image = (*loaded)->backend->render(desc);
            std::string error;
            if (!output::write_png(image, path, error))
            {
                return fail(path + ": " + error);
            }
        }
        catch (const std::exception &e)
        {
            return fail(e.what());
        }
        return 0;
    }
} // namespace app
