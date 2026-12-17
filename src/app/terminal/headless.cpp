#include "src/app/terminal/headless.h"

#include "src/app/terminal/launch.h"
#include "src/app/terminal/progress_line.h"
#include "src/app/terminal/startup.h"
#include "src/app/terminal/supersample.h"
#include "src/frame/animation.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/output/png/png.h"
#include "src/platform/progress.h"
#include "src/platform/terminal_io.h"
#include "src/platform/thread_pool.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/viewer/filename_template.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <exception>
#include <memory>
#include <string>
#include <utility>

namespace app
{
    namespace
    {
        constexpr viewer::PixelSize DEFAULT_OUTPUT_SIZE = { 1920, 1080 };
        // Over 90 hours at 30 fps: a longer sequence comes from a mistaken option, as a tiny
        // --animation-speed.
        constexpr uint64_t MAX_SEQUENCE_FRAMES = 10'000'000;

        int fail(const std::string &message)
        {
            std::fprintf(stderr, "rasterminal: %s\n", message.c_str());
            return 1;
        }

        void note(const std::string &message)
        {
            std::fprintf(stderr, "note: %s\n", message.c_str());
        }
    } // namespace

    FrameSequence output_sequence(double start, double step, double span)
    {
        FrameSequence sequence{ .start = start, .step = step, .count = 1 };
        if (!(span > 0.0) || !std::isfinite(span) || !(step != 0.0))
        {
            return sequence;
        }
        double offset = std::fmod(start, span);
        if (offset < 0.0)
        {
            offset += span;
        }
        // A start one rounding away from a loop boundary, as 0.3 in a 0.1 * 3 s span, is on it,
        // so the sequence covers the whole loop rather than the sliver before the boundary.
        const double tolerance = span * 1e-9;
        if (offset <= tolerance || span - offset <= tolerance)
        {
            offset = 0.0;
        }
        const double remaining = step > 0.0 ? span - offset : (offset > 0.0 ? offset : span);
        // Without the allowance a span of 1 s at 30 fps rounds to 30.000000000000004 steps and
        // renders a frame past the end.
        const double steps = std::ceil((remaining / std::abs(step)) - 1e-6);
        sequence.count = steps >= 1.0 ? static_cast<uint64_t>(std::min(steps, 1e18)) : 1;
        return sequence;
    }

    int render_output(const viewer::Settings &settings, const std::string &path, const std::string &file)
    {
        const viewer::PixelSize size = settings.size.value_or(DEFAULT_OUTPUT_SIZE);
        auto parsed = viewer::FilenameTemplate::parse(path);
        if (!parsed)
        {
            return fail("--output " + path + ": " + parsed.error());
        }
        const viewer::FilenameTemplate &name = *parsed;
        platform::ThreadPool pool(thread_count(settings));
        frame::Look first_look = viewer::launch_look(settings, viewer::PNG_DEFAULTS);
        first_look.dither = true; // PNG output dithers (PLAN 5.9)

        ProgressLine line(stderr, platform::is_tty(2));
        auto started = start(settings, file, first_look, pool, line, 0);
        if (!started)
        {
            return fail(started.error());
        }
        std::unique_ptr<Loaded> loaded = std::move(*started);
        auto launched = launch(settings, *loaded, first_look, PNG_SAMPLE_BUDGET, size.width, size.height, stderr);
        if (!launched)
        {
            return fail(launched.error());
        }
        frame::FrameInput &input = launched->input;

        FrameSequence sequence{ .start = input.time, .step = 0.0, .count = 1 };
        if (name.has_frame())
        {
            const frame::PlaybackRange range = frame::playback_range(loaded->scene.metadata, input.animation);
            sequence = output_sequence(
                input.time, settings.animation_speed / static_cast<double>(settings.output_fps), range.end - range.start
            );
            if (sequence.count > MAX_SEQUENCE_FRAMES)
            {
                return fail(
                    "--output " + path + ": the sequence would have " + std::to_string(sequence.count) +
                    " frames; raise --animation-speed or lower --output-fps"
                );
            }
        }
        const std::string model = viewer::model_name(file);
        const std::string date = viewer::template_date(std::time(nullptr));
        viewer::TemplateFields fields{ .model = model, .n = 1, .frame = 0, .date = date };
        if (name.has_counter())
        {
            fields.n = name.first_unused(fields, sequence.count, viewer::name_taken);
        }

        auto runtime = std::make_unique<frame::Runtime>(loaded->scene, &pool);
        frame::FrameDesc desc;
        platform::Progress progress;
        progress.begin("frame", sequence.count);
        try
        {
            bool truncated = false;
            uint32_t losses = 0;
            for (uint64_t f = 0; f < sequence.count;)
            {
                input.time = sequence.time(f);
                runtime->update(input, desc);
                if (f == 0 && losses == 0)
                {
                    print_notes(runtime->notes(), stderr);
                }
                const render::Image *rendered = nullptr;
                try
                {
                    rendered = &loaded->backend->render(desc);
                }
                catch (const render::DeviceLost &e)
                {
                    // PLAN 5.11.1: the scene loads again into the next backend, which renders this
                    // frame and the rest. The old runtime, scene and backend go first, so no two
                    // scenes or backends are held at once.
                    ++losses;
                    line.clear();
                    note(
                        std::string(e.what()) + "; loading the scene again on " +
                        (losses == 1 ? "a new GPU device" : "the CPU backend")
                    );
                    runtime.reset();
                    loaded.reset();
                    auto again = start(settings, file, first_look, pool, line, losses);
                    if (!again)
                    {
                        return fail(again.error());
                    }
                    loaded = std::move(*again);
                    if (loaded->fallback && losses == 1)
                    {
                        note("using the CPU backend: " + *loaded->fallback);
                    }
                    print_notes(loaded->backend->upload_notes(), stderr);
                    const auto supersample = choose_supersample(
                        settings.supersample, PNG_SAMPLE_BUDGET, size.width, size.height, loaded->backend->limits()
                    );
                    if (!supersample)
                    {
                        return fail(supersample.error());
                    }
                    input.supersample = supersample->factor;
                    runtime = std::make_unique<frame::Runtime>(loaded->scene, &pool);
                    continue;
                }
                const render::Image &image = *rendered;
                if (!truncated && loaded->backend->stats().truncated)
                {
                    truncated = true;
                    line.clear();
                    note(std::string(TRUNCATED_NOTE));
                }
                fields.frame = f;
                const std::string target = name.expand(fields);
                std::string error;
                if (!output::write_png(image, target, error))
                {
                    line.clear();
                    std::string message = target + ": ";
                    message += error;
                    return fail(message);
                }
                if (sequence.count > 1)
                {
                    progress.advance();
                    line.update(progress.snapshot(), ProgressLine::Clock::now());
                }
                ++f;
            }
        }
        catch (const std::exception &e)
        {
            line.clear();
            return fail(e.what());
        }
        return 0;
    }
} // namespace app
