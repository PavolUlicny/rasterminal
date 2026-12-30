#include "src/app/bench/bench.h"

#include "src/app/common/launch.h"
#include "src/app/common/gpu_messages.h"
#include "src/app/common/progress_line.h"
#include "src/app/common/startup.h"
#include "src/app/common/supersample.h"
#include "src/app/terminal/presentation.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/import/resources.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/file.h"
#include "src/platform/shared_memory.h"
#include "src/platform/terminal_io.h"
#include "src/platform/thread_pool.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/types.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <ratio>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace app
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        // Animation time per bench frame while an animation plays.
        constexpr double FRAME_SECONDS = 1.0 / 30.0;
        // One pixel per cell, so the encode area is the bench size over the presenter's pixels
        // per cell, and its render size the bench size.
        constexpr terminal::CellMetrics BENCH_CELL = { 1, 1 };
        // Without --bench-graphics the bench measures the renderer's base cost: factor 1, no FXAA.
        // Budgets of no samples leave auto at its least factor, 1.
        constexpr viewer::PresenterDefaults BENCH_DEFAULTS = { .backgrounds = viewer::KITTY_BACKGROUND, .fxaa = false };
        constexpr Sampling BENCH_SAMPLING;

        double ms_since(Clock::time_point since)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        }

        // to_chars ignores the locale, so the JSON and the report use '.' everywhere.
        std::string fixed(double value, int decimals)
        {
            std::array<char, 64> buffer{};
            const auto [end, error] =
                std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, std::chars_format::fixed, decimals);
            return error == std::errc{} ? std::string(buffer.data(), end) : std::string("0");
        }

        output::Protocol protocol(viewer::BenchGraphics graphics)
        {
            switch (graphics)
            {
            case viewer::BenchGraphics::Kitty:
            case viewer::BenchGraphics::KittyShm:
                return output::Protocol::Kitty;
            case viewer::BenchGraphics::Sixel:
                return output::Protocol::Sixel;
            case viewer::BenchGraphics::Blocks:
                break;
            }
            return output::Protocol::Blocks;
        }

        std::string_view graphics_name(viewer::BenchGraphics graphics)
        {
            return graphics == viewer::BenchGraphics::KittyShm ? "kitty-shm"
                                                               : output::protocol_name(protocol(graphics));
        }

        ColorMode encoder_color(const viewer::Settings &settings)
        {
            return settings.color == viewer::ColorDepth::Palette256 ? ColorMode::Palette256 : ColorMode::TrueColor;
        }

        // A presenter and the area it encodes the bench size into.
        struct Encoder
        {
            std::unique_ptr<output::Presenter> presenter;
            terminal::CellRect area;
        };

        // A terminal that answers for every protocol.
        Encoder
        make_encoder(const viewer::Settings &settings, viewer::BenchGraphics graphics, platform::ThreadPool &pool)
        {
            terminal::Capabilities caps;
            caps.cell = BENCH_CELL;
            caps.kitty_graphics = true;
            caps.kitty_shared_memory = graphics == viewer::BenchGraphics::KittyShm;
            caps.sixel = true;
            caps.sixel_registers = sixel::MAX_REGISTERS;
            Encoder encoder;
            encoder.presenter = output::make_presenter(
                protocol(graphics), caps, presenter_options(settings, encoder_color(settings)), &pool
            );
            const output::PixelSize per_cell = encoder.presenter->pixels_per_cell(BENCH_CELL);
            const viewer::PixelSize size = settings.bench_size;
            encoder.area = {
                .col = 0, .row = 0, .cols = size.width / per_cell.width, .rows = size.height / per_cell.height
            };
            return encoder;
        }

        // Unlinks the shared-memory object a frame names, as the terminal does once it has read it: an
        // object still linked counts as unread and would not be used again. False without one.
        bool take_shared_frame(std::string_view frame)
        {
            const size_t begin = frame.find(';', std::min(frame.find("t=s,"), frame.size()));
            if (begin == std::string_view::npos)
            {
                return false;
            }
            const std::string_view name = frame.substr(begin + 1, frame.find('\033', begin) - begin - 1);
            importer::DataUri decoded;
            if (!importer::decode_data_uri("data:;base64," + std::string(name), decoded))
            {
                return false;
            }
            platform::shm_frame_remove(std::string(decoded.bytes.begin(), decoded.bytes.end()).c_str());
            return true;
        }

        // GPU timestamps when the backend has them, else the wall time of the render call.
        double render_time(const render::FrameStats &frame_stats, double wall)
        {
            if (frame_stats.passes.empty())
            {
                return wall;
            }
            const double total = std::accumulate(
                frame_stats.passes.begin(), frame_stats.passes.end(), 0.0,
                [](double sum, const render::PassTime &pass) { return sum + pass.ms; }
            );
            return total - frame_stats.readback_ms;
        }

        struct Stage
        {
            const char *name;
            std::vector<double> samples; // ms
        };

        struct Report
        {
            std::string file;
            render::Info info;
            size_t threads = 0;
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t supersample = 1;
            uint32_t frames = 0;
            uint32_t warmup = 0;
            std::optional<viewer::BenchGraphics> graphics;
            StartupTimes startup;
            std::vector<Stage> stages;
            std::vector<Stage> passes; // FrameStats::passes, in the order the backend first reports them
            std::vector<double> bytes;
            std::vector<double> exact_bytes; // empty where moving frames are exact
            // The GPU transparency pool over every frame, warmup included: the most strips and
            // nodes of a frame, the growths, and the frames that dropped fragments.
            uint32_t strips = 0;
            uint64_t transparent_nodes = 0;
            uint32_t pool_growths = 0;
            uint32_t truncated_frames = 0;
        };

        void print_text(const Report &report)
        {
            std::string out = "bench: " + report.file + "\n";
            out += "  backend   " + std::string(render::backend_name(report.info.kind)) + ", " + report.info.device +
                   ", " + std::to_string(report.threads) + " threads\n";
            out += "  size      " + std::to_string(report.width) + "x" + std::to_string(report.height);
            if (report.supersample > 1)
            {
                out += " at supersample " + std::to_string(report.supersample);
            }
            out +=
                ", " + std::to_string(report.frames) + " frames after " + std::to_string(report.warmup) + " warmup\n";
            if (report.graphics)
            {
                out += "  graphics  " + std::string(graphics_name(*report.graphics)) + "\n";
            }
            out += "  startup   load " + fixed(report.startup.load, 1) + " ms, device " +
                   fixed(report.startup.device, 1) + " ms, wall " + fixed(report.startup.wall, 1) + " ms; upload " +
                   fixed(report.startup.upload, 1) + " ms\n";
            out += "  stage        median       p95       max (ms)\n";
            for (const Stage &stage : report.stages)
            {
                const Summary s = summarize(stage.samples);
                std::string line = "  " + std::string(stage.name);
                line.resize(11, ' ');
                for (const double value : { s.median, s.p95, s.max })
                {
                    const std::string number = fixed(value, 3);
                    line += std::string(10 - std::min<size_t>(number.size(), 9), ' ') + number;
                }
                out += line + "\n";
            }
            if (!report.passes.empty())
            {
                out += "  pass                         median (ms)\n";
                for (const Stage &pass : report.passes)
                {
                    std::string line = "  " + std::string(pass.name);
                    line.resize(27, ' ');
                    const std::string number = fixed(summarize(pass.samples).median, 3);
                    line += std::string(10 - std::min<size_t>(number.size(), 9), ' ') + number;
                    out += line + "\n";
                }
            }
            if (report.graphics)
            {
                out += "  bytes     median " + fixed(summarize(report.bytes).median, 0);
                if (!report.exact_bytes.empty())
                {
                    out += ", exact " + fixed(summarize(report.exact_bytes).median, 0);
                }
                out += "\n";
            }
            if (report.transparent_nodes > 0)
            {
                out += "  transparency  " + std::to_string(report.transparent_nodes) + " nodes, " +
                       std::to_string(report.strips) + " strips, " + std::to_string(report.pool_growths) +
                       " pool growths, " + std::to_string(report.truncated_frames) + " truncated frames\n";
            }
            else if (report.truncated_frames > 0)
            {
                // The CPU backend has no pool, but its arenas can still drop fragments.
                out += "  transparency  " + std::to_string(report.truncated_frames) + " truncated frames\n";
            }
            std::fputs(out.c_str(), stderr);
        }

        void print_json(const Report &report)
        {
            std::string out = "{";
            const auto field = [&out](std::string_view key, const std::string &value)
            {
                if (out.size() > 1)
                {
                    out += ',';
                }
                out += json_string(key);
                out += ':';
                out += value;
            };
            field("backend", json_string(render::backend_name(report.info.kind)));
            field("device", json_string(report.info.device));
            field("threads", std::to_string(report.threads));
            field("width", std::to_string(report.width));
            field("height", std::to_string(report.height));
            field("supersample", std::to_string(report.supersample));
            field("frames", std::to_string(report.frames));
            field("warmup", std::to_string(report.warmup));
            if (report.graphics)
            {
                field("graphics", json_string(graphics_name(*report.graphics)));
            }
            field("load_ms", fixed(report.startup.load, 4));
            field("device_ms", fixed(report.startup.device, 4));
            field("startup_ms", fixed(report.startup.wall, 4));
            field("upload_ms", fixed(report.startup.upload, 4));
            for (const Stage &stage : report.stages)
            {
                const Summary s = summarize(stage.samples);
                const std::string name(stage.name);
                field(name + "_ms", fixed(s.median, 4));
                field(name + "_p95_ms", fixed(s.p95, 4));
                field(name + "_max_ms", fixed(s.max, 4));
            }
            std::string passes = "[";
            for (const Stage &pass : report.passes)
            {
                if (passes.size() > 1)
                {
                    passes += ',';
                }
                passes +=
                    "{\"name\":" + json_string(pass.name) + ",\"ms\":" + fixed(summarize(pass.samples).median, 4) + "}";
            }
            field("passes", passes + "]");
            if (report.graphics)
            {
                field("bytes", fixed(summarize(report.bytes).median, 0));
            }
            if (!report.exact_bytes.empty())
            {
                field("exact_bytes", fixed(summarize(report.exact_bytes).median, 0));
            }
            field("strips", std::to_string(report.strips));
            field("transparent_nodes", std::to_string(report.transparent_nodes));
            field("pool_growths", std::to_string(report.pool_growths));
            field("truncated_frames", std::to_string(report.truncated_frames));
            out += "}\n";
            std::fputs(out.c_str(), stdout);
            std::fflush(stdout);
        }

        void add_pass_samples(std::vector<Stage> &passes, const render::FrameStats &frame_stats)
        {
            for (const render::PassTime &pass : frame_stats.passes)
            {
                auto found = std::ranges::find_if(
                    passes, [&pass](const Stage &stage) { return std::string_view(stage.name) == pass.pass; }
                );
                if (found == passes.end())
                {
                    passes.push_back({ .name = pass.pass, .samples = {} });
                    found = std::prev(passes.end());
                }
                found->samples.push_back(pass.ms);
            }
        }

        int fail(const std::string &message)
        {
            print_line(stderr, "rasterminal: ", message);
            return 1;
        }
    } // namespace

    Summary summarize(std::span<const double> samples)
    {
        if (samples.empty())
        {
            return {};
        }
        std::vector<double> sorted(samples.begin(), samples.end());
        std::ranges::sort(sorted);
        const size_t n = sorted.size();
        Summary s;
        s.median = n % 2 == 1 ? sorted[n / 2] : (sorted[(n / 2) - 1] + sorted[n / 2]) / 2.0;
        // Nearest rank: the smallest sample with at least 95% of the samples at or below it.
        const size_t rank = ((n * 95) + 99) / 100;
        s.p95 = sorted[std::max<size_t>(rank, 1) - 1];
        s.max = sorted.back();
        return s;
    }

    std::string json_string(std::string_view text)
    {
        std::string out = "\"";
        for (const char c : text)
        {
            const auto byte = static_cast<unsigned char>(c);
            if (c == '"' || c == '\\')
            {
                out += '\\';
                out += c;
            }
            else if (byte < 0x20)
            {
                std::array<char, 8> escaped{};
                std::snprintf(escaped.data(), escaped.size(), "\\u%04x", static_cast<unsigned>(byte));
                out += escaped.data();
            }
            else
            {
                out += c;
            }
        }
        out += '"';
        return out;
    }

    int run_bench(const viewer::Settings &settings, uint32_t frames, const std::string &file)
    {
        platform::ThreadPool pool(thread_count(settings));
        frame::Look first_look = viewer::launch_look(settings, BENCH_DEFAULTS);
        Encoder encoder;
        viewer::PixelSize size = settings.bench_size;
        if (const std::optional<viewer::BenchGraphics> graphics = settings.bench_graphics)
        {
            const viewer::PresenterDefaults defaults = presenter_defaults(protocol(*graphics), encoder_color(settings));
            first_look = viewer::launch_look(settings, defaults);
            encoder = make_encoder(settings, *graphics, pool);
            const output::PixelSize rendered = encoder.presenter->render_size(encoder.area, BENCH_CELL);
            if (rendered.width == 0 || rendered.height == 0)
            {
                return fail(
                    "--bench-size " + std::to_string(size.width) + "x" + std::to_string(size.height) +
                    " is too small for --bench-graphics " + std::string(graphics_name(*graphics))
                );
            }
            size = { rendered.width, rendered.height };
            const output::Traits traits = encoder.presenter->traits();
            first_look.dither = traits.dithers;
            first_look.transparent_background = first_look.transparent_background && traits.keeps_alpha;
        }

        const std::unique_ptr<std::FILE, int (*)(std::FILE *)> sink(
            std::fopen(platform::null_device_path(), "wb"), std::fclose
        );
        if (encoder.presenter && !sink)
        {
            return fail(std::string("cannot open ") + platform::null_device_path());
        }

        ProgressLine line(stderr, platform::is_tty(2));
        const AttachedLine attached(gpu_messages(), line);
        auto loaded = start(settings, file, pool, line, 0);
        if (!loaded)
        {
            return fail(loaded.error());
        }
        if (!(*loaded)->lost.empty())
        {
            // As for a loss while rendering: the upload and device times span two backends.
            return fail("--bench: " + (*loaded)->lost.front());
        }
        const Sampling sampled = settings.bench_graphics && encoder.presenter
                                     ? sampling(protocol(*settings.bench_graphics), encoder.presenter->traits())
                                     : BENCH_SAMPLING;
        auto launched = launch(settings, **loaded, first_look, sampled, size.width, size.height, stderr);
        if (!launched)
        {
            return fail(launched.error());
        }

        Report report;
        report.file = file;
        report.info = (*loaded)->backend->info();
        report.threads = pool.concurrency();
        report.width = size.width;
        report.height = size.height;
        report.supersample = launched->input.supersample;
        report.frames = frames;
        report.warmup = settings.bench_warmup;
        report.graphics = settings.bench_graphics;
        report.startup = (*loaded)->times;
        report.stages = { { .name = "update", .samples = {} },
                          { .name = "render", .samples = {} },
                          { .name = "readback", .samples = {} } };
        if (encoder.presenter)
        {
            report.stages.push_back({ .name = "encode", .samples = {} });
            report.stages.push_back({ .name = "write", .samples = {} });
        }
        const bool two_pictures = encoder.presenter && !encoder.presenter->traits().moving_is_exact;
        if (two_pictures)
        {
            report.stages.push_back({ .name = "exact", .samples = {} });
        }
        for (Stage &stage : report.stages)
        {
            stage.samples.reserve(report.frames);
        }
        report.bytes.reserve(report.frames);

        const bool playing = settings.play && launched->input.animation != scene::NONE;
        const double start_time = launched->input.time;
        const double start_yaw = launched->camera.orbit.yaw;
        viewer::LaunchCamera camera = launched->camera;
        frame::Runtime runtime((*loaded)->scene, &pool);
        frame::FrameDesc desc;
        try
        {
            frame::FrameInput &input = launched->input;
            const auto best = [&encoder]
            {
                const output::PixelSize whole = encoder.presenter->render_size(encoder.area, BENCH_CELL);
                return static_cast<int>(encoder.presenter->rungs(whole).size()) - 1;
            };
            const int best_rung = encoder.presenter ? best() : 0;
            keep_samples(input, sampled);
            std::string bytes;
            std::string exact;
            const uint64_t total = uint64_t{ report.warmup } + report.frames;
            for (uint64_t i = 0; i < total; ++i)
            {
                const bool measured = i >= report.warmup;
                const uint32_t step = measured ? static_cast<uint32_t>(i - report.warmup) : 0;
                camera.orbit.yaw = start_yaw + (2.0 * std::numbers::pi * step / report.frames);
                input.camera = viewer::free_camera(camera);
                input.time = playing ? start_time + (step * FRAME_SECONDS) : start_time;

                const Clock::time_point update_start = Clock::now();
                runtime.update(input, desc);
                const double update_ms = ms_since(update_start);
                if (i == 0)
                {
                    print_notes(runtime.notes(), stderr);
                }
                const Clock::time_point render_start = Clock::now();
                const render::Image &image = (*loaded)->backend->render(desc);
                const double render_wall = ms_since(render_start);
                const render::FrameStats &frame_stats = (*loaded)->backend->stats();
                report.strips = std::max(report.strips, frame_stats.strips);
                report.transparent_nodes = std::max(report.transparent_nodes, frame_stats.transparent_nodes);
                report.pool_growths += frame_stats.pool_growths;
                report.truncated_frames += frame_stats.truncated ? 1U : 0U;

                double write_ms = 0.0;
                output::EncodeStats moving_stats;
                output::EncodeStats exact_stats;
                if (encoder.presenter)
                {
                    bytes.clear();
                    encoder.presenter->set_rung(best_rung, false);
                    encoder.presenter->encode(image, encoder.area, BENCH_CELL, bytes);
                    const Clock::time_point write_start = Clock::now();
                    if (std::fwrite(bytes.data(), 1, bytes.size(), sink.get()) != bytes.size() ||
                        std::fflush(sink.get()) != 0)
                    {
                        return fail(std::string("cannot write to ") + platform::null_device_path());
                    }
                    write_ms = ms_since(write_start);
                    moving_stats = encoder.presenter->stats();
                    if (report.graphics == viewer::BenchGraphics::KittyShm && !take_shared_frame(bytes))
                    {
                        return fail("--bench-graphics kitty-shm: no room in shared memory for a frame");
                    }
                }
                if (two_pictures)
                {
                    exact.clear();
                    encoder.presenter->set_rung(best_rung, true);
                    encoder.presenter->encode(image, encoder.area, BENCH_CELL, exact);
                    exact_stats = encoder.presenter->stats();
                    // As sent whole, so that the next frame replaces it.
                    bytes.clear();
                    encoder.presenter->append_part(bytes, exact, true);
                }
                if (!measured)
                {
                    continue;
                }
                report.stages[0].samples.push_back(update_ms);
                report.stages[1].samples.push_back(render_time(frame_stats, render_wall));
                report.stages[2].samples.push_back(frame_stats.readback_ms);
                add_pass_samples(report.passes, frame_stats);
                if (encoder.presenter)
                {
                    report.stages[3].samples.push_back(moving_stats.encode_ms);
                    report.stages[4].samples.push_back(write_ms);
                    report.bytes.push_back(static_cast<double>(moving_stats.bytes));
                }
                if (two_pictures)
                {
                    report.stages[5].samples.push_back(exact_stats.encode_ms);
                    report.exact_bytes.push_back(static_cast<double>(exact_stats.bytes));
                }
            }
        }
        catch (const render::DeviceLost &e)
        {
            // No recovery: times from two devices, or from a device and the CPU, do not compare.
            return fail(std::string("--bench: ") + e.what());
        }
        catch (const std::exception &e)
        {
            return fail(e.what());
        }

        print_text(report);
        if (settings.bench_json)
        {
            print_json(report);
        }
        return 0;
    }
} // namespace app
