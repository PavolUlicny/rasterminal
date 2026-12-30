#include "src/app/terminal/interactive.h"

#include "src/app/terminal/bindings.h"
#include "src/app/terminal/fps_counter.h"
#include "src/app/terminal/launch.h"
#include "src/app/terminal/pacing.h"
#include "src/app/terminal/gpu_messages.h"
#include "src/app/terminal/progress_line.h"
#include "src/app/terminal/startup.h"
#include "src/app/terminal/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/import/diagnostics.h"
#include "src/input/bindings.h"
#include "src/input/mapper.h"
#include "src/math/dlinalg.h"
#include "src/output/png/png.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/console.h"
#include "src/platform/control.h"
#include "src/platform/expected.h"
#include "src/platform/path.h"
#include "src/platform/progress.h"
#include "src/platform/shared_memory.h"
#include "src/platform/stack_thread.h"
#include "src/platform/terminal_io.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/input.h"
#include "src/terminal/input_reader.h"
#include "src/terminal/session.h"
#include "src/terminal/viewport.h"
#include "src/ui/cells.h"
#include "src/ui/hud.h"
#include "src/ui/terminal_cells.h"
#include "src/viewer/actions.h"
#include "src/viewer/filename_template.h"
#include "src/viewer/files.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace app
{
    namespace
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
        protocol(viewer::Graphics option, const terminal::Capabilities &caps, terminal::CellMetrics cell)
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

        // A forced protocol the terminal did not answer for still runs, since some terminals show
        // it without saying so, but the bar says why the screen may fill with text or stay blank.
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

        output::PresenterOptions presenter_options(const viewer::Settings &settings, const terminal::Capabilities &caps)
        {
            output::PresenterOptions options;
            options.color = color_mode(settings, caps);
            if (settings.sixel_colors)
            {
                options.sixel_colors = { .min = settings.sixel_colors->min, .max = settings.sixel_colors->max };
            }
            return options;
        }

        terminal::CellRect image_viewport(const terminal::Size &size, bool hud, const output::Presenter &presenter)
        {
            return terminal::image_viewport(size, hud ? 1 : 0, presenter.traits().reserved_rows);
        }

        // The load warnings as one message: the first, and how many more there are.
        std::optional<viewer::HudMessage> warnings_message(
            const importer::Diagnostics &import_notes,
            const prep::PreparedScene &scene,
            std::span<const std::string> upload_notes,
            const frame::Runtime &runtime
        )
        {
            const std::array<std::span<const std::string>, 4> lists = { import_notes.messages(), scene.notes,
                                                                        upload_notes, runtime.notes() };
            size_t count = import_notes.dropped();
            const std::string *first = nullptr;
            for (const std::span<const std::string> list : lists)
            {
                count += list.size();
                if (first == nullptr && !list.empty())
                {
                    first = &list.front();
                }
            }
            if (first == nullptr)
            {
                return std::nullopt;
            }
            std::string text = *first;
            if (count > 1)
            {
                text += " (+" + std::to_string(count - 1) + " more)";
            }
            return viewer::HudMessage{ std::move(text), viewer::MessageKind::Warning };
        }

        std::string file_name(const std::string &path)
        {
            return platform::path_utf8(platform::utf8_path(path).filename());
        }

        // The bar's message for a lost GPU device: `going` is what the scene does next, on a new
        // device or the CPU.
        std::string loss_message(std::string_view going, bool to_gpu)
        {
            return "GPU device lost; " + std::string(going) + " on " + (to_gpu ? "a new device" : "the CPU");
        }

        // How often a background load's progress is read, which is also how soon its end is
        // noticed.
        constexpr std::chrono::milliseconds LOAD_POLL{ 100 };
        // A look whose pipelines the driver has cached compiles within the grace, so it shows at once.
        constexpr std::chrono::milliseconds COMPILE_GRACE{ 8 };
        constexpr std::chrono::milliseconds COMPILE_POLL{ 10 };
        constexpr int64_t HELP_WHEEL_LINES = 3;
        constexpr uint32_t SCREENSHOT_HEIGHT = 1080; // with the view's aspect, when --screenshot-size is unset

        // Input to viewer state, then a frame, the help screen or the HUD row alone, then a wait
        // until input or the next deadline.
        class Loop
        {
          public:
            // `files` is the file list, the first of which is loaded. The loop takes the backend
            // over, since the scenes it loads later must outlive it. `protocol` is the presenter's,
            // and `gpu` makes the device a loss replaces.
            Loop(
                const viewer::Settings &settings,
                std::vector<std::string> files,
                Loaded &loaded,
                platform::ThreadPool &pool,
                terminal::Session &session,
                output::Presenter &presenter,
                const input::Bindings &bindings,
                viewer::State &state,
                output::Protocol protocol,
                render::GpuOptions gpu,
                viewer::FileWatch watch
            )
                : m_pool(pool), m_files(std::move(files)), m_loaded(loaded), m_scene(&loaded.scene),
                  m_backend(std::move(loaded.backend)), m_gpu(std::move(gpu)), m_protocol(protocol),
                  m_losses(loaded.losses), m_watch(std::move(watch)), m_session(session),
                  m_reader(session.input_reader()),
                  // Releases wait for the flags reply to the session's push.
                  m_mapper(bindings, { .no_input = !settings.input }),
                  // Pixel mouse reports reach the pointer conversion only with input on.
                  m_cell_size_used(
                      presenter.traits().needs_cell_size || (session.capabilities().pixel_mouse && settings.input)
                  ),
                  m_presenter(presenter), m_cells(color_mode(settings, session.capabilities())), m_state(state),
                  m_settings(settings), m_runtime(std::make_unique<frame::Runtime>(loaded.scene, &pool)),
                  m_pacer(settings.max_fps), m_help(help_entries(bindings)), m_help_key(first_key(bindings, "help")),
                  m_supersample{ .asked = settings.supersample,
                                 .auto_budget = sample_budget(protocol, m_backend->info()),
                                 .note = {} }
            {
                m_mapper.set_first_person(state.first_person());
                m_state.set_hint_keys(m_help_key, first_key(bindings, "toggle-play"));
            }

            // The size and layout the first frame renders at.
            void layout() { layout(m_session.size()); }

            // The first update, before the alternate screen, so its load notes reach stderr.
            [[nodiscard]] const frame::Runtime &prepare()
            {
                fill(m_state.frame_input());
                return *m_runtime;
            }

            [[nodiscard]] std::span<const std::string> upload_notes() const { return m_backend->upload_notes(); }

            // Runs until quit; the status for a clean exit.
            int run()
            {
                m_need.clear = true;
                m_need.render = true;
                for (;;)
                {
                    const Clock::time_point now = Clock::now();
                    try
                    {
                        if (!pass(now))
                        {
                            return 0;
                        }
                    }
                    catch (const render::DeviceLost &)
                    {
                        m_state.show_message({ lose_device("reloading"), viewer::MessageKind::Warning }, now);
                        // A load running or queued installs into the next backend; without one the
                        // file on screen loads again.
                        if (!m_queued && (!m_load || m_load->progress.cancelled()))
                        {
                            request_file(m_file, true, now);
                        }
                    }
                    wait(deadline());
                }
            }

            // Leaves the terminal, removing an image that outlives the alternate screen in some
            // terminals, as kitty's, after finishing a transmission a cut write left open.
            void finish()
            {
                withdraw_image();
                m_session.leave(m_out);
            }

          private:
            // The part of a frame's input that a key can change and that chooses GPU pipelines.
            struct Appearance
            {
                frame::Look look;
                uint32_t variant = scene::NONE;

                bool operator==(const Appearance &) const = default;
            };

            [[nodiscard]] static Appearance appearance(const frame::FrameInput &input)
            {
                return { .look = input.look, .variant = input.variant };
            }

            struct Need
            {
                bool render = false;  // a new image
                bool clear = false;   // the whole screen, then everything is drawn again
                bool repaint = false; // the last image again, the terminal lost it
                bool hud = false;
                bool cut = false; // the last write stopped partway, perhaps inside an image
            };

            // A file loading on a thread of its own while the old scene stays on screen.
            struct Load
            {
                Load(
                    size_t file_index,
                    bool is_reload,
                    const viewer::Settings &settings,
                    const std::string &path,
                    platform::ThreadPool &pool,
                    Clock::time_point now
                )
                    : file(file_index), reload(is_reload),
                      watch(settings.watch ? viewer::FileWatch(path, now) : viewer::FileWatch{}),
                      job(platform::LOAD_STACK_BYTES,
                          [this, &settings, path, &pool] { return load_scene(settings, path, pool, progress, notes); })
                {
                }
                Load(const Load &) = delete;
                Load &operator=(const Load &) = delete;
                Load(Load &&) = delete;
                Load &operator=(Load &&) = delete;
                // The job's thread joins after this, when `job` is destroyed.
                ~Load() { progress.cancel(); }

                size_t file;
                bool reload;
                bool uploading = false; // the job is done; the upload follows the next draw
                platform::Progress progress;
                importer::Diagnostics notes;
                // From the time the file had when the load started, so a write during the load
                // reloads it again.
                viewer::FileWatch watch;
                // Declared last: the job reads the members above.
                platform::StackJob<platform::Expected<prep::PreparedScene, std::string>> job;
            };

            struct FileRequest
            {
                size_t file = 0;
                bool reload = false;
            };

            using DeviceJob = platform::StackJob<DeviceResult>;

            // Input, a load's progress, then drawing; false on quit.
            bool pass(Clock::time_point now)
            {
                if (!take_input(now) || platform::interrupt_requested())
                {
                    return false;
                }
                if (platform::suspend_requested())
                {
                    suspend();
                }
                if (!follow_size())
                {
                    return false;
                }
                poll_load(now);
                if (!m_load)
                {
                    m_stale = m_watch.changed(now) || m_stale;
                    if (m_stale)
                    {
                        request_file(m_file, true, now);
                    }
                }
                if (m_awaited && !m_backend->compiling())
                {
                    m_need.render = true;
                }
                if (m_state.animation_held() && !m_backend->compiling())
                {
                    m_state.hold_animation(false);
                }
                if (m_state.expire_messages(now))
                {
                    m_need.hud = true;
                }
                show_gpu_messages(now);
                if (m_fps.update(now) && m_state.fps_shown())
                {
                    m_need.hud = true;
                }
                return draw(now);
            }

            // The lost backend goes at once, with the image it held, and nothing renders
            // until a load installs into the next one. The first loss starts a new device;
            // later ones leave the install a CPU backend to make. Returns the bar's
            // message, which `going` begins.
            [[nodiscard]] std::string lose_device(std::string_view going)
            {
                drop_image();
                m_backend.reset();
                ++m_losses;
                // No frame moves the camera for a held key until the install.
                m_state.release_all();
                m_mapper.release_all();
                if (m_losses == 1)
                {
                    m_device_job = std::make_unique<DeviceJob>(
                        platform::WORKER_STACK_BYTES, [options = m_gpu] { return create_device(options); }
                    );
                }
                else
                {
                    m_cpu_reason = "the GPU device was lost twice";
                }
                m_need.clear = true;
                m_need.render = true;
                return loss_message(going, m_losses == 1);
            }

            // The backend after a loss or a failed GPU upload: the device job's, once it ends,
            // else a CPU backend. The auto supersample budget follows it.
            void make_backend()
            {
                if (m_device_job)
                {
                    DeviceResult made = m_device_job->result().get();
                    m_device_job.reset();
                    if (made.backend)
                    {
                        m_backend = std::move(*made.backend);
                    }
                    else
                    {
                        m_cpu_reason = std::move(made.backend.error().message);
                    }
                }
                if (!m_backend)
                {
                    auto cpu = render::create_cpu_backend(m_pool, render::CpuOptions{});
                    if (!cpu)
                    {
                        throw std::runtime_error(cpu.error());
                    }
                    m_backend = std::move(*cpu);
                }
                m_supersample.auto_budget = sample_budget(m_protocol, m_backend->info());
            }

            // Uploads `scene`, making a backend first when there is none.
            // A loss during the upload counts as the next loss, and `lost` gets its message. A GPU
            // that cannot hold the scene gives way to the CPU as at startup: with --backend auto,
            // or after a loss. Upload only reads the scene, so the CPU backend takes the same one.
            // Other errors end the loop, since the backend may have dropped the old scene already.
            void upload(const prep::PreparedScene &scene, std::vector<std::string> &lost)
            {
                for (;;)
                {
                    if (!m_backend)
                    {
                        make_backend();
                    }
                    platform::Progress progress;
                    try
                    {
                        m_backend->upload(scene, progress);
                        return;
                    }
                    catch (const render::DeviceLost &)
                    {
                        lost.push_back(lose_device("continuing"));
                    }
                    catch (const std::exception &e)
                    {
                        if ((m_settings.backend == viewer::Backend::Gpu && m_losses == 0) ||
                            m_backend->info().kind != render::BackendKind::Gpu)
                        {
                            throw;
                        }
                        drop_image();
                        m_backend.reset();
                        m_cpu_reason = e.what();
                    }
                }
            }

            // Applies waiting input; false on quit.
            bool take_input(Clock::time_point now)
            {
                for (;;)
                {
                    const terminal::InputEvent event = m_reader.poll();
                    if (event.type == terminal::InputEvent::Type::None)
                    {
                        return true;
                    }
                    if (!handle(event, now))
                    {
                        return false;
                    }
                }
            }

            bool handle(const terminal::InputEvent &event, Clock::time_point now)
            {
                if (event.type == terminal::InputEvent::Type::Closed)
                {
                    return false;
                }
                if (event.type == terminal::InputEvent::Type::CellSize)
                {
                    m_session.set_cell_size({ static_cast<uint32_t>(event.x), static_cast<uint32_t>(event.y) });
                    return true;
                }
                if (event.type == terminal::InputEvent::Type::SixelGeometry)
                {
                    if (m_presenter.set_pixel_limit({ static_cast<uint32_t>(event.x), static_cast<uint32_t>(event.y) }))
                    {
                        relayout();
                    }
                    return true;
                }
                if (event.type == terminal::InputEvent::Type::FocusOut)
                {
                    // The terminal sends no release for a key let go in another window.
                    m_state.release_all();
                    m_mapper.release_all();
                    return true;
                }
                if (m_state.help_open() && event.type == terminal::InputEvent::Type::Key &&
                    event.key.key == terminal::keys::ESC && event.key.kind != terminal::KeyKind::Release)
                {
                    apply(m_state.close_help(), now);
                    return true;
                }
                if (m_state.help_open())
                {
                    if (const std::optional<int64_t> lines = help_scroll(event))
                    {
                        scroll_help(*lines);
                        return true;
                    }
                }
                const std::optional<input::Result> result = m_mapper.feed(event, now);
                if (m_mapper.take_lost_holds())
                {
                    m_state.release_all();
                }
                if (!result)
                {
                    return true;
                }
                switch (result->type)
                {
                case input::Result::Type::Quit:
                    return false;
                case input::Result::Type::Suspend:
                    suspend();
                    return true;
                case input::Result::Type::Action:
                    break;
                }
                // make_bindings registers the actions in table order.
                const auto action = static_cast<viewer::Action>(result->action);
                if (result->phase == input::Phase::Start || result->phase == input::Phase::Stop)
                {
                    // The loop renders while the state is continuous, so a press needs no render.
                    m_state.hold(action, result->phase == input::Phase::Start);
                    return true;
                }
                viewer::Pointer pointer;
                const viewer::Payload payload = viewer::info(action).payload;
                if (payload == viewer::Payload::Drag || payload == viewer::Payload::Wheel ||
                    payload == viewer::Payload::Point)
                {
                    const std::optional<viewer::Pointer> converted = to_pointer(*result);
                    if (!converted)
                    {
                        return true;
                    }
                    pointer = *converted;
                    if (payload == viewer::Payload::Point)
                    {
                        pointer.surface = surface_under(pointer);
                    }
                }
                const viewer::Changes changes = m_state.apply(action, now, pointer);
                m_mapper.set_first_person(m_state.first_person());
                apply(changes, now);
                return !changes.quit;
            }

            // Lines a scroll key or the wheel moves the open help screen by, as Esc closes it: the
            // bindings have no actions for these, and the keys act differently with help closed.
            [[nodiscard]] std::optional<int64_t> help_scroll(const terminal::InputEvent &event) const
            {
                const int64_t page = std::max<int64_t>(int64_t{ m_size.rows } - 1, 1);
                if (event.type == terminal::InputEvent::Type::Mouse && event.mouse.kind == terminal::MouseKind::Wheel)
                {
                    switch (event.mouse.button)
                    {
                    case terminal::MouseButton::WheelUp:
                        return -HELP_WHEEL_LINES;
                    case terminal::MouseButton::WheelDown:
                        return HELP_WHEEL_LINES;
                    default:
                        return std::nullopt;
                    }
                }
                if (event.type != terminal::InputEvent::Type::Key || event.key.kind == terminal::KeyKind::Release)
                {
                    return std::nullopt;
                }
                switch (event.key.key)
                {
                case terminal::keys::UP:
                    return -1;
                case terminal::keys::DOWN:
                    return 1;
                case terminal::keys::PAGE_UP:
                    return -page;
                case terminal::keys::PAGE_DOWN:
                    return page;
                case terminal::keys::HOME:
                    return INT32_MIN;
                case terminal::keys::END:
                    return INT32_MAX;
                default:
                    return std::nullopt;
                }
            }

            void scroll_help(int64_t lines)
            {
                const auto page = std::max<int64_t>(int64_t{ m_size.rows } - 1, 1);
                const int64_t total = ui::help_line_count(m_help, m_size.cols);
                const int64_t last = std::max<int64_t>(total - page, 0);
                const auto first =
                    static_cast<uint32_t>(std::clamp(int64_t{ m_help_first } + lines, int64_t{ 0 }, last));
                if (first != m_help_first)
                {
                    m_help_first = first;
                    m_need.clear = true;
                }
            }

            // The surface under the cursor in the frame on screen, if one is shown and was hit.
            [[nodiscard]] std::optional<dvec3> surface_under(const viewer::Pointer &pointer) const
            {
                if (m_image == nullptr || m_render.width == 0)
                {
                    return std::nullopt;
                }
                const auto height = static_cast<double>(m_render.height);
                const double x = std::floor((pointer.x * height) + (static_cast<double>(m_render.width) / 2.0));
                const double y = std::floor((pointer.y * height) + (height / 2.0));
                if (x < 0.0 || y < 0.0 || x >= static_cast<double>(m_render.width) || y >= height)
                {
                    return std::nullopt;
                }
                const float depth = m_backend->depth_at(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                return viewer::surface_point(m_desc.view, pointer.x, pointer.y, depth);
            }

            // A new launch camera framing the scene's bounds about the new up axis, with the
            // fallback the file got when it loaded.
            void reframe()
            {
                const auto launched = launch_scene(*m_scene, true);
                if (launched)
                {
                    m_state.relaunch(launched->camera);
                }
            }

            [[nodiscard]] double aspect() const
            {
                return m_render.height == 0
                           ? 1.0
                           : static_cast<double>(m_render.width) / static_cast<double>(m_render.height);
            }

            void apply(const viewer::Changes &changes, Clock::time_point now)
            {
                if (changes.reframe)
                {
                    reframe();
                }
                if (changes.file_step != 0)
                {
                    step_file(changes.file_step, now);
                }
                if (changes.reload)
                {
                    const size_t file = target_file();
                    request_file(file, file == m_file, now);
                }
                if (changes.screenshot)
                {
                    screenshot(now);
                }
                if (changes.viewport)
                {
                    relayout();
                }
                m_need.render = m_need.render || changes.render;
                m_need.hud = m_need.hud || changes.hud;
                if (changes.help)
                {
                    m_help_first = 0;
                    m_need.clear = true;
                    m_need.render = m_need.render || !m_image;
                    m_need.repaint = true;
                }
            }

            // A mouse result in viewport fractions. Reports land in cells or, with pixel mouse
            // reports, in pixels from the text area's top left, 1-based; a report stands for
            // the middle of its cell or pixel. Nothing when the image is empty, or the reports
            // are in pixels and the terminal gave no cell size to place them with.
            [[nodiscard]] std::optional<viewer::Pointer> to_pointer(const input::Result &result) const
            {
                const terminal::CellMetrics cell = m_size.cell;
                if (m_render.height == 0 || (result.pixels && (cell.width == 0 || cell.height == 0)))
                {
                    return std::nullopt;
                }
                const output::PixelSize per_cell = m_presenter.pixels_per_cell(cell);
                const auto cell_w = static_cast<double>(per_cell.width);
                const auto cell_h = static_cast<double>(per_cell.height);
                // Image pixels from report units; the product comes first, so a motion of whole
                // cells gives the same value in either unit.
                const auto along_x = [&](double units)
                { return result.pixels ? units * cell_w / static_cast<double>(cell.width) : units * cell_w; };
                const auto along_y = [&](double units)
                { return result.pixels ? units * cell_h / static_cast<double>(cell.height) : units * cell_h; };
                // Sixel may cap the image and centers it in whole cells, so its center can sit up
                // to half a cell off the viewport's center this measures from.
                const double center_x = (m_viewport.col + (m_viewport.cols / 2.0)) * cell_w;
                const double center_y = (m_viewport.row + (m_viewport.rows / 2.0)) * cell_h;
                const auto height = static_cast<double>(m_render.height);
                viewer::Pointer pointer;
                pointer.dx = along_x(result.dx) / height;
                pointer.dy = along_y(result.dy) / height;
                pointer.x = (along_x(result.x - 0.5) - center_x) / height;
                pointer.y = (along_y(result.y - 0.5) - center_y) / height;
                pointer.steps = result.steps;
                return pointer;
            }

            // The file the next file key steps from: the one loading or asked for last.
            [[nodiscard]] size_t target_file() const
            {
                if (m_queued)
                {
                    return m_queued->file;
                }
                return m_load && !m_load->progress.cancelled() ? m_load->file : m_file;
            }

            void step_file(int32_t step, Clock::time_point now)
            {
                const size_t count = m_files.size();
                if (count < 2)
                {
                    m_state.show_message({ "There is no other file", viewer::MessageKind::Info }, now);
                    m_need.hud = true;
                    return;
                }
                const size_t magnitude = static_cast<size_t>(std::abs(step)) % count;
                const size_t offset = step > 0 ? magnitude : count - magnitude;
                request_file((target_file() + offset) % count, false, now);
            }

            // Loads `file` in the background, or queues it behind the load running, which it
            // cancels. Asking for the file on screen again without `reload` drops both. A cancelled
            // load runs on until the importer notices, which may take until its parse ends, and
            // poll_load then discards it and starts the queued request.
            void request_file(size_t file, bool reload, Clock::time_point now)
            {
                if (!m_load)
                {
                    start_load({ .file = file, .reload = reload }, now);
                    return;
                }
                if (file == m_load->file && reload == m_load->reload && !m_load->progress.cancelled())
                {
                    m_queued.reset();
                    return;
                }
                m_load->progress.cancel();
                if (file == m_file && !reload)
                {
                    m_queued.reset();
                }
                else
                {
                    m_queued = FileRequest{ .file = file, .reload = reload };
                }
                show_load_progress();
            }

            void start_load(FileRequest request, Clock::time_point now)
            {
                m_load = std::make_unique<Load>(
                    request.file, request.reload, m_settings, m_files[request.file], m_pool, now
                );
                show_load_progress();
                m_load_poll = now + LOAD_POLL;
            }

            // The bar names the file that will load next, with the stage of its load once it runs.
            void show_load_progress()
            {
                std::optional<std::string> text;
                if (m_queued)
                {
                    text = "Loading " + file_name(m_files[m_queued->file]);
                }
                else if (!m_load->progress.cancelled())
                {
                    text = load_text();
                }
                if (m_state.hud(std::nullopt).loading != text)
                {
                    m_state.set_loading(std::move(text));
                    m_need.hud = true;
                }
            }

            [[nodiscard]] std::string load_text() const
            {
                const platform::Progress::Snapshot snapshot = m_load->progress.snapshot();
                std::string text = "Loading " + file_name(m_files[m_load->file]);
                if (*snapshot.stage != '\0')
                {
                    text += ": ";
                    text += snapshot.stage;
                    if (snapshot.total > 0)
                    {
                        text +=
                            ' ' + std::to_string(std::min<uint64_t>(snapshot.done * 100 / snapshot.total, 100)) + '%';
                    }
                }
                return text;
            }

            // Follows the background load: its progress while it runs, then a queued file, or the
            // upload and the new scene. A failed load keeps the scene on screen and shows why.
            void poll_load(Clock::time_point now)
            {
                if (!m_load)
                {
                    return;
                }
                if (!m_load->uploading)
                {
                    if (now < m_load_poll)
                    {
                        return;
                    }
                    m_load_poll = now + LOAD_POLL;
                    if (m_load->job.result().wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                    {
                        show_load_progress();
                        return;
                    }
                }
                if (m_queued)
                {
                    const FileRequest next = *m_queued;
                    m_queued.reset();
                    m_load.reset();
                    start_load(next, now);
                    return;
                }
                if (m_load->progress.cancelled())
                {
                    m_load.reset();
                    m_state.set_loading(std::nullopt);
                    m_need.hud = true;
                    reload_after_loss(now);
                    return;
                }
                if (!m_load->uploading)
                {
                    // The upload blocks the loop, so the bar says so first.
                    m_load->uploading = true;
                    m_state.set_loading("Loading " + file_name(m_files[m_load->file]) + ": upload");
                    m_need.hud = true;
                    return;
                }
                const std::unique_ptr<Load> load = std::move(m_load);
                if (load->file == m_file && load->reload)
                {
                    m_stale = false;
                }
                m_state.set_loading(std::nullopt);
                m_need.hud = true;
                std::unique_ptr<prep::PreparedScene> scene;
                std::string error;
                try
                {
                    platform::Expected<prep::PreparedScene, std::string> loaded = load->job.result().get();
                    if (loaded)
                    {
                        scene = std::make_unique<prep::PreparedScene>(std::move(*loaded));
                    }
                    else
                    {
                        // load_scene's errors start with the path.
                        error = std::move(loaded.error());
                    }
                }
                catch (const std::exception &e)
                {
                    error = file_name(m_files[load->file]) + ": " + e.what();
                }
                if (!scene)
                {
                    m_state.show_message({ std::move(error), viewer::MessageKind::Error }, now);
                    give_up(*load, now);
                    return;
                }
                install(std::move(scene), *load, now);
            }

            // A device loss during a load leaves the load to install into the next backend. The
            // scene on screen was released after its upload, so when the load ends without one,
            // only loading that file again draws anything.
            void reload_after_loss(Clock::time_point now)
            {
                if (!m_backend && !m_load)
                {
                    request_file(m_file, true, now);
                }
            }

            // After a load that failed. A failed reload of the file on screen is not retried, so a
            // file broken on disk cannot reload forever.
            void give_up(const Load &load, Clock::time_point now)
            {
                if (load.file != m_file || !load.reload)
                {
                    reload_after_loss(now);
                }
            }

            struct SceneLaunch
            {
                viewer::LaunchCamera camera;
                frame::FrameInput input;
                std::optional<std::string> note; // why the options naming scene items did not apply
            };

            // The launch camera and frame input for `scene` from the options, about the up axis on
            // screen when `screen_up`, as a reload and a reframe keep it.
            [[nodiscard]] platform::Expected<SceneLaunch, std::string>
            launch_scene(const prep::PreparedScene &scene, bool screen_up) const
            {
                viewer::Settings settings = m_settings;
                if (screen_up)
                {
                    settings.up = m_state.frame_input().up;
                }
                const auto attempt = [&](const viewer::Settings &options
                                     ) -> platform::Expected<SceneLaunch, std::string>
                {
                    const prep::WorldBounds bounds = frame::world_bounds(scene, options.up);
                    auto camera = viewer::launch_camera(options, scene.metadata, bounds, aspect());
                    if (!camera)
                    {
                        return platform::Unexpected{ std::move(camera.error()) };
                    }
                    auto input = viewer::launch_input(
                        options, scene.metadata, *camera, m_state.frame_input().look, std::max(m_render.width, 1U),
                        std::max(m_render.height, 1U)
                    );
                    if (!input)
                    {
                        return platform::Unexpected{ std::move(input.error()) };
                    }
                    return SceneLaunch{ .camera = *camera, .input = *input, .note = {} };
                };
                auto launched = attempt(settings);
                if (launched)
                {
                    return launched;
                }
                // --camera, --animation and --variant can name what this file lacks.
                settings.camera.reset();
                settings.animation = {};
                settings.variant.reset();
                auto fallback = attempt(settings);
                if (fallback)
                {
                    fallback->note = std::move(launched.error());
                }
                return fallback;
            }

            // Uploads the loaded scene and puts it on screen in place of the old one.
            // `now` is before the upload, which may block on a device job.
            void install(std::unique_ptr<prep::PreparedScene> scene, const Load &load, Clock::time_point now)
            {
                const std::string name = file_name(m_files[load.file]);
                auto launched = launch_scene(*scene, load.reload);
                if (!launched)
                {
                    m_state.show_message({ name + ": " + launched.error(), viewer::MessageKind::Error }, now);
                    give_up(load, now);
                    return;
                }
                std::vector<std::string> lost;
                upload(*scene, lost);
                m_backend->release_uploaded(*scene);
                // The messages below start their time once the upload is done.
                now = Clock::now();
                drop_image();
                m_runtime.reset();
                m_truncation_shown = false;
                m_owned = std::move(scene);
                if (m_scene == &m_loaded.scene)
                {
                    m_loaded.scene = prep::PreparedScene{};
                }
                m_scene = m_owned.get();
                m_runtime = std::make_unique<frame::Runtime>(*m_scene, &m_pool);
                m_unrendered = false;
                m_file = load.file;
                m_watch = load.watch;
                m_stale = false;
                m_session.set_title(name);

                m_state.replace_scene(m_scene->metadata, launched->camera, launched->input, load.reload);
                m_mapper.set_first_person(m_state.first_person());
                // The runtime's notes come with its first update.
                fill(m_state.frame_input());
                // The first replaces what the bar showed before the load; later ones queue.
                bool replaced = false;
                const auto post = [&](viewer::HudMessage message)
                {
                    if (replaced)
                    {
                        m_state.queue_message(std::move(message), now);
                    }
                    else
                    {
                        m_state.show_message(std::move(message), now);
                        replaced = true;
                    }
                };
                for (std::string &text : lost)
                {
                    post({ std::move(text), viewer::MessageKind::Warning });
                }
                if (load.reload)
                {
                    post({ "Reloaded " + name, viewer::MessageKind::Info });
                }
                if (m_cpu_reason)
                {
                    m_state.queue_message({ "CPU backend: " + *m_cpu_reason, viewer::MessageKind::Warning }, now);
                    m_cpu_reason.reset();
                }
                if (const std::optional<std::string> &note = launched->note)
                {
                    m_state.queue_message({ *note, viewer::MessageKind::Warning }, now);
                }
                if (std::optional<viewer::HudMessage> warnings =
                        warnings_message(load.notes, *m_scene, m_backend->upload_notes(), *m_runtime))
                {
                    m_state.queue_message(std::move(*warnings), now);
                }
                m_need.render = true;
            }

            // Renders the view offscreen at --screenshot-size, as --output would, and saves it.
            // The next frame renders at the interactive size again.
            void screenshot(Clock::time_point now)
            {
                if (!m_backend)
                {
                    m_state.show_message({ "Screenshot: no scene on screen", viewer::MessageKind::Error }, now);
                    m_need.hud = true;
                    return;
                }
                viewer::PixelSize size{ .width = 0, .height = SCREENSHOT_HEIGHT };
                if (m_settings.screenshot_size)
                {
                    size = *m_settings.screenshot_size;
                }
                else
                {
                    size.width = std::max(1U, static_cast<uint32_t>(std::lround(aspect() * SCREENSHOT_HEIGHT)));
                }
                frame::FrameInput input = m_state.frame_input();
                input.output_width = size.width;
                input.output_height = size.height;
                // The look --output renders with, rather than the presenter's.
                input.look.dither = true;
                input.look.fxaa = m_settings.fxaa.value_or(viewer::PNG_DEFAULTS.fxaa);
                input.look.transparent_background = m_settings.transparent_background;
                input.look.background_colors = viewer::background_colors(
                    m_settings.background_color, input.look.background, viewer::PNG_DEFAULTS.backgrounds
                );
                const auto supersample = choose_supersample(
                    m_settings.supersample, PNG_SAMPLE_BUDGET, size.width, size.height, m_backend->limits(input.look)
                );
                if (!supersample)
                {
                    m_state.show_message({ "Screenshot: " + supersample.error(), viewer::MessageKind::Error }, now);
                    m_need.hud = true;
                    return;
                }
                input.supersample = supersample->factor;
                // The runtime tracks changes against the description it filled last, so the
                // screenshot reuses the screen's, which the next frame fills again.
                drop_image();
                m_need.render = true;
                fill(input);
                const render::Image &image = m_backend->render(m_desc);
                m_unrendered = false;
                note_truncation(now);

                const auto name = viewer::FilenameTemplate::parse(m_settings.screenshot_file);
                if (!name)
                {
                    throw std::logic_error("--screenshot-file passed validation: " + name.error());
                }
                const std::string model = viewer::model_name(m_files[m_file]);
                const std::string date = viewer::template_date(std::time(nullptr));
                viewer::TemplateFields fields{ .model = model, .n = 1, .frame = 0, .date = date };
                fields.n = name->first_unused(fields, 1, viewer::name_taken);
                const std::string target = name->expand(fields);
                std::string error;
                // Writing to a FIFO waits for its reader, and one that goes away kills the process.
                std::error_code ignored;
                const std::filesystem::file_status status =
                    std::filesystem::status(platform::utf8_path(target), ignored);
                const bool special = std::filesystem::exists(status) && !std::filesystem::is_regular_file(status);
                if (special)
                {
                    error = "not a regular file";
                }
                const bool saved = !special && output::write_png(image, target, error);
                // A screenshot usually renders far more pixels than the screen.
                m_backend->release_targets();
                // The name leads, so a bar too narrow for the whole path cuts the directory.
                const std::string directory = platform::path_utf8(platform::utf8_path(target).parent_path());
                std::string text = saved ? "Saved " + file_name(target) : file_name(target) + ": " + error;
                if (!directory.empty())
                {
                    text += saved ? " in " + directory : " (in " + directory + ")";
                }
                m_state.show_message(
                    { std::move(text), saved ? viewer::MessageKind::Info : viewer::MessageKind::Error }, now
                );
            }

            // At most one bar message per MESSAGE_TIME, so a message every frame cannot grow the
            // bar's queue; the news gathers in between. A message from another thread while the
            // loop waits for input shows at the next wake, and a device loss's show_message drops a
            // queued notice; both print at exit anyway.
            void show_gpu_messages(Clock::time_point now)
            {
                if (now < m_gpu_news_after)
                {
                    return;
                }
                if (std::optional<viewer::HudMessage> message = news_message(gpu_messages().take_news()))
                {
                    m_state.queue_message(std::move(*message), now);
                    m_gpu_news_after = now + viewer::MESSAGE_TIME;
                    m_need.hud = true;
                }
            }

            // Leaves m_out with the bytes that remove the image, which some terminals keep past the
            // alternate screen.
            void withdraw_image()
            {
                m_out.clear();
                if (m_need.cut)
                {
                    m_presenter.forget(true);
                    m_need.cut = false;
                }
                m_presenter.withdraw(m_out);
            }

            void suspend()
            {
                m_state.pause_clock();
                // Releases that arrive while suspended are lost.
                m_state.release_all();
                m_mapper.release_all();
                withdraw_image();
                m_session.suspend(m_out);
                // The terminal dropped its queued input with the mode changes, so a sequence the
                // reader holds the start of has lost its end; the next byte must not extend it.
                m_reader = m_session.input_reader();
                m_need.clear = true;
                m_need.repaint = true;
            }

            void layout(const terminal::Size &size)
            {
                m_size = size;
                m_viewport = image_viewport(m_size, m_state.hud_visible(), m_presenter);
                m_render = m_presenter.render_size(m_viewport, m_size.cell);
                if (m_render.width == 0 || m_render.height == 0)
                {
                    m_render = {};
                }
                m_state.set_output_size(m_render.width, m_render.height);
                // A wider or taller screen shows more of the help, so its top line can pass the last page.
                scroll_help(0);
            }

            // Auto's factor follows the size through its sample budget, and any factor can pass the
            // backend's limits with another size, look or backend, so each frame chooses it again.
            [[nodiscard]] SupersampleChoice supersample_for(const frame::Look &look) const
            {
                auto choice = rechoose_supersample(
                    m_supersample.asked, m_supersample.auto_budget, m_render.width, m_render.height,
                    m_backend->limits(look)
                );
                if (!choice)
                {
                    throw std::runtime_error(choice.error());
                }
                return std::move(*choice);
            }

            // A reduction's note replaces the last one, which can name a size the window no longer has.
            void note_supersample(std::optional<std::string> note)
            {
                if (note != m_supersample.note)
                {
                    const Clock::time_point now = Clock::now();
                    if (m_supersample.note)
                    {
                        m_state.drop_message(*m_supersample.note, now);
                    }
                    if (note)
                    {
                        m_state.queue_message({ *note, viewer::MessageKind::Info }, now);
                    }
                    m_supersample.note = std::move(note);
                }
            }

            // Lays out again when the size changed. A new grid or window pixel size can be a font
            // zoom, which makes the cell size the terminal last reported stale, so it is asked
            // again; the reply changes the size once more, without asking. False when the
            // terminal hung up.
            bool follow_size()
            {
                const terminal::Size size = m_session.size();
                const bool window = size.cols != m_size.cols || size.rows != m_size.rows ||
                                    size.pixel_width != m_size.pixel_width || size.pixel_height != m_size.pixel_height;
                if (!window && size.cell.width == m_size.cell.width && size.cell.height == m_size.cell.height)
                {
                    return true;
                }
                if (window && m_cell_size_used && !written(m_session.request_cell_size()))
                {
                    return false;
                }
                // A limit that followed the old window would keep the image at its size.
                if (window && m_presenter.traits().pixel_limit && m_session.capabilities().sixel_max_width > 0 &&
                    !written(m_session.request_sixel_geometry()))
                {
                    return false;
                }
                layout(size);
                m_need.clear = true;
                m_need.render = true;
                return true;
            }

            void relayout()
            {
                layout(m_size);
                m_need.clear = true;
                m_need.render = true;
            }

            // One pass of drawing: a frame, the help screen, or the HUD alone. False when the
            // terminal hung up.
            bool draw(Clock::time_point now)
            {
                m_out.clear();
                if (m_need.clear)
                {
                    m_presenter.forget(m_need.cut);
                    m_need.cut = false;
                    // VS Code hatches the cells of a deleted image until something clears them.
                    m_presenter.withdraw(m_out);
                    m_out += terminal::CLEAR_SCREEN;
                }
                if (m_state.help_open())
                {
                    if (!m_need.clear)
                    {
                        return true;
                    }
                    const ui::CellLayout help =
                        ui::layout_help(m_help, m_help_key, m_size.cols, m_size.rows, m_help_first);
                    m_cells.draw(help, 0, 0, m_out);
                    // A render asked for while the help is open happens when it closes.
                    m_need = { .render = m_need.render };
                    return write();
                }
                const bool due = paced() && now >= m_pacer.next_start();
                const bool drawn = (m_need.render || due) && render(now);
                if (drawn || m_need.repaint || m_need.clear)
                {
                    if (m_image)
                    {
                        m_presenter.encode(*m_image, m_viewport, m_size.cell, m_out);
                    }
                    else
                    {
                        // The viewport is empty: the terminal has no rows left for the image.
                        m_presenter.withdraw(m_out);
                    }
                }
                // A frame that keeps its image can still follow a key the HUD shows.
                if (m_need.hud || m_need.render || drawn || m_need.repaint || m_need.clear)
                {
                    draw_hud();
                }
                m_need = {};
                return write();
            }

            // Frames follow the pacer while the state moves and the viewport has room for them; an
            // empty viewport renders nothing, which would leave the pacer's start in the past.
            [[nodiscard]] bool paced() const { return m_backend && m_render.width != 0 && m_state.continuous(); }

            // Brings m_image to the state's frame; false when the image stays as it was.
            bool render(Clock::time_point now)
            {
                m_state.start_frame(now);
                if (m_render.width == 0 || !m_backend)
                {
                    drop_image();
                    return true;
                }
                m_pacer.started(now);
                const frame::FrameInput input = next_input();
                const bool shown = m_shown == input;
                if (!shown || m_unrendered)
                {
                    fill(input); // depth and position lookups read m_desc beside the image
                }
                note_scene_pose();
                if (shown)
                {
                    return false;
                }
                m_image = &m_backend->render(m_desc);
                m_unrendered = false;
                // The animation starts, or goes on, once no frame of it has to wait for the compiler.
                if (!m_shown || appearance(*m_shown) != appearance(input) || m_shown->supersample != input.supersample)
                {
                    m_state.hold_animation(!compile_ahead());
                }
                m_shown = input;
                m_fps.frame(now);
                note_truncation(now);
                return true;
            }

            // Asks for the pipelines the scene's animations can need under the look of m_desc. True when the
            // backend has everything it was asked for.
            [[nodiscard]] bool compile_ahead()
            {
                std::vector<frame::FrameDesc> frames;
                m_runtime->ahead(m_desc, frames);
                bool ready = true;
                for (const frame::FrameDesc &frame : frames)
                {
                    ready = m_backend->ready(frame, std::chrono::milliseconds{ 0 });
                }
                return ready;
            }

            // The state's input. While the backend still compiles what its look and variant need,
            // the image on screen lends those two, so everything else keeps moving.
            [[nodiscard]] frame::FrameInput next_input()
            {
                frame::FrameInput input = m_state.frame_input();
                SupersampleChoice supersample = supersample_for(input.look);
                input.supersample = supersample.factor;
                note_supersample(std::move(supersample.note));
                if (!m_shown)
                {
                    return input;
                }
                const frame::FrameInput &shown = *m_shown;
                const Appearance asked = appearance(input);
                if (asked == appearance(shown))
                {
                    m_awaited.reset();
                    return input;
                }
                if (m_awaited != asked || !m_backend->compiling())
                {
                    fill(input);
                    if (m_state.playing())
                    {
                        static_cast<void>(compile_ahead()); // the next line answers for it too
                    }
                    if (m_backend->ready(m_desc, COMPILE_GRACE))
                    {
                        m_awaited.reset();
                        return input;
                    }
                    m_awaited = asked;
                }
                input.look = shown.look;
                input.variant = shown.variant;
                input.supersample = supersample_for(input.look).factor;
                return input;
            }

            // Forgets the image, which the backend is about to replace or has lost. The next frame
            // then waits for its pipelines.
            void drop_image()
            {
                m_image = nullptr;
                m_shown.reset();
                m_awaited.reset();
                m_state.hold_animation(false);
            }

            // After a frame, the screen's or a screenshot's.
            void note_truncation(Clock::time_point now)
            {
                if (m_backend->stats().truncated && !m_truncation_shown)
                {
                    m_truncation_shown = true;
                    m_state.queue_message({ std::string(TRUNCATED_NOTE), viewer::MessageKind::Warning }, now);
                }
            }

            // Fills m_desc for `input`; a scene camera's pose goes back to the state, which a camera
            // action starts a free orbit from.
            void fill(const frame::FrameInput &input)
            {
                if (m_unrendered)
                {
                    m_runtime->refill(input, m_desc);
                }
                else
                {
                    m_runtime->update(input, m_desc);
                }
                m_unrendered = true;
            }

            // Camera keys drop the pose, also those that come back to the camera on screen.
            void note_scene_pose()
            {
                const uint32_t index = m_state.frame_input().scene_camera;
                if (index < m_runtime->cameras().size())
                {
                    const scene::Camera &camera = m_runtime->cameras()[index];
                    const frame::View &view = m_desc.view;
                    // inverse_view's columns are the camera's axes in world space.
                    const auto axis = [&view](size_t column)
                    {
                        const auto at = [&](size_t row)
                        { return static_cast<double>(view.inverse_view.m[column][row]); };
                        return dvec3{ at(0), at(1), at(2) };
                    };
                    m_state.set_scene_pose({ .eye = view.eye,
                                             .back = axis(2),
                                             .up = axis(1),
                                             .projection = camera.projection,
                                             .yfov = camera.yfov,
                                             .ymag = camera.ymag });
                }
            }

            void draw_hud()
            {
                if (!m_state.hud_visible() || m_size.rows == 0)
                {
                    return;
                }
                const std::vector<ui::Field> fields = viewer::hud_fields(m_state.hud(m_fps.value()));
                m_cells.draw(ui::layout_hud(fields, m_size.cols), 0, m_size.rows - 1, m_out);
            }

            bool write() { return m_out.empty() || written(m_session.write(m_out)); }

            // False when the terminal hung up.
            bool written(terminal::WriteResult result)
            {
                switch (result)
                {
                case terminal::WriteResult::Written:
                    return true;
                case terminal::WriteResult::Interrupted:
                    // The frame was cut short by a control request; draw it all again after it.
                    m_need.clear = true;
                    m_need.repaint = true;
                    m_need.cut = true;
                    return true;
                case terminal::WriteResult::Closed:
                    break;
                }
                return false;
            }

            // The earliest of the next message expiry, fps update, continuous frame, check on a compile,
            // file check and GPU notice.
            [[nodiscard]] std::optional<Clock::time_point> deadline() const
            {
                std::optional<Clock::time_point> next = m_state.message_deadline();
                const auto earlier = [&next](Clock::time_point at) { next = next ? std::min(*next, at) : at; };
                if (m_state.fps_shown())
                {
                    if (const std::optional<Clock::time_point> fps = m_fps.deadline())
                    {
                        earlier(*fps);
                    }
                }
                if (paced() && !m_state.help_open())
                {
                    earlier(m_pacer.next_start());
                }
                // A render already asked for waits for the help screen to close.
                if ((m_awaited && !m_need.render) || m_state.animation_held())
                {
                    earlier(Clock::now() + COMPILE_POLL);
                }
                if (m_load)
                {
                    earlier(m_load->uploading ? Clock::now() : m_load_poll);
                }
                else if (const std::optional<Clock::time_point> poll = m_watch.next_poll())
                {
                    earlier(*poll);
                }
                // A frame's messages arrive while it draws, after this pass took the news.
                if (gpu_messages().pending())
                {
                    earlier(std::max(Clock::now(), m_gpu_news_after));
                }
                return next;
            }

            // Input, a resize and control requests end the wait; the next pass reads what changed.
            void wait(std::optional<Clock::time_point> until) const { m_reader.wait(until); }

            platform::ThreadPool &m_pool;
            std::vector<std::string> m_files;
            size_t m_file = 0; // the file on screen
            Loaded &m_loaded;
            // The scene on screen: the first file's in m_loaded until another replaces it, then
            // m_owned.
            prep::PreparedScene *m_scene;
            std::unique_ptr<prep::PreparedScene> m_owned;
            // Declared after the scenes, which it may render from in place until it is destroyed.
            // Null from a device loss until the next install.
            std::unique_ptr<render::Backend> m_backend;
            // The GPU backend after a first loss, which the next install waits for.
            std::unique_ptr<DeviceJob> m_device_job;
            // Why the next install makes a CPU backend, for the HUD once it is on screen.
            std::optional<std::string> m_cpu_reason;
            render::GpuOptions m_gpu;
            output::Protocol m_protocol;
            uint32_t m_losses; // GPU devices lost in this session
            std::unique_ptr<Load> m_load;
            std::optional<FileRequest> m_queued; // asked for while m_load runs, which it replaces
            Clock::time_point m_load_poll;
            Clock::time_point m_gpu_news_after; // the earliest time for the next notice of GPU messages
            viewer::FileWatch m_watch;
            // The file on screen changed and no reload of it has ended since; another file's load
            // can cancel one.
            bool m_stale = false;
            terminal::Session &m_session;
            terminal::InputReader m_reader;
            input::Mapper m_mapper;
            bool m_cell_size_used;           // the presenter or the pointer conversion reads the cell size
            bool m_truncation_shown = false; // TRUNCATED_NOTE, once per scene
            output::Presenter &m_presenter;
            ui::TerminalCells m_cells;
            viewer::State &m_state;
            const viewer::Settings &m_settings;
            std::unique_ptr<frame::Runtime> m_runtime; // reads *m_scene
            frame::FrameDesc m_desc;
            FpsCounter m_fps;
            FramePacer m_pacer;
            std::vector<ui::HelpEntry> m_help;
            std::string m_help_key;    // empty when unbound
            uint32_t m_help_first = 0; // the help screen's top line

            terminal::Size m_size;
            terminal::CellRect m_viewport;
            output::PixelSize m_render;
            // The last rendered image, valid until the next render; null before the first.
            const render::Image *m_image = nullptr;
            std::optional<frame::FrameInput> m_shown; // m_image's; set exactly while it is
            // What the state asks for and the backend is still compiling, while m_shown's is drawn.
            std::optional<Appearance> m_awaited;
            bool m_unrendered = false; // no backend rendered m_desc since its last fill
            std::string m_out;
            Need m_need;
            struct
            {
                std::optional<uint32_t> asked;   // --supersample, unset for auto
                uint64_t auto_budget = 0;        // samples per frame --supersample auto may render
                std::optional<std::string> note; // the last reduction's
            } m_supersample;
        };

        int fail(const std::string &message)
        {
            print_line(stderr, "rasterminal: ", message);
            return 1;
        }

        // After the session has given the terminal back. Destroying the loop waits for a load still
        // running, which only sees its cancel between stages; from here a signal ends the process
        // meanwhile, and one that came earlier does now.
        int end_terminal_use(int status)
        {
#ifndef _WIN32
            // Nothing is left to do it once a signal's default action ends the process.
            platform::unlink_remembered_shm();
#endif
            platform::remove_interrupt_handler();
            return platform::finish_termination(status);
        }

        // The terminal part of startup and the loop; the session is gone when this returns.
        int run_session(
            const viewer::Settings &settings,
            const std::vector<std::string> &files,
            Loaded &loaded,
            const frame::Look &first_look,
            platform::ThreadPool &pool,
            const input::Bindings &bindings,
            viewer::FileWatch watch
        )
        {
            // Declared before the session, so what it holds prints once the terminal is back.
            HeldMessages held(gpu_messages());
            std::optional<terminal::Session> session;
            try
            {
                session.emplace();
            }
            catch (const std::exception &e)
            {
                return fail(e.what());
            }
            const terminal::Capabilities &caps = session->capabilities();
            const terminal::Size size = session->size();
            const output::Protocol chosen = protocol(settings.graphics, caps, size.cell);
            const std::unique_ptr<output::Presenter> presenter =
                output::make_presenter(chosen, caps, presenter_options(settings, caps), &pool);
            const output::Traits traits = presenter->traits();
            if (traits.needs_cell_size && (size.cell.width == 0 || size.cell.height == 0))
            {
                return fail(
                    "--graphics " + std::string(output::protocol_name(chosen)) +
                    ": the terminal does not report its cell size in pixels"
                );
            }

            const ColorMode color = presenter_options(settings, caps).color;
            const uint64_t auto_budget = sample_budget(chosen, loaded.backend->info());
            // The launch camera needs an aspect before the loop knows its first size.
            const output::PixelSize pixels =
                presenter->render_size(image_viewport(size, settings.hud, *presenter), size.cell);
            auto launched = launch(
                settings, loaded, first_look, auto_budget, std::max(pixels.width, 1U), std::max(pixels.height, 1U),
                stderr
            );
            if (!launched)
            {
                return fail(launched.error());
            }
            const viewer::PresenterDefaults defaults = presenter_defaults(chosen, color);
            frame::Look &launched_look = launched->input.look;
            launched_look.dither = traits.dithers;
            launched_look.background_colors =
                viewer::background_colors(settings.background_color, launched_look.background, defaults.backgrounds);
            launched_look.fxaa = settings.fxaa.value_or(defaults.fxaa);
            launched_look.transparent_background = launched_look.transparent_background && traits.keeps_alpha;

            viewer::State state(
                settings, launched->input, launched->camera, loaded.scene.metadata, defaults.backgrounds
            );
            // Read before the loop takes the backend.
            std::vector<std::string> lost;
            lost.reserve(loaded.lost.size());
            for (size_t i = 0; i < loaded.lost.size(); ++i)
            {
                lost.push_back(loss_message("continuing", lost_to_gpu(loaded, i)));
            }
            Loop loop(
                settings, files, loaded, pool, *session, *presenter, bindings, state, chosen, gpu_options(settings),
                std::move(watch)
            );
            std::string error;
            try
            {
                loop.layout();
                const frame::Runtime &runtime = loop.prepare();
                print_notes(runtime.notes(), stderr);
                const Clock::time_point now = Clock::now();
                for (std::string &text : lost)
                {
                    state.queue_message({ std::move(text), viewer::MessageKind::Warning }, now);
                }
                if (loaded.fallback)
                {
                    state.queue_message({ "CPU backend: " + *loaded.fallback, viewer::MessageKind::Warning }, now);
                }
                if (std::optional<std::string> note = undetected_protocol(settings.graphics, caps))
                {
                    state.queue_message({ std::move(*note), viewer::MessageKind::Warning }, now);
                }
                if (std::optional<viewer::HudMessage> warnings =
                        warnings_message(loaded.import_notes, loaded.scene, loop.upload_notes(), runtime))
                {
                    state.queue_message(std::move(*warnings), now);
                }
                session->set_title(file_name(files.front()));
                // Mouse reporting stays on with --no-input, so the wheel does not scroll the
                // terminal or turn into arrow keys.
                held.hold();
                session->set_emergency_removal(presenter->emergency_removal());
                session->enter(true);
                const int status = loop.run();
                loop.finish();
                session.reset();
                held.release();
                return end_terminal_use(status);
            }
            catch (const std::exception &e)
            {
                error = e.what();
            }
            loop.finish();
            session.reset();
            held.release();
            return end_terminal_use(fail(error));
        }
    } // namespace

    int run_interactive(
        const viewer::Settings &settings, const std::vector<std::string> &files, const input::Bindings &bindings
    )
    {
        platform::ThreadPool pool(thread_count(settings));
        // The presenter's defaults replace these once the session picks it.
        const frame::Look first_look = viewer::launch_look(settings, viewer::KITTY_DEFAULTS);
        // Before the load and the session: the session's console snapshot then has QuickEdit
        // off, so this guard, restoring last, turns it back on.
        // cppcheck-suppress unusedVariable -- held for its constructor and destructor, which are empty off Windows.
        const platform::QuickEditGuard quick_edit;
        ProgressLine line(stderr, platform::is_tty(2));
        const AttachedLine attached(gpu_messages(), line);
        // From the time the file had before the load, so a write during it reloads the file.
        viewer::FileWatch watch = settings.watch ? viewer::FileWatch(files.front(), Clock::now()) : viewer::FileWatch{};
        auto loaded = start(settings, files.front(), pool, line, 0);
        if (!loaded)
        {
            return fail(loaded.error());
        }

        int status = 0;
        {
            // Installed before the session, which installs its own restore handlers for SIGTERM
            // and SIGHUP over these and puts these back when it is destroyed.
            const platform::InterruptHandlerGuard interrupts;
            // Windows has no job control or resize signal, which cppcheck's multi-config scan
            // reports as constant.
            // cppcheck-suppress knownConditionTrueFalse
            if (!platform::install_interrupt_handler() || !platform::install_job_control_handler() ||
                // cppcheck-suppress knownConditionTrueFalse
                !platform::install_resize_handler())
            {
                return fail("cannot install the signal handlers");
            }
            status = run_session(settings, files, **loaded, first_look, pool, bindings, std::move(watch));
        }
        return platform::finish_termination(status);
    }
} // namespace app
