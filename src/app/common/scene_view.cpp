#include "src/app/common/scene_view.h"

#include "src/app/common/gpu_messages.h"
#include "src/app/common/launch.h"
#include "src/app/common/startup.h"
#include "src/app/common/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/import/diagnostics.h"
#include "src/math/dlinalg.h"
#include "src/output/png/png.h"
#include "src/platform/expected.h"
#include "src/platform/path.h"
#include "src/platform/progress.h"
#include "src/platform/stack_thread.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/ui/hud.h"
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
        std::string file_name(const std::string &path)
        {
            return platform::path_utf8(platform::utf8_path(path).filename());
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

        // The bar's message for a lost GPU device: `going` is what the scene does next, on a new
        // device or the CPU.
        std::string loss_message(std::string_view going, bool to_gpu)
        {
            return "GPU device lost; " + std::string(going) + " on " + (to_gpu ? "a new device" : "the CPU");
        }

        // How often a background load's progress is read, which is also how soon its end is
        // noticed.
        constexpr std::chrono::milliseconds LOAD_POLL{ 100 };
        uint64_t rendered_pixels(const frame::FrameInput &input)
        {
            return samples(input.output_width, input.output_height, input.supersample);
        }

        // A look whose pipelines the driver has cached compiles within the grace, so it shows at once.
        constexpr std::chrono::milliseconds COMPILE_GRACE{ 8 };
        constexpr std::chrono::milliseconds COMPILE_POLL{ 10 };
        constexpr uint32_t SCREENSHOT_HEIGHT = 1080; // with the view's aspect, when --screenshot-size is unset
    } // namespace

    // A file loading on a thread of its own while the old scene stays on screen.
    struct SceneView::Load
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

    SceneView::SceneView(
        const viewer::Settings &settings,
        std::vector<std::string> files,
        Loaded &loaded,
        platform::ThreadPool &pool,
        const Sampling &sampling,
        viewer::State &state,
        viewer::FileWatch watch
    )
        : m_pool(pool), m_files(std::move(files)), m_loaded(loaded), m_scene(&loaded.scene),
          m_backend(std::move(loaded.backend)), m_losses(loaded.losses), m_watch(std::move(watch)), m_state(state),
          m_settings(settings), m_runtime(std::make_unique<frame::Runtime>(loaded.scene, &pool)), m_sampling(sampling),
          m_supersample{ .asked = settings.supersample,
                         .auto_budget = sample_budget(sampling.budgets, m_backend->info()),
                         .note = {} }
    {
    }

    SceneView::~SceneView() = default;

    void SceneView::resize(viewer::PixelSize size)
    {
        m_size = size.width == 0 || size.height == 0 ? viewer::PixelSize{} : size;
        m_state.set_output_size(m_size.width, m_size.height);
        m_redraw.image = true;
    }

    const frame::Runtime &SceneView::prepare()
    {
        fill(m_state.frame_input());
        return *m_runtime;
    }

    void SceneView::announce(std::optional<std::string> note, Clock::time_point now)
    {
        for (size_t i = 0; i < m_loaded.lost.size(); ++i)
        {
            m_state.queue_message(
                { loss_message("continuing", lost_to_gpu(m_loaded, *m_backend, i)), viewer::MessageKind::Warning }, now
            );
        }
        if (m_loaded.fallback)
        {
            m_state.queue_message({ "CPU backend: " + *m_loaded.fallback, viewer::MessageKind::Warning }, now);
        }
        if (note)
        {
            m_state.queue_message({ std::move(*note), viewer::MessageKind::Warning }, now);
        }
        if (std::optional<viewer::HudMessage> warnings =
                warnings_message(m_loaded.import_notes, m_loaded.scene, m_backend->upload_notes(), *m_runtime))
        {
            m_state.queue_message(std::move(*warnings), now);
        }
    }

    viewer::Changes SceneView::act(viewer::Action action, Clock::time_point now, viewer::Pointer pointer)
    {
        if (viewer::info(action).payload == viewer::Payload::Point)
        {
            pointer.surface = surface_under(pointer);
        }
        const viewer::Changes changes = m_state.apply(action, now, pointer);
        apply(changes, now);
        return changes;
    }

    void SceneView::apply(const viewer::Changes &changes, Clock::time_point now)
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
        m_redraw.image = m_redraw.image || changes.render;
        m_redraw.hud = m_redraw.hud || changes.hud;
    }

    void SceneView::update(Clock::time_point now)
    {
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
            m_redraw.refresh = true;
        }
        if (m_state.animation_held() && !m_backend->compiling())
        {
            m_state.hold_animation(false);
        }
        if (m_state.expire_messages(now))
        {
            m_redraw.hud = true;
        }
        show_gpu_messages(now);
        if (m_fps.update(now) && m_state.fps_shown())
        {
            m_redraw.hud = true;
        }
    }

    void SceneView::recover(Clock::time_point now)
    {
        m_state.show_message({ lose_device("reloading"), viewer::MessageKind::Warning }, now);
        // A load running or queued installs into the next backend; without one the
        // file on screen loads again.
        if (!m_queued && (!m_load || m_load->progress.cancelled()))
        {
            request_file(m_file, true, now);
        }
    }

    SceneView::Events SceneView::take_events() noexcept
    {
        return std::exchange(m_events, Events{});
    }

    std::string SceneView::title() const
    {
        return file_name(m_files[m_file]);
    }

    std::vector<ui::Field> SceneView::hud(std::optional<int> motion_quality) const
    {
        return viewer::hud_fields(m_state.hud(m_fps.value(), motion_quality));
    }

    std::optional<SceneView::Clock::time_point> SceneView::deadline() const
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
        // A render already asked for waits for the help screen to close.
        if ((m_awaited && !m_redraw.image && !m_redraw.refresh) || m_state.animation_held())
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
        // A frame's messages arrive while it draws, after update took the news.
        if (gpu_messages().pending())
        {
            earlier(std::max(Clock::now(), m_gpu_news_after));
        }
        return next;
    }

    // The lost backend goes at once, with the image it held, and nothing renders
    // until a load installs into the next one. The first loss starts a new device;
    // later ones leave the install a CPU backend to make. Returns the bar's
    // message, which `going` begins.
    std::string SceneView::lose_device(std::string_view going)
    {
        drop_image();
        m_backend.reset();
        ++m_losses;
        // No frame moves the camera for a held key until the install.
        m_state.release_all();
        m_events.released = true;
        if (m_losses == 1)
        {
            m_device_job = std::make_unique<DeviceJob>(
                platform::WORKER_STACK_BYTES, [options = gpu_options(m_settings)] { return create_device(options); }
            );
        }
        else
        {
            m_cpu_reason = "the GPU device was lost twice";
        }
        m_redraw.blank = true;
        m_redraw.image = true;
        return loss_message(going, m_losses == 1);
    }

    // The backend after a loss or a failed GPU upload: the device job's, once it ends,
    // else a CPU backend. The auto supersample budget follows it.
    void SceneView::make_backend()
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
        m_supersample.auto_budget = sample_budget(m_sampling.budgets, m_backend->info());
    }

    // Uploads `scene`, making a backend first when there is none.
    // A loss during the upload counts as the next loss, and `lost` gets its message. A GPU
    // that cannot hold the scene gives way to the CPU as at startup: with --backend auto,
    // or after a loss. Upload only reads the scene, so the CPU backend takes the same one.
    // Other errors end the loop, since the backend may have dropped the old scene already.
    void SceneView::upload(const prep::PreparedScene &scene, std::vector<std::string> &lost)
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

    // The surface under the cursor in the frame on screen, if one is shown and was hit.
    std::optional<dvec3> SceneView::surface_under(const viewer::Pointer &pointer) const
    {
        if (m_image == nullptr || !m_shown || m_size.width == 0)
        {
            return std::nullopt;
        }
        const auto width = static_cast<double>(m_image->width);
        const auto height = static_cast<double>(m_image->height);
        const double x = std::floor((pointer.x * height) + (width / 2.0));
        const double y = std::floor((pointer.y * height) + (height / 2.0));
        if (x < 0.0 || y < 0.0 || x >= width || y >= height)
        {
            return std::nullopt;
        }
        const float depth = m_backend->depth_at(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
        return viewer::surface_point(m_desc.view, pointer.x, pointer.y, depth);
    }

    // A new launch camera framing the scene's bounds about the new up axis, with the
    // fallback the file got when it loaded.
    void SceneView::reframe()
    {
        const auto launched = launch_scene(*m_scene, true);
        if (launched)
        {
            m_state.relaunch(launched->camera);
        }
    }

    double SceneView::aspect() const
    {
        return m_size.height == 0 ? 1.0 : static_cast<double>(m_size.width) / static_cast<double>(m_size.height);
    }

    // The file the next file key steps from: the one loading or asked for last.
    size_t SceneView::target_file() const
    {
        if (m_queued)
        {
            return m_queued->file;
        }
        return m_load && !m_load->progress.cancelled() ? m_load->file : m_file;
    }

    void SceneView::step_file(int32_t step, Clock::time_point now)
    {
        const size_t count = m_files.size();
        if (count < 2)
        {
            m_state.show_message({ "There is no other file", viewer::MessageKind::Info }, now);
            m_redraw.hud = true;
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
    void SceneView::request_file(size_t file, bool reload, Clock::time_point now)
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

    void SceneView::start_load(FileRequest request, Clock::time_point now)
    {
        m_load = std::make_unique<Load>(request.file, request.reload, m_settings, m_files[request.file], m_pool, now);
        show_load_progress();
        m_load_poll = now + LOAD_POLL;
    }

    // The bar names the file that will load next, with the stage of its load once it runs.
    void SceneView::show_load_progress()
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
            m_redraw.hud = true;
        }
    }

    std::string SceneView::load_text() const
    {
        const platform::Progress::Snapshot snapshot = m_load->progress.snapshot();
        std::string text = "Loading " + file_name(m_files[m_load->file]);
        if (*snapshot.stage != '\0')
        {
            text += ": ";
            text += snapshot.stage;
            if (snapshot.total > 0)
            {
                text += ' ' + std::to_string(std::min<uint64_t>(snapshot.done * 100 / snapshot.total, 100)) + '%';
            }
        }
        return text;
    }

    // Follows the background load: its progress while it runs, then a queued file, or the
    // upload and the new scene. A failed load keeps the scene on screen and shows why.
    void SceneView::poll_load(Clock::time_point now)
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
            m_redraw.hud = true;
            reload_after_loss(now);
            return;
        }
        if (!m_load->uploading)
        {
            // The upload blocks the loop, so the bar says so first.
            m_load->uploading = true;
            m_state.set_loading("Loading " + file_name(m_files[m_load->file]) + ": upload");
            m_redraw.hud = true;
            return;
        }
        const std::unique_ptr<Load> load = std::move(m_load);
        if (load->file == m_file && load->reload)
        {
            m_stale = false;
        }
        m_state.set_loading(std::nullopt);
        m_redraw.hud = true;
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
    void SceneView::reload_after_loss(Clock::time_point now)
    {
        if (!m_backend && !m_load)
        {
            request_file(m_file, true, now);
        }
    }

    // After a load that failed. A failed reload of the file on screen is not retried, so a
    // file broken on disk cannot reload forever.
    void SceneView::give_up(const Load &load, Clock::time_point now)
    {
        if (load.file != m_file || !load.reload)
        {
            reload_after_loss(now);
        }
    }

    // The launch camera and frame input for `scene` from the options, about the up axis on
    // screen when `screen_up`, as a reload and a reframe keep it.
    platform::Expected<SceneView::SceneLaunch, std::string>
    SceneView::launch_scene(const prep::PreparedScene &scene, bool screen_up) const
    {
        viewer::Settings settings = m_settings;
        if (screen_up)
        {
            settings.up = m_state.frame_input().up;
        }
        const auto attempt = [&](const viewer::Settings &options) -> platform::Expected<SceneLaunch, std::string>
        {
            const prep::WorldBounds bounds = frame::world_bounds(scene, options.up);
            auto camera = viewer::launch_camera(options, scene.metadata, bounds, aspect());
            if (!camera)
            {
                return platform::Unexpected{ std::move(camera.error()) };
            }
            auto input = viewer::launch_input(
                options, scene.metadata, *camera, m_state.frame_input().look, std::max(m_size.width, 1U),
                std::max(m_size.height, 1U)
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
    void SceneView::install(std::unique_ptr<prep::PreparedScene> scene, const Load &load, Clock::time_point now)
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
        m_events.opened = true;

        m_state.replace_scene(m_scene->metadata, launched->camera, launched->input, load.reload);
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
        m_redraw.image = true;
    }

    // Renders the view offscreen at --screenshot-size, as --output would, and saves it.
    void SceneView::screenshot(Clock::time_point now)
    {
        if (!m_backend)
        {
            m_state.show_message({ "Screenshot: no scene on screen", viewer::MessageKind::Error }, now);
            m_redraw.hud = true;
            return;
        }
        viewer::PixelSize pixels{ .width = 0, .height = SCREENSHOT_HEIGHT };
        if (m_settings.screenshot_size)
        {
            pixels = *m_settings.screenshot_size;
        }
        else
        {
            pixels.width = std::max(1U, static_cast<uint32_t>(std::lround(aspect() * SCREENSHOT_HEIGHT)));
        }
        frame::FrameInput input = m_state.frame_input();
        input.output_width = pixels.width;
        input.output_height = pixels.height;
        // The look --output renders with, rather than the presenter's.
        input.look.dither = true;
        input.look.fxaa = m_settings.fxaa.value_or(viewer::PNG_DEFAULTS.fxaa);
        input.look.transparent_background = m_settings.transparent_background;
        input.look.background_colors = viewer::background_colors(
            m_settings.background_color, input.look.background, viewer::PNG_DEFAULTS.backgrounds
        );
        const auto supersample = choose_supersample(
            m_settings.supersample, PNG_SAMPLE_BUDGET, pixels.width, pixels.height, m_backend->limits(input.look)
        );
        if (!supersample)
        {
            m_state.show_message({ "Screenshot: " + supersample.error(), viewer::MessageKind::Error }, now);
            m_redraw.hud = true;
            return;
        }
        input.supersample = supersample->factor;
        // The runtime tracks changes against the description it filled last, so the
        // screenshot reuses the screen's.
        const bool on_screen = std::exchange(m_image, nullptr) != nullptr;
        fill(input);
        const render::Image &rendered = m_backend->render(m_desc);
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
        const std::filesystem::file_status status = std::filesystem::status(platform::utf8_path(target), ignored);
        const bool special = std::filesystem::exists(status) && !std::filesystem::is_regular_file(status);
        if (special)
        {
            error = "not a regular file";
        }
        const bool saved = !special && output::write_png(rendered, target, error);
        // A screenshot usually renders far more pixels than the screen.
        m_backend->release_targets();
        // The terminal still shows its picture, so only what lookups under the cursor read is drawn again.
        if (on_screen && m_shown && drawable())
        {
            fill(drawn(*m_shown));
            m_image = &m_backend->render(m_desc);
            m_unrendered = false;
        }
        // The name leads, so a bar too narrow for the whole path cuts the directory.
        const std::string directory = platform::path_utf8(platform::utf8_path(target).parent_path());
        std::string text = saved ? "Saved " + file_name(target) : file_name(target) + ": " + error;
        if (!directory.empty())
        {
            text += saved ? " in " + directory : " (in " + directory + ")";
        }
        m_state.show_message({ std::move(text), saved ? viewer::MessageKind::Info : viewer::MessageKind::Error }, now);
        m_redraw.hud = true;
    }

    // At most one bar message per MESSAGE_TIME, so a message every frame cannot grow the
    // bar's queue; the news gathers in between. A message from another thread while the
    // loop waits for input shows at the next wake, and a device loss's show_message drops a
    // queued notice; both print at exit anyway.
    void SceneView::show_gpu_messages(Clock::time_point now)
    {
        if (now < m_gpu_news_after)
        {
            return;
        }
        if (std::optional<viewer::HudMessage> message = news_message(gpu_messages().take_news()))
        {
            m_state.queue_message(std::move(*message), now);
            m_gpu_news_after = now + viewer::MESSAGE_TIME;
            m_redraw.hud = true;
        }
    }

    // Auto's factor follows the size through its sample budget, and any factor can pass the
    // backend's limits with another size, look or backend, so each frame chooses it again.
    SupersampleChoice SceneView::supersample_for(const frame::Look &look) const
    {
        auto choice = rechoose_supersample(
            m_supersample.asked, m_supersample.auto_budget, m_size.width, m_size.height, m_backend->limits(look),
            m_sampling.most_kept
        );
        if (!choice)
        {
            throw std::runtime_error(choice.error());
        }
        return std::move(*choice);
    }

    // A reduction's note replaces the last one, which can name a size the window no longer has.
    void SceneView::note_supersample(std::optional<std::string> note)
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

    SceneView::Samples SceneView::samples()
    {
        m_factors_ready = m_factors_ready || !m_backend->compiling();
        // Samples that stay pixels need no pipelines of their own.
        const bool kept = m_sampling.most_kept != 0;
        return { .factor = supersample_for(m_state.frame_input().look).factor,
                 .fixed = m_supersample.asked.has_value(),
                 .any_factor = kept || m_factors_ready };
    }

    bool SceneView::render(Clock::time_point now, const std::optional<Draft> &draft, bool keep_better)
    {
        m_state.start_frame(now);
        if (!drawable())
        {
            drop_image();
            return true;
        }
        frame::FrameInput input = next_input();
        const bool other_look = !m_shown || appearance(*m_shown) != appearance(input);
        if (draft)
        {
            input.output_width = draft->size.width;
            input.output_height = draft->size.height;
            // A look that just became ready has only the full picture's factor compiled.
            const bool ready = m_sampling.most_kept != 0 || (m_factors_ready && !other_look);
            input.supersample = ready ? draft->supersample : input.supersample;
        }
        bool same = false; // the picture on screen, in whatever size
        bool shown = false;
        if (m_shown)
        {
            frame::FrameInput resized = *m_shown;
            resized.output_width = input.output_width;
            resized.output_height = input.output_height;
            resized.supersample = input.supersample;
            same = resized == input;
            shown = m_shown == input || (same && keep_better && m_shown->output_width >= input.output_width &&
                                         rendered_pixels(*m_shown) >= rendered_pixels(input));
        }
        if (!shown || m_unrendered)
        {
            fill(drawn(shown ? *m_shown : input)); // depth and position lookups read m_desc beside the image
        }
        note_scene_pose();
        if (shown)
        {
            return false;
        }
        m_image = &m_backend->render(m_desc);
        m_unrendered = false;
        if (other_look)
        {
            // The animation starts, or goes on, once no frame of it has to wait for the compiler.
            m_state.hold_animation(!compile_ahead());
            compile_factors();
        }
        m_shown = input;
        if (!same)
        {
            m_fps.frame(now);
        }
        note_truncation(now);
        return true;
    }

    // The input a frame is drawn with: line widths and point sizes are in pixels of the full picture, and
    // samples that stay pixels make a larger one.
    frame::FrameInput SceneView::drawn(frame::FrameInput input) const
    {
        if (input.output_height != m_size.height)
        {
            const float scale = static_cast<float>(input.output_height) / static_cast<float>(m_size.height);
            input.look.line_width *= scale;
            input.look.point_size *= scale;
        }
        keep_samples(input, m_sampling);
        return input;
    }

    // Asks for the pipelines of every supersample factor a draft with the look of m_desc can have, also
    // for what its animations turn into.
    void SceneView::compile_factors()
    {
        const frame::View view = m_desc.view;
        const uint32_t factors = m_sampling.most_kept == 0 ? m_backend->limits(m_desc.look).max_supersample : 1;
        for (uint32_t factor = 1; factor <= factors; factor++)
        {
            m_desc.view.supersample = factor;
            static_cast<void>(m_backend->ready(m_desc, std::chrono::milliseconds{ 0 }));
            static_cast<void>(compile_ahead());
        }
        m_desc.view = view;
        m_factors_ready = !m_backend->compiling();
    }

    // Asks for the pipelines the scene's animations can need under the look of m_desc. True when the
    // backend has everything it was asked for.
    bool SceneView::compile_ahead()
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
    frame::FrameInput SceneView::next_input()
    {
        frame::FrameInput input = m_state.frame_input();
        input.aspect = aspect();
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
    void SceneView::drop_image()
    {
        m_image = nullptr;
        m_shown.reset();
        m_awaited.reset();
        m_state.hold_animation(false);
    }

    // After a frame, the screen's or a screenshot's.
    void SceneView::note_truncation(Clock::time_point now)
    {
        if (m_backend->stats().truncated && !m_truncation_shown)
        {
            m_truncation_shown = true;
            m_state.queue_message({ std::string(TRUNCATED_NOTE), viewer::MessageKind::Warning }, now);
        }
    }

    void SceneView::fill(const frame::FrameInput &input)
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

    // A scene camera's pose goes to the state, which a camera action starts a free orbit from.
    // Camera keys drop the pose, also those that come back to the camera on screen.
    void SceneView::note_scene_pose()
    {
        const uint32_t index = m_state.frame_input().scene_camera;
        if (index < m_runtime->cameras().size())
        {
            const scene::Camera &camera = m_runtime->cameras()[index];
            const frame::View &view = m_desc.view;
            // inverse_view's columns are the camera's axes in world space.
            const auto axis = [&view](size_t column)
            {
                const auto at = [&](size_t row) { return static_cast<double>(view.inverse_view.m[column][row]); };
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

    SceneView::Appearance SceneView::appearance(const frame::FrameInput &input)
    {
        return { .look = input.look, .variant = input.variant };
    }
} // namespace app
