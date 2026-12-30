#pragma once

// The scene on screen and everything that replaces or redraws it: background loads, the backend and its
// recovery, supersampling, screenshots and the bar's messages. It knows nothing of where its images are
// shown. A front end owns the main loop, the input and the presentation, and calls all of this from one
// thread.

#include "src/app/common/fps_counter.h"
#include "src/app/common/startup.h"
#include "src/app/common/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/math/dlinalg.h"
#include "src/platform/expected.h"
#include "src/platform/stack_thread.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/types.h"
#include "src/ui/hud.h"
#include "src/viewer/actions.h"
#include "src/viewer/files.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace app
{
    class SceneView
    {
      public:
        using Clock = std::chrono::steady_clock;

        // What the front end has to draw. Each side sets these, and the front end clears what it drew.
        struct Redraw
        {
            bool image = false; // call render
            bool hud = false;   // the bar's text changed
            bool blank = false; // what is on screen belongs to no scene any more
            // A look asked for earlier can be drawn now. Nothing moved, so it needs no moving frame.
            bool refresh = false;
        };

        // The size and samples of a frame that is not the full picture.
        struct Draft
        {
            viewer::PixelSize size;
            uint32_t supersample = 1;
        };

        // How the full picture is drawn, and what drafts of it can be.
        struct Samples
        {
            uint32_t factor = 1;    // along a pixel's side
            bool fixed = false;     // the user asked for it
            bool any_factor = true; // a draft can have another one without waiting for the compiler
        };

        // What the front end follows after act, update or recover.
        struct Events
        {
            bool opened = false;   // a file came on screen, perhaps again: title() is its name
            bool released = false; // held keys were let go, so the input forgets them too
        };

        // `files` is the file list, the first of which `loaded` holds. The view takes the backend over,
        // since the scenes it loads later must outlive it. `budgets` are --supersample auto's where the
        // images go. `state` starts from the launch input for `loaded`.
        SceneView(
            const viewer::Settings &settings,
            std::vector<std::string> files,
            Loaded &loaded,
            platform::ThreadPool &pool,
            const SampleBudgets &budgets,
            viewer::State &state,
            viewer::FileWatch watch
        );
        ~SceneView();

        SceneView(const SceneView &) = delete;
        SceneView &operator=(const SceneView &) = delete;
        SceneView(SceneView &&) = delete;
        SceneView &operator=(SceneView &&) = delete;

        // The image size in pixels, which asks for a render at it. Nothing renders at an empty size.
        void resize(viewer::PixelSize size);
        [[nodiscard]] viewer::PixelSize size() const noexcept { return m_size; }

        // The first update, whose runtime notes the caller prints before it takes the screen.
        [[nodiscard]] const frame::Runtime &prepare();
        // Queues the start's messages: devices lost, why the CPU renders, the front end's own `note`,
        // the load warnings. Once, after prepare.
        void announce(std::optional<std::string> note, Clock::time_point now);

        // An action with the pointer of its payload; a Point's surface is filled in here. The caller
        // carries out `quit`, `help` and `viewport`.
        viewer::Changes act(viewer::Action action, Clock::time_point now, viewer::Pointer pointer = {});

        // Background work and timers: a load's progress and its end, the file watch, finished
        // pipelines, messages, the fps field. Uploads a loaded scene, which blocks.
        void update(Clock::time_point now);

        // Whether an image can be rendered: there is a backend and the size is not empty.
        [[nodiscard]] bool drawable() const noexcept { return m_backend && m_size.width != 0; }
        // Whether frames follow each other without input. Never at an empty size, where nothing
        // renders and a paced loop would spin.
        [[nodiscard]] bool animating() const { return drawable() && m_state.continuous(); }
        [[nodiscard]] Samples samples();
        // Whether the image shows an older look while the backend compiles the one asked for.
        [[nodiscard]] bool awaiting() const { return m_awaited.has_value() && m_backend->compiling(); }
        // Brings image() to the state's frame at `now`, in full or as `draft` says; false when the
        // image stays as it was. With `keep_better` that includes one with more than the draft asks for.
        bool render(Clock::time_point now, const std::optional<Draft> &draft = {}, bool keep_better = true);
        // The last rendered image, valid until the next render, update, act or recover. Null when
        // there is none to show.
        [[nodiscard]] const render::Image *image() const noexcept { return m_image; }

        // After a render::DeviceLost from any call above: drops the backend and reloads the scene.
        void recover(Clock::time_point now);

        [[nodiscard]] Redraw &redraw() noexcept { return m_redraw; }
        [[nodiscard]] Events take_events() noexcept;
        [[nodiscard]] std::string title() const;
        // `motion_quality`: of moving frames in percent, while they are below the best.
        [[nodiscard]] std::vector<ui::Field> hud(std::optional<int> motion_quality) const;

        // When update has something to do without input, frames of an animation aside.
        [[nodiscard]] std::optional<Clock::time_point> deadline() const;

      private:
        // The part of a frame's input that a key can change and that chooses GPU pipelines.
        struct Appearance
        {
            frame::Look look;
            uint32_t variant = scene::NONE;

            bool operator==(const Appearance &) const = default;
        };

        struct FileRequest
        {
            size_t file = 0;
            bool reload = false;
        };

        struct SceneLaunch
        {
            viewer::LaunchCamera camera;
            frame::FrameInput input;
            std::optional<std::string> note; // why the options naming scene items did not apply
        };

        struct Load;
        using DeviceJob = platform::StackJob<DeviceResult>;

        void apply(const viewer::Changes &changes, Clock::time_point now);
        [[nodiscard]] std::string lose_device(std::string_view going);
        void make_backend();
        void upload(const prep::PreparedScene &scene, std::vector<std::string> &lost);
        [[nodiscard]] std::optional<dvec3> surface_under(const viewer::Pointer &pointer) const;
        void reframe();
        [[nodiscard]] double aspect() const;
        [[nodiscard]] size_t target_file() const;
        void step_file(int32_t step, Clock::time_point now);
        void request_file(size_t file, bool reload, Clock::time_point now);
        void start_load(FileRequest request, Clock::time_point now);
        void show_load_progress();
        [[nodiscard]] std::string load_text() const;
        void poll_load(Clock::time_point now);
        void reload_after_loss(Clock::time_point now);
        void give_up(const Load &load, Clock::time_point now);
        [[nodiscard]] platform::Expected<SceneLaunch, std::string>
        launch_scene(const prep::PreparedScene &scene, bool screen_up) const;
        void install(std::unique_ptr<prep::PreparedScene> scene, const Load &load, Clock::time_point now);
        void screenshot(Clock::time_point now);
        void show_gpu_messages(Clock::time_point now);
        [[nodiscard]] SupersampleChoice supersample_for(const frame::Look &look) const;
        void note_supersample(std::optional<std::string> note);
        [[nodiscard]] bool compile_ahead();
        void compile_factors();
        [[nodiscard]] frame::FrameInput drawn(frame::FrameInput input) const;
        [[nodiscard]] frame::FrameInput next_input();
        void drop_image();
        void note_truncation(Clock::time_point now);
        void fill(const frame::FrameInput &input);
        void note_scene_pose();
        [[nodiscard]] static Appearance appearance(const frame::FrameInput &input);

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
        uint32_t m_losses; // GPU devices lost in this session
        std::unique_ptr<Load> m_load;
        std::optional<FileRequest> m_queued; // asked for while m_load runs, which it replaces
        Clock::time_point m_load_poll;
        Clock::time_point m_gpu_news_after; // the earliest time for the next notice of GPU messages
        viewer::FileWatch m_watch;
        // The file on screen changed and no reload of it has ended since; another file's load
        // can cancel one.
        bool m_stale = false;
        bool m_truncation_shown = false; // TRUNCATED_NOTE, once per scene
        viewer::State &m_state;
        const viewer::Settings &m_settings;
        std::unique_ptr<frame::Runtime> m_runtime; // reads *m_scene
        frame::FrameDesc m_desc;
        FpsCounter m_fps;
        viewer::PixelSize m_size;
        const render::Image *m_image = nullptr;
        // m_image's, set exactly while it is, with the widths of the full picture.
        std::optional<frame::FrameInput> m_shown;
        // What the state asks for and the backend is still compiling, while m_shown's is drawn.
        std::optional<Appearance> m_awaited;
        bool m_factors_ready = false; // nothing is left to compile for another supersample factor
        bool m_unrendered = false;    // no backend rendered m_desc since its last fill
        Redraw m_redraw;
        Events m_events;
        SampleBudgets m_budgets;
        struct
        {
            std::optional<uint32_t> asked;   // --supersample, unset for auto
            uint64_t auto_budget = 0;        // samples per frame --supersample auto may render
            std::optional<std::string> note; // the last reduction's
        } m_supersample;
    };
} // namespace app
