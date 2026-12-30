#include "tests/test.h"
#include "src/app/common/gpu_messages.h"
#include "src/app/common/launch.h"
#include "src/app/common/scene_view.h"
#include "src/app/common/startup.h"
#include "src/app/common/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/import/diagnostics.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/viewer/actions.h"
#include "src/viewer/files.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"
#include "tests/loader_util.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    using Clock = app::SceneView::Clock;
    using viewer::Action;

    constexpr const char *HOUSE = "tests/fixtures/z_up.stl";
    constexpr const char *DOME = "tests/fixtures/bump_dome.obj";
    constexpr const char *PLAYED = "tests/fixtures/played.gltf";
    constexpr const char *MISSING = "tests/fixtures/missing.gltf";
    constexpr viewer::PixelSize SIZE{ .width = 64, .height = 48 };

    struct Faults
    {
        bool lose_render = false; // the next render finds the device gone
        bool compiling = false;   // no look but the one on screen is ready
        uint32_t renders = 0;
        frame::View view; // of the last render
        // Asked for ahead of a render: how many frames with each supersample factor.
        std::map<uint32_t, uint32_t> asked;
        float line_width = 0.0f;
        float point_size = 0.0f;
    };

    // The CPU backend, reported as a GPU whose device `faults` can take away.
    class LosableBackend final : public render::Backend
    {
      public:
        LosableBackend(std::unique_ptr<render::Backend> inner, Faults &faults)
            : m_inner(std::move(inner)), m_faults(faults)
        {
        }

        void upload(const prep::PreparedScene &scene, platform::Progress &progress) override
        {
            m_inner->upload(scene, progress);
        }
        void release_uploaded(prep::PreparedScene &scene) override { m_inner->release_uploaded(scene); }
        const render::Image &render(const frame::FrameDesc &frame) override
        {
            if (std::exchange(m_faults.lose_render, false))
            {
                throw render::DeviceLost("lost by the test");
            }
            ++m_faults.renders;
            m_faults.view = frame.view;
            m_faults.line_width = frame.look.line_width;
            m_faults.point_size = frame.look.point_size;
            return m_inner->render(frame);
        }
        [[nodiscard]] bool ready(const frame::FrameDesc &frame, std::chrono::milliseconds /*wait*/) override
        {
            ++m_faults.asked[frame.view.supersample];
            return !m_faults.compiling;
        }
        [[nodiscard]] bool compiling() override { return m_faults.compiling; }
        void release_targets() override { m_inner->release_targets(); }
        [[nodiscard]] std::optional<render::Hit> id_at(uint32_t x, uint32_t y) const override
        {
            return m_inner->id_at(x, y);
        }
        [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const override { return m_inner->depth_at(x, y); }
        [[nodiscard]] render::Limits limits(const frame::Look &look) const override { return m_inner->limits(look); }
        [[nodiscard]] render::Info info() const override
        {
            render::Info info = m_inner->info();
            info.kind = render::BackendKind::Gpu;
            return info;
        }
        [[nodiscard]] const render::FrameStats &stats() const override { return m_inner->stats(); }
        [[nodiscard]] std::span<const std::string> upload_notes() const override { return m_inner->upload_notes(); }

      private:
        std::unique_ptr<render::Backend> m_inner;
        Faults &m_faults;
    };

    viewer::Settings cpu_settings()
    {
        viewer::Settings settings;
        settings.backend = viewer::Backend::Cpu;
        settings.supersample = 1;
        settings.watch = false;
        return settings;
    }

    // A front end with no screen: it holds what one owns and passes the time in.
    struct Viewer
    {
        explicit Viewer(
            std::vector<std::string> files,
            viewer::Settings options = cpu_settings(),
            uint32_t losses = 0,
            const app::Sampling &sampling = SAMPLING
        )
            : settings(std::move(options)), pool(2)
        {
            platform::Progress progress;
            auto scene = app::load_scene(settings, files.front(), pool, progress, loaded.import_notes);
            ASSERT_TRUE(scene.has_value());
            loaded.scene = std::move(*scene);
            auto cpu = render::create_cpu_backend(pool, render::CpuOptions{});
            ASSERT_TRUE(cpu.has_value());
            loaded.backend = std::make_unique<LosableBackend>(std::move(*cpu), faults);
            loaded.backend->upload(loaded.scene, progress);
            loaded.losses = losses;
            std::FILE *notes = std::tmpfile();
            ASSERT_TRUE(notes != nullptr);
            const auto launched = app::launch(
                settings, loaded, viewer::launch_look(settings, viewer::PNG_DEFAULTS), sampling, SIZE.width,
                SIZE.height, notes
            );
            std::fclose(notes);
            ASSERT_TRUE(launched.has_value());
            state = std::make_unique<viewer::State>(
                settings, launched->input, launched->camera, loaded.scene.metadata, viewer::PNG_DEFAULTS.backgrounds
            );
            view = std::make_unique<app::SceneView>(
                settings, std::move(files), loaded, pool, sampling, *state, viewer::FileWatch{}
            );
            view->resize(SIZE);
            static_cast<void>(view->prepare());
        }

        // Renders what is asked for, as a front end's pass does, and forgets the request.
        [[nodiscard]] bool draw() const
        {
            const bool drawn = view->redraw().image && view->render(now);
            view->redraw() = {};
            return drawn;
        }

        // Passes until the bar shows no load. A load's end is read at most every 100 ms of `now`.
        // The limit is for a hang; sanitizer builds take seconds for these files.
        void finish_load()
        {
            const Clock::time_point give_up = Clock::now() + std::chrono::seconds(60);
            while (state->hud(std::nullopt).loading && Clock::now() < give_up)
            {
                now += std::chrono::milliseconds(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                view->update(now);
            }
            ASSERT_FALSE(state->hud(std::nullopt).loading.has_value());
        }

        [[nodiscard]] std::string message() const
        {
            const std::optional<viewer::HudMessage> shown = state->hud(std::nullopt).message;
            return shown ? shown->text : "";
        }

        // Every message from the one on screen on, in order.
        std::vector<std::string> messages()
        {
            std::vector<std::string> all;
            for (std::string text = message(); !text.empty(); text = message())
            {
                all.push_back(std::move(text));
                // Messages of an install count from the clock, which can be ahead of `now`.
                now = std::max(now, state->message_deadline().value_or(now));
                static_cast<void>(state->expire_messages(now));
            }
            return all;
        }

        static constexpr uint64_t BUDGET = uint64_t{ 1 } << 30U;
        static constexpr app::Sampling SAMPLING = { .budgets = { .cpu = BUDGET, .gpu = BUDGET } };

        viewer::Settings settings;
        platform::ThreadPool pool;
        Faults faults;
        app::Loaded loaded;
        std::unique_ptr<viewer::State> state;
        std::unique_ptr<app::SceneView> view; // reads everything above
        Clock::time_point now = Clock::now();
    };
} // namespace

TEST(scene_view, renders_only_what_changed)
{
    Viewer v({ HOUSE });
    ASSERT_TRUE(v.view->drawable());
    ASSERT_TRUE(v.view->image() == nullptr);
    ASSERT_TRUE(v.draw());
    ASSERT_TRUE(v.view->image() != nullptr);
    ASSERT_EQ(v.view->image()->width, SIZE.width);
    ASSERT_EQ(v.view->image()->height, SIZE.height);

    ASSERT_FALSE(v.view->render(v.now));
    ASSERT_EQ(v.faults.renders, 1U);

    v.view->act(Action::NextStyle, v.now);
    ASSERT_TRUE(v.view->redraw().image);
    ASSERT_TRUE(v.draw());
    ASSERT_EQ(v.faults.renders, 2U);

    // With no room for an image there is none, and nothing renders.
    v.view->resize({ .width = 0, .height = 48 });
    ASSERT_FALSE(v.view->drawable());
    ASSERT_TRUE(v.draw());
    ASSERT_TRUE(v.view->image() == nullptr);
    ASSERT_EQ(v.faults.renders, 2U);
}

// The front end's own note comes after the backend's and before the scene's.
TEST(scene_view, start_messages_keep_their_order)
{
    Viewer v({ HOUSE });
    v.loaded.lost.emplace_back("first");
    v.loaded.fallback = "no device";
    v.loaded.import_notes.note("a warning");
    v.loaded.import_notes.note("another");
    v.view->announce("the front end's", v.now);
    const std::vector<std::string> expected = { "GPU device lost; continuing on a new device", "CPU backend: no device",
                                                "the front end's", "a warning (+1 more)" };
    ASSERT_TRUE(v.messages() == expected);
}

TEST(scene_view, one_file_has_no_next)
{
    Viewer v({ HOUSE });
    v.view->act(Action::NextFile, v.now);
    ASSERT_TRUE(v.message() == "There is no other file");
    ASSERT_TRUE(v.view->redraw().hud);
    ASSERT_FALSE(v.state->hud(std::nullopt).loading.has_value());
}

TEST(scene_view, next_file_replaces_the_scene)
{
    Viewer v({ HOUSE, DOME });
    ASSERT_TRUE(v.draw());
    ASSERT_TRUE(v.view->title() == "z_up.stl");
    v.view->act(Action::NextFile, v.now);
    ASSERT_TRUE(v.state->hud(std::nullopt).loading.value_or("").starts_with("Loading bump_dome.obj"));
    // The load is read again after its poll time, without input.
    ASSERT_TRUE(v.view->deadline().has_value());
    // The old picture stays until the new scene is there.
    ASSERT_TRUE(v.view->image() != nullptr);
    ASSERT_FALSE(v.view->take_events().opened);

    v.finish_load();
    ASSERT_TRUE(v.view->take_events().opened);
    ASSERT_FALSE(v.view->take_events().opened);
    ASSERT_TRUE(v.view->title() == "bump_dome.obj");
    ASSERT_TRUE(v.view->image() == nullptr);
    ASSERT_TRUE(v.draw());
}

// Steps count from the file asked for last, and a step back to the file on screen drops the load.
TEST(scene_view, steps_queue_behind_a_load)
{
    Viewer v({ HOUSE, DOME, PLAYED });
    v.view->act(Action::NextFile, v.now);
    v.view->act(Action::NextFile, v.now);
    ASSERT_TRUE(v.state->hud(std::nullopt).loading == "Loading played.gltf");
    v.finish_load();
    ASSERT_TRUE(v.view->title() == "played.gltf");
    ASSERT_TRUE(v.view->take_events().opened);

    v.view->act(Action::NextFile, v.now);
    v.view->act(Action::PreviousFile, v.now);
    v.finish_load();
    ASSERT_TRUE(v.view->title() == "played.gltf");
    ASSERT_FALSE(v.view->take_events().opened);
}

TEST(scene_view, a_failed_load_keeps_the_picture)
{
    Viewer v({ HOUSE, MISSING });
    ASSERT_TRUE(v.draw());
    const render::Image *shown = v.view->image();
    v.view->act(Action::NextFile, v.now);
    v.finish_load();
    ASSERT_TRUE(v.message().starts_with(std::string(MISSING) + ": "));
    ASSERT_TRUE(v.view->image() == shown);
    ASSERT_TRUE(v.view->title() == "z_up.stl");
    ASSERT_FALSE(v.view->take_events().opened);
}

// A camera only the first file has falls back to the automatic one, and the note says why.
TEST(scene_view, options_the_next_file_lacks_fall_back)
{
    viewer::Settings settings = cpu_settings();
    settings.camera = uint32_t{ 0 };
    Viewer v({ PLAYED, HOUSE }, settings);
    v.view->act(Action::NextFile, v.now);
    v.finish_load();
    ASSERT_TRUE(v.view->title() == "z_up.stl");
    const std::vector<std::string> notes = v.messages();
    ASSERT_EQ(notes.size(), size_t{ 1 });
    ASSERT_TRUE(notes[0].starts_with("--camera"));
}

// The second loss leaves the CPU, so no device is made here. The keys held before it are let go.
TEST(scene_view, recovers_from_a_lost_device)
{
    Viewer v({ HOUSE }, cpu_settings(), 1);
    ASSERT_TRUE(v.draw());
    v.view->act(Action::ToggleFirstPerson, v.now);
    v.state->hold(Action::MoveForward, true);
    ASSERT_TRUE(v.view->animating());
    v.faults.lose_render = true;
    v.view->act(Action::NextStyle, v.now);
    bool lost = false;
    try
    {
        static_cast<void>(v.view->render(v.now));
    }
    catch (const render::DeviceLost &)
    {
        lost = true;
        v.view->recover(v.now);
    }
    ASSERT_TRUE(lost);
    ASSERT_FALSE(v.view->drawable());
    ASSERT_TRUE(v.view->image() == nullptr);
    ASSERT_TRUE(v.view->redraw().blank);
    ASSERT_TRUE(v.view->take_events().released);
    ASSERT_TRUE(v.message() == "GPU device lost; reloading on the CPU");

    // Without a backend there is nothing to save, and a render only clears the picture.
    v.view->act(Action::Screenshot, v.now);
    ASSERT_TRUE(v.message() == "Screenshot: no scene on screen");
    ASSERT_TRUE(v.draw());

    v.finish_load();
    ASSERT_TRUE(v.view->take_events().opened);
    ASSERT_TRUE(v.view->drawable());
    ASSERT_FALSE(v.view->animating());
    const std::vector<std::string> expected = { "Reloaded z_up.stl", "CPU backend: the GPU device was lost twice" };
    ASSERT_TRUE(v.messages() == expected);
    ASSERT_TRUE(v.draw());
    ASSERT_TRUE(v.view->image() != nullptr);
}

// The terminal still shows its picture, and a double click looks up the surface in it.
TEST(scene_view, a_screenshot_leaves_the_picture_on_screen)
{
    const std::string path = tmp_path("rasterminal_scene_view.png");
    std::filesystem::remove(path);
    viewer::Settings settings = cpu_settings();
    settings.screenshot_file = path;
    settings.screenshot_size = viewer::PixelSize{ .width = 32, .height = 16 };
    Viewer v({ HOUSE }, settings);
    ASSERT_TRUE(v.draw());
    v.view->act(Action::Screenshot, v.now);
    ASSERT_TRUE(v.message().starts_with("Saved rasterminal_scene_view.png in "));
    ASSERT_TRUE(std::filesystem::file_size(path) > 0);
    ASSERT_TRUE(v.view->redraw().hud);
    ASSERT_FALSE(v.view->redraw().image);
    ASSERT_TRUE(v.view->image() != nullptr);
    ASSERT_EQ(v.view->image()->width, SIZE.width);
    ASSERT_FALSE(v.view->render(v.now));
    v.view->act(Action::SetPivot, v.now, {});
    ASSERT_FALSE(v.message() == "No surface under the cursor");
    std::filesystem::remove(path);
}

// Its lines and points keep their share of the picture, and the view keeps the shape of the full size,
// which the draft's whole pixels miss.
TEST(scene_view, a_draft_shows_the_same_view)
{
    viewer::Settings settings = cpu_settings();
    settings.line_width = 4.0;
    settings.point_size = 8.0;
    Viewer v({ HOUSE }, settings);
    ASSERT_TRUE(v.draw());
    const frame::View full = v.faults.view;
    ASSERT_EQ(v.faults.line_width, 4.0f);
    const app::SceneView::Draft draft{ .size = { .width = 17, .height = 12 }, .supersample = 1 };
    ASSERT_TRUE(v.view->render(v.now, draft, false));
    ASSERT_EQ(v.view->image()->width, 17u);
    ASSERT_EQ(v.faults.view.projection.m[0][0], full.projection.m[0][0]);
    ASSERT_EQ(v.faults.view.projection.m[1][1], full.projection.m[1][1]);
    ASSERT_EQ(v.faults.line_width, 1.0f);
    ASSERT_EQ(v.faults.point_size, 2.0f);
}

// Samples that stay pixels: the image is larger, and the picture in it is the same.
TEST(scene_view, kept_samples_make_a_larger_image)
{
    viewer::Settings settings = cpu_settings();
    settings.line_width = 1.0;
    settings.point_size = 3.0;
    settings.supersample = 2;
    app::Sampling sampling = Viewer::SAMPLING;
    sampling.most_kept = 2;
    sampling.point_scale = 2.0F;
    Viewer v({ HOUSE }, settings, 0, sampling);
    ASSERT_TRUE(v.draw());
    ASSERT_EQ(v.view->image()->width, 2 * SIZE.width);
    ASSERT_EQ(v.view->image()->height, 2 * SIZE.height);
    ASSERT_EQ(v.faults.view.supersample, 1u);
    ASSERT_EQ(v.faults.line_width, 2.0F);
    ASSERT_EQ(v.faults.point_size, 12.0F);
    ASSERT_EQ(v.view->samples().factor, 2u);
    v.view->act(Action::SetPivot, v.now, {});
    ASSERT_FALSE(v.message() == "No surface under the cursor");
    v.view->act(Action::SetPivot, v.now, { .x = -0.66, .y = -0.49 });
    ASSERT_TRUE(v.message() == "No surface under the cursor");

    // Another number of samples is another size of image, which no pipeline has to be compiled for.
    const app::SceneView::Draft draft{ .size = SIZE, .supersample = 1 };
    v.view->act(Action::NextStyle, v.now);
    v.faults.compiling = true;
    ASSERT_TRUE(v.view->samples().any_factor);
    ASSERT_TRUE(v.view->render(v.now, draft, false));
    ASSERT_EQ(v.view->image()->width, SIZE.width);
    ASSERT_EQ(v.faults.line_width, 1.0F);
    ASSERT_EQ(v.faults.point_size, 6.0F);
}

TEST(scene_view, a_draft_finds_the_surface_under_the_cursor)
{
    Viewer v({ HOUSE });
    ASSERT_TRUE(v.view->render(v.now, app::SceneView::Draft{ .size = { .width = 16, .height = 12 } }, false));
    v.view->act(Action::SetPivot, v.now, {});
    ASSERT_FALSE(v.message() == "No surface under the cursor");
    v.view->act(Action::SetPivot, v.now, { .x = -0.66, .y = -0.49 });
    ASSERT_TRUE(v.message() == "No surface under the cursor");
}

// Nothing asked for its other factors while the last look was on screen.
TEST(scene_view, a_new_look_is_first_drawn_with_the_factor_it_was_compiled_for)
{
    viewer::Settings settings = cpu_settings();
    settings.supersample = 2;
    Viewer v({ HOUSE }, settings);
    ASSERT_TRUE(v.draw());
    const app::SceneView::Draft draft{ .size = SIZE, .supersample = 1 };
    ASSERT_TRUE(v.view->render(v.now, draft, false));
    ASSERT_EQ(v.faults.view.supersample, 1u);
    v.view->act(Action::NextStyle, v.now);
    ASSERT_TRUE(v.view->render(v.now, draft, false));
    ASSERT_EQ(v.faults.view.supersample, 2u);
    ASSERT_TRUE(v.view->render(v.now, draft, false));
    ASSERT_EQ(v.faults.view.supersample, 1u);
}

// A slow computer can lower the factor before the animation changes what is drawn.
TEST(scene_view, what_an_animation_turns_into_is_compiled_for_every_factor)
{
    Viewer still({ HOUSE });
    ASSERT_TRUE(still.draw());
    Viewer played({ PLAYED });
    ASSERT_TRUE(played.draw());
    ASSERT_TRUE(still.faults.asked.size() > 1u);
    ASSERT_EQ(played.faults.asked.size(), still.faults.asked.size());
    for (const auto &[factor, frames] : played.faults.asked)
    {
        ASSERT_TRUE(frames > still.faults.asked[factor]);
    }
}

// A look is no longer awaited once the backend has it, before any frame shows it.
TEST(scene_view, a_ready_look_is_not_awaited)
{
    Viewer v({ HOUSE });
    ASSERT_TRUE(v.draw());
    v.faults.compiling = true;
    v.view->act(Action::NextStyle, v.now);
    ASSERT_FALSE(v.draw());
    ASSERT_TRUE(v.view->awaiting());
    v.faults.compiling = false;
    ASSERT_FALSE(v.view->awaiting());
    v.view->update(v.now);
    ASSERT_TRUE(v.view->redraw().refresh);
    ASSERT_TRUE(v.view->render(v.now));
}

TEST(scene_view, waits_only_for_what_has_a_time)
{
    Viewer v({ HOUSE });
    ASSERT_TRUE(v.draw());
    ASSERT_FALSE(v.view->deadline().has_value());
    ASSERT_FALSE(v.view->animating());

    v.view->act(Action::NextFile, v.now);
    ASSERT_TRUE(v.view->deadline() == v.now + viewer::MESSAGE_TIME);
    v.now += viewer::MESSAGE_TIME;
    v.view->redraw() = {};
    v.view->update(v.now);
    ASSERT_TRUE(v.view->redraw().hud);
    ASSERT_FALSE(v.view->deadline().has_value());

    // The front end paces the frames, so an animation sets no deadline of its own.
    v.view->act(Action::ToggleSpin, v.now);
    ASSERT_TRUE(v.view->animating());
    ASSERT_FALSE(v.view->deadline().has_value());
}

// The value of a frame rate that no longer changes still has to reach the bar once.
TEST(scene_view, a_shown_frame_rate_sets_a_deadline)
{
    viewer::Settings settings = cpu_settings();
    settings.show_fps = true;
    Viewer v({ HOUSE }, settings);
    ASSERT_TRUE(v.draw());
    const auto due = v.view->deadline();
    ASSERT_TRUE(due.has_value());
    v.view->update(*due);
    ASSERT_TRUE(v.view->redraw().hud);
    ASSERT_FALSE(v.view->deadline().has_value());
}

// The model turns under the camera, so a camera framed for the old axis could miss it.
TEST(scene_view, a_new_up_axis_frames_the_scene_again)
{
    Viewer v({ HOUSE });
    v.view->act(Action::CycleUp, v.now);
    viewer::Settings turned = cpu_settings();
    turned.up = v.state->frame_input().up;
    const Viewer launched({ HOUSE }, turned);
    ASSERT_TRUE(v.state->frame_input().camera == launched.state->frame_input().camera);
}

TEST(scene_view, watches_the_file_on_screen)
{
    const std::filesystem::path first = tmp_path("rasterminal_watch_a.stl");
    const std::filesystem::path second = tmp_path("rasterminal_watch_b.stl");
    for (const std::filesystem::path &path : { first, second })
    {
        std::filesystem::copy_file(HOUSE, path, std::filesystem::copy_options::overwrite_existing);
    }
    // Past what a coarse file clock could take for the same time.
    const auto touch = [](const std::filesystem::path &path)
    { std::filesystem::last_write_time(path, std::filesystem::last_write_time(path) + std::chrono::seconds(5)); };

    viewer::Settings settings = cpu_settings();
    settings.watch = true;
    Viewer v({ first.string(), second.string() }, settings);
    v.view->act(Action::NextFile, v.now);
    v.finish_load();

    touch(first);
    v.now += viewer::FileWatch::INTERVAL;
    v.view->update(v.now);
    ASSERT_FALSE(v.state->hud(std::nullopt).loading.has_value());

    touch(second);
    v.now += viewer::FileWatch::INTERVAL;
    ASSERT_TRUE(v.view->deadline().value_or(v.now + viewer::FileWatch::INTERVAL) <= v.now);
    v.view->update(v.now);
    v.finish_load();
    ASSERT_TRUE(v.message() == "Reloaded rasterminal_watch_b.stl");
    std::filesystem::remove(first);
    std::filesystem::remove(second);
}

// The lost backend took the scene with it, so a load that ends without one has to bring it back.
TEST(scene_view, a_load_dropped_after_a_loss_loads_the_old_file_again)
{
    Viewer v({ HOUSE, DOME }, cpu_settings(), 1);
    ASSERT_TRUE(v.draw());
    v.view->act(Action::NextFile, v.now);
    v.view->recover(v.now);
    ASSERT_FALSE(v.view->drawable());
    v.view->act(Action::PreviousFile, v.now);
    // The dropped load leaves the bar before its thread ends.
    const Clock::time_point give_up = Clock::now() + std::chrono::seconds(60);
    while (!v.view->drawable() && Clock::now() < give_up)
    {
        v.now += std::chrono::milliseconds(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        v.view->update(v.now);
    }
    ASSERT_TRUE(v.view->drawable());
    ASSERT_TRUE(v.view->title() == "z_up.stl");
}

// A driver message comes from a thread that cannot wake the loop, often during a render.
TEST(scene_view, gpu_messages_reach_the_bar)
{
    Viewer v({ HOUSE });
    ASSERT_TRUE(v.draw());
    app::gpu_messages().add("a driver note of this test");
    const std::optional<Clock::time_point> due = v.view->deadline();
    ASSERT_TRUE(due.has_value() && *due <= Clock::now());
    v.view->update(v.now);
    ASSERT_TRUE(v.message().find("a driver note of this test") != std::string::npos);
    ASSERT_TRUE(v.view->redraw().hud);
}
