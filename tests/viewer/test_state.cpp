#include "tests/math_helpers.h"
#include "tests/test.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/math/camera.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using Clock = viewer::State::Clock;

    viewer::State launched(const viewer::Settings &settings = {})
    {
        return { settings, frame::FrameInput{}, viewer::LaunchCamera{}, {}, viewer::KITTY_BACKGROUND };
    }

    // One animation per entry of `ends`, each keyed from 0 to its end in seconds.
    scene::Scene animated_scene(const std::vector<double> &ends)
    {
        scene::Scene scene;
        for (size_t i = 0; i < ends.size(); ++i)
        {
            scene::Animation animation;
            animation.name = "clip" + std::to_string(i);
            scene::AnimationSampler sampler;
            sampler.times = { 0.0, ends[i] };
            sampler.values = { 0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F };
            sampler.components = 3;
            animation.samplers.push_back(std::move(sampler));
            scene.animations.push_back(std::move(animation));
        }
        return scene;
    }

    viewer::Settings playing()
    {
        viewer::Settings settings;
        settings.play = true;
        return settings;
    }

    viewer::State animated(const std::vector<double> &ends, const viewer::Settings &settings = {})
    {
        frame::FrameInput input;
        input.animation = ends.empty() ? scene::NONE : 0;
        input.time = settings.animation_time.value_or(0.0);
        return { settings, input, viewer::LaunchCamera{}, animated_scene(ends), viewer::KITTY_BACKGROUND };
    }

    viewer::HudAnimation animation_of(const viewer::State &state)
    {
        const std::optional<viewer::HudAnimation> animation = state.hud(std::nullopt).animation;
        if (!animation)
        {
            ASSERT_FAIL("the HUD shows no animation");
        }
        return animation.value_or(viewer::HudAnimation{});
    }

    std::string message_text(const viewer::State &state)
    {
        const std::optional<viewer::HudMessage> message = state.hud(std::nullopt).message;
        return message ? message->text : std::string("(none)");
    }

    constexpr double DEGREE = std::numbers::pi / 180.0;

    // A unit sphere at the origin seen from above and to the right, not framed.
    viewer::LaunchCamera framed_camera()
    {
        viewer::LaunchCamera camera;
        camera.yfov = 40.0 * DEGREE;
        camera.ymag = 1.5;
        camera.scene_radius = 1.0;
        camera.orbit.distance = 4.0;
        camera.orbit.yaw = 0.3;
        camera.orbit.pitch = -0.3;
        return camera;
    }

    // A 16:9 viewport.
    viewer::State camera_state(const viewer::LaunchCamera &camera, const viewer::Settings &settings = {})
    {
        viewer::State state(settings, frame::FrameInput{}, camera, {}, viewer::KITTY_BACKGROUND);
        state.set_output_size(160, 90);
        return state;
    }

    const frame::FreeCamera &camera_of(const viewer::State &state)
    {
        return state.frame_input().camera;
    }

    dvec3 forward(const frame::FreeCamera &camera)
    {
        return rotate(camera.orientation, { 0.0, 0.0, -1.0 });
    }

    dvec3 up(const frame::FreeCamera &camera)
    {
        return rotate(camera.orientation, { 0.0, 1.0, 0.0 });
    }

    struct Screen
    {
        double x = 0.0;
        double y = 0.0;
    };

    // Where `point` lands relative to the viewport center, in viewport heights with +y down.
    Screen project(const frame::FreeCamera &camera, const dvec3 &point)
    {
        const dvec3 v = rotate(conjugate(camera.orientation), point - camera.position);
        if (camera.projection == scene::Projection::Orthographic)
        {
            return { v.x / (2.0 * camera.ymag), -v.y / (2.0 * camera.ymag) };
        }
        const double scale = 2.0 * std::tan(camera.yfov / 2.0) * -v.z;
        return { v.x / scale, -v.y / scale };
    }

    Screen project(const viewer::State &state, const dvec3 &point)
    {
        return project(camera_of(state), point);
    }

    void assert_screen_near(const Screen &a, const Screen &b, double eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
    }

    void assert_vec_near(const dvec3 &a, const dvec3 &b, double eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    // The angle that turns `from` into `to` about +Y, both projected onto the ground plane.
    double yaw_between(const dvec3 &from, const dvec3 &to)
    {
        return std::remainder(std::atan2(to.x, to.z) - std::atan2(from.x, from.z), 2.0 * std::numbers::pi);
    }

    // The point halfway from the pivot to the eye: on the scene's near side.
    dvec3 near_side(const viewer::State &state, const dvec3 &pivot)
    {
        return (pivot + camera_of(state).position) * 0.5;
    }

    bool identical(const frame::FreeCamera &a, const frame::FreeCamera &b)
    {
        return a.position.x == b.position.x && a.position.y == b.position.y && a.position.z == b.position.z &&
               a.orientation.x == b.orientation.x && a.orientation.y == b.orientation.y &&
               a.orientation.z == b.orientation.z && a.orientation.w == b.orientation.w &&
               a.projection == b.projection && a.yfov == b.yfov && a.ymag == b.ymag && a.znear == b.znear;
    }
} // namespace

TEST(viewer_state, starts_from_the_hud_options)
{
    viewer::Settings settings;
    settings.hud = false;
    settings.show_fps = true;
    const viewer::State state = launched(settings);
    ASSERT_FALSE(state.hud_visible());
    ASSERT_TRUE(state.fps_shown());
    ASSERT_FALSE(state.help_open());
}

TEST(viewer_state, the_help_hint_needs_input)
{
    viewer::State state = launched();
    ASSERT_EQ(state.hud(std::nullopt).help_key, std::string("?"));
    state.set_hint_keys("F1", "p");
    ASSERT_EQ(state.hud(std::nullopt).help_key, std::string("F1"));
    ASSERT_EQ(state.hud(std::nullopt).play_key, std::string("p"));
    viewer::Settings settings;
    settings.input = false;
    ASSERT_TRUE(launched(settings).hud(std::nullopt).help_key.empty());
    ASSERT_TRUE(launched(settings).hud(std::nullopt).play_key.empty());
}

// Hiding the HUD changes the image area, so the image renders again at the new size.
TEST(viewer_state, toggle_hud_changes_the_viewport)
{
    viewer::State state = launched();
    const viewer::Changes hidden = state.apply(viewer::Action::ToggleHud, Clock::now());
    ASSERT_FALSE(state.hud_visible());
    ASSERT_TRUE(hidden.viewport);
    ASSERT_TRUE(hidden.render);
    state.apply(viewer::Action::ToggleHud, Clock::now());
    ASSERT_TRUE(state.hud_visible());
}

// The fps field lives in the bar, so toggling it redraws the bar and nothing else.
TEST(viewer_state, toggle_fps_redraws_only_the_hud)
{
    viewer::State state = launched();
    const viewer::Changes changes = state.apply(viewer::Action::ToggleFps, Clock::now());
    ASSERT_TRUE(state.fps_shown());
    ASSERT_TRUE(changes.hud);
    ASSERT_FALSE(changes.render);
    ASSERT_EQ(state.hud(12.0, 40).fps.value_or(-1.0), 12.0);
    ASSERT_EQ(state.hud(12.0, 40).motion_quality.value_or(-1), 40);
    state.apply(viewer::Action::ToggleFps, Clock::now());
    ASSERT_FALSE(state.hud(12.0, 40).fps.has_value());
    ASSERT_FALSE(state.hud(12.0, 40).motion_quality.has_value());
}

TEST(viewer_state, help_opens_and_closes)
{
    viewer::State state = launched();
    ASSERT_TRUE(state.apply(viewer::Action::Help, Clock::now()).help);
    ASSERT_TRUE(state.help_open());
    ASSERT_TRUE(state.apply(viewer::Action::Help, Clock::now()).help);
    ASSERT_FALSE(state.help_open());
    state.apply(viewer::Action::Help, Clock::now());
    ASSERT_TRUE(state.close_help().help);
    ASSERT_FALSE(state.help_open());
    ASSERT_FALSE(state.close_help().help);
}

// The help screen covers the image, so toggles wait until it closes; quitting still works.
TEST(viewer_state, help_blocks_other_actions_but_quit)
{
    viewer::State state = launched();
    state.apply(viewer::Action::Help, Clock::now());
    const viewer::Changes hud = state.apply(viewer::Action::ToggleHud, Clock::now());
    ASSERT_TRUE(state.hud_visible());
    ASSERT_FALSE(hud.render || hud.hud || hud.viewport);
    state.apply(viewer::Action::NextStyle, Clock::now());
    ASSERT_EQ(state.frame_input().look.style, frame::Style::Pbr);
    ASSERT_TRUE(state.apply(viewer::Action::Quit, Clock::now()).quit);
}

// V walks the variants, then the file's default, and wraps.
TEST(viewer_state, variants_cycle_through_the_default)
{
    scene::Scene scene;
    scene.variants = { "red", "blue" };
    viewer::State state(
        viewer::Settings{}, frame::FrameInput{}, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND
    );
    ASSERT_EQ(state.hud(std::nullopt).variant.value_or("(none)"), std::string("default"));
    ASSERT_TRUE(state.apply(viewer::Action::NextVariant, Clock::now()).render);
    ASSERT_EQ(state.frame_input().variant, 0U);
    ASSERT_EQ(state.hud(std::nullopt).variant.value_or("(none)"), std::string("red"));
    state.apply(viewer::Action::NextVariant, Clock::now());
    state.apply(viewer::Action::NextVariant, Clock::now());
    ASSERT_EQ(state.frame_input().variant, scene::NONE);
    state.apply(viewer::Action::PreviousVariant, Clock::now());
    ASSERT_EQ(state.frame_input().variant, 1U);

    viewer::State none = launched();
    const viewer::Changes changes = none.apply(viewer::Action::NextVariant, Clock::now());
    ASSERT_TRUE(changes.hud);
    ASSERT_FALSE(changes.render);
    ASSERT_EQ(message_text(none), std::string("This file has no material variants"));
    ASSERT_FALSE(none.hud(std::nullopt).variant.has_value());
}

// The file and screenshot keys are requests the app carries out.
TEST(viewer_state, file_keys_ask_the_app)
{
    viewer::State state = launched();
    ASSERT_EQ(state.apply(viewer::Action::NextFile, Clock::now()).file_step, 1);
    ASSERT_EQ(state.apply(viewer::Action::PreviousFile, Clock::now()).file_step, -1);
    ASSERT_TRUE(state.apply(viewer::Action::Reload, Clock::now()).reload);
    ASSERT_TRUE(state.apply(viewer::Action::Screenshot, Clock::now()).screenshot);
}

// A reload keeps the view and the choices the new scene still has; another file starts from its
// own launch camera and input.
TEST(viewer_state, replace_scene_keeps_the_view_only_on_reload)
{
    scene::Scene scene = animated_scene({ 1.0, 2.0 });
    scene.variants = { "red", "blue" };
    scene.cameras.emplace_back();
    viewer::State state(viewer::Settings{}, frame::FrameInput{}, framed_camera(), scene, viewer::KITTY_BACKGROUND);
    state.apply(viewer::Action::OrbitLeft, Clock::now());
    state.apply(viewer::Action::NextAnimation, Clock::now());
    state.apply(viewer::Action::NextVariant, Clock::now());
    state.apply(viewer::Action::NextVariant, Clock::now());
    state.apply(viewer::Action::CycleUp, Clock::now());
    const dvec3 eye = camera_of(state).position;
    const uint32_t animation = state.frame_input().animation;

    viewer::LaunchCamera relaunched = framed_camera();
    relaunched.orbit.pivot = { 0.0, 3.0, 0.0 };
    frame::FrameInput input;
    input.animation = scene::NONE;
    input.variant = scene::NONE;
    input.look.environment = 2;
    // Two compiled copies of one computation can round apart where the build fuses multiplies and adds.
    constexpr double rounding = 1e-12;
    state.replace_scene(scene, relaunched, input, true);
    assert_vec_near(camera_of(state).position, eye, rounding);
    ASSERT_EQ(state.frame_input().animation, animation);
    ASSERT_EQ(state.frame_input().variant, 1U);
    ASSERT_TRUE(state.frame_input().up == scene::Axis::PosZ);
    ASSERT_EQ(state.frame_input().look.environment, 2U);

    // The reloaded file lost its second variant.
    scene.variants = { "red" };
    state.replace_scene(scene, relaunched, input, true);
    ASSERT_EQ(state.frame_input().variant, scene::NONE);

    input.look.environment = 0;
    state.replace_scene(animated_scene({}), relaunched, input, false);
    ASSERT_EQ(state.frame_input().look.environment, 0U);
    ASSERT_EQ(state.frame_input().animation, scene::NONE);
    ASSERT_TRUE(state.frame_input().up == scene::Axis::PosY);
    ASSERT_FALSE(state.hud(std::nullopt).variant.has_value());
    assert_vec_near(camera_of(state).position, viewer::free_camera(relaunched).position, rounding);
}

// Every action does something, so none does nothing silently.
// The camera starts away from every standard view and framing, the drag and wheel actions get
// motion and the pivot action a surface, and the scene has an animation and a camera, so each
// action has something to change; reset follows an orbit and the movement keys work in
// first-person mode.
TEST(viewer_state, every_action_is_wired)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.orbit.pivot = { 0.5, 0.0, 0.0 };
    scene::Scene scene = animated_scene({ 2.0 });
    scene.cameras.emplace_back();
    scene.variants = { "red" };
    for (const viewer::ActionInfo &info : viewer::ACTIONS)
    {
        viewer::State state(viewer::Settings{}, frame::FrameInput{}, camera, scene, viewer::KITTY_BACKGROUND);
        if (info.action == viewer::Action::Reset)
        {
            state.apply(viewer::Action::OrbitLeft, Clock::now());
        }
        if (info.section == viewer::Section::FirstPerson)
        {
            state.apply(viewer::Action::ToggleFirstPerson, Clock::now());
        }
        const viewer::Pointer pointer{
            .dx = 0.1, .dy = 0.1, .x = 0.2, .y = 0.1, .steps = 1, .surface = dvec3{ 0.2, 0.3, 0.1 }
        };
        const viewer::Changes changes = state.apply(info.action, Clock::now(), pointer);
        const bool request = changes.file_step != 0 || changes.reload || changes.screenshot;
        if (!(changes.quit || changes.help || changes.render || request || state.fps_shown() || state.continuous()))
        {
            ASSERT_FAIL(std::string(info.name) + " does nothing");
        }
    }
}

TEST(viewer_state, messages_expire_in_order)
{
    viewer::State state = launched();
    const Clock::time_point start = Clock::now();
    ASSERT_FALSE(state.message_deadline().has_value());
    state.queue_message({ "first", viewer::MessageKind::Warning }, start);
    state.queue_message({ "second", viewer::MessageKind::Info }, start);
    ASSERT_EQ(message_text(state), std::string("first"));
    ASSERT_TRUE(state.message_deadline() == start + viewer::MESSAGE_TIME);

    ASSERT_FALSE(state.expire_messages(start + viewer::MESSAGE_TIME - std::chrono::milliseconds(1)));
    const Clock::time_point second_shown = start + viewer::MESSAGE_TIME;
    ASSERT_TRUE(state.expire_messages(second_shown));
    ASSERT_EQ(message_text(state), std::string("second"));
    // The next message gets its full time from when it shows.
    ASSERT_TRUE(state.message_deadline() == second_shown + viewer::MESSAGE_TIME);

    ASSERT_TRUE(state.expire_messages(second_shown + viewer::MESSAGE_TIME));
    ASSERT_EQ(message_text(state), std::string("(none)"));
    ASSERT_FALSE(state.message_deadline().has_value());
    ASSERT_FALSE(state.expire_messages(second_shown + 2 * viewer::MESSAGE_TIME));
}

TEST(viewer_state, a_dropped_message_gives_the_next_one_its_full_time)
{
    viewer::State state = launched();
    const Clock::time_point start = Clock::now();
    for (const char *text : { "first", "second", "third" })
    {
        state.queue_message({ text, viewer::MessageKind::Info }, start);
    }
    const Clock::time_point later = start + viewer::MESSAGE_TIME / 2;
    state.drop_message("absent", later);
    state.drop_message("second", later);
    ASSERT_EQ(message_text(state), std::string("first"));
    ASSERT_TRUE(state.message_deadline() == start + viewer::MESSAGE_TIME);
    state.drop_message("first", later);
    ASSERT_EQ(message_text(state), std::string("third"));
    ASSERT_TRUE(state.message_deadline() == later + viewer::MESSAGE_TIME);
    state.drop_message("third", later);
    ASSERT_FALSE(state.message_deadline().has_value());
}

// A key's message replaces whatever is shown, so repeated keys do not build a queue.
TEST(viewer_state, an_action_message_replaces_the_queue)
{
    viewer::State state = launched();
    const Clock::time_point start = Clock::now();
    state.queue_message({ "first", viewer::MessageKind::Warning }, start);
    state.queue_message({ "second", viewer::MessageKind::Warning }, start);
    const Clock::time_point later = start + std::chrono::seconds(1);
    state.apply(viewer::Action::NextVariant, later);
    ASSERT_EQ(message_text(state), std::string("This file has no material variants"));
    ASSERT_TRUE(state.message_deadline() == later + viewer::MESSAGE_TIME);
    ASSERT_TRUE(state.expire_messages(later + viewer::MESSAGE_TIME));
    ASSERT_EQ(message_text(state), std::string("(none)"));
}

TEST(viewer_state, fills_the_frame_input)
{
    frame::FrameInput input;
    input.headlight = true;
    input.look.edges = true;
    viewer::LaunchCamera camera;
    camera.projection = scene::Projection::Orthographic;
    viewer::State state(viewer::Settings{}, input, camera, {}, viewer::KITTY_BACKGROUND);
    state.set_output_size(320, 180);
    ASSERT_EQ(state.frame_input().output_width, 320U);
    ASSERT_EQ(state.frame_input().output_height, 180U);
    ASSERT_TRUE(state.frame_input().look.edges);
    const viewer::HudState hud = state.hud(std::nullopt);
    ASSERT_TRUE(hud.headlight);
    ASSERT_TRUE(hud.look.edges);
    ASSERT_TRUE(hud.orthographic);
    ASSERT_FALSE(state.continuous());
}

TEST(viewer_state, shadows_ground_ao_and_headlight_keys_toggle_the_frame_input)
{
    viewer::State state = launched();
    const Clock::time_point now = Clock::now();
    ASSERT_TRUE(state.apply(viewer::Action::ToggleShadows, now).render);
    ASSERT_TRUE(state.frame_input().look.shadows);
    ASSERT_TRUE(state.apply(viewer::Action::ToggleGround, now).render);
    ASSERT_TRUE(state.frame_input().look.ground);
    ASSERT_TRUE(state.apply(viewer::Action::ToggleAo, now).render);
    ASSERT_TRUE(state.frame_input().look.ao);
    ASSERT_TRUE(state.apply(viewer::Action::ToggleHeadlight, now).render);
    ASSERT_TRUE(state.frame_input().headlight);
    ASSERT_FALSE(state.hud(std::nullopt).headlight_automatic);
    state.apply(viewer::Action::ToggleShadows, now);
    state.apply(viewer::Action::ToggleGround, now);
    state.apply(viewer::Action::ToggleAo, now);
    state.apply(viewer::Action::ToggleHeadlight, now);
    ASSERT_FALSE(
        state.frame_input().look.shadows || state.frame_input().look.ground || state.frame_input().look.ao ||
        state.frame_input().headlight
    );
    ASSERT_EQ(message_text(state), std::string("(none)"));
}

// M walks PBR, Solid, Unlit, Wireframe and I none, base color, normals, UV checker, each wrapping
// and walking back with Shift; K walks culled, shown, highlighted and wraps.
TEST(viewer_state, look_keys_cycle_and_toggle_the_frame_input)
{
    viewer::State state = launched();
    const Clock::time_point now = Clock::now();
    const auto look = [&] { return state.frame_input().look; };
    for (const frame::Style style :
         { frame::Style::Solid, frame::Style::Unlit, frame::Style::Wireframe, frame::Style::Pbr })
    {
        ASSERT_TRUE(state.apply(viewer::Action::NextStyle, now).render);
        ASSERT_EQ(look().style, style);
    }
    state.apply(viewer::Action::PreviousStyle, now);
    ASSERT_EQ(look().style, frame::Style::Wireframe);
    for (const frame::Inspect view :
         { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker, frame::Inspect::None })
    {
        ASSERT_TRUE(state.apply(viewer::Action::NextInspection, now).render);
        ASSERT_EQ(look().inspect, view);
    }
    state.apply(viewer::Action::PreviousInspection, now);
    ASSERT_EQ(look().inspect, frame::Inspect::UvChecker);
    for (const frame::BackFaces mode :
         { frame::BackFaces::Shown, frame::BackFaces::Highlighted, frame::BackFaces::Culled })
    {
        ASSERT_TRUE(state.apply(viewer::Action::CycleBackFaces, now).render);
        ASSERT_EQ(look().back_faces, mode);
    }
    ASSERT_TRUE(state.apply(viewer::Action::ToggleEdges, now).render);
    ASSERT_TRUE(state.apply(viewer::Action::ToggleFlatShading, now).render);
    ASSERT_TRUE(state.apply(viewer::Action::ToggleTextures, now).render);
    ASSERT_TRUE(look().edges && look().flat_shading && !look().textures);
    ASSERT_EQ(message_text(state), std::string("(none)"));
}

// B walks gradient, color, environment and wraps, Shift+B walks back, and each mode takes its own
// colors: the presenter's defaults, or --background-color for both.
TEST(viewer_state, b_cycles_the_background)
{
    constexpr viewer::BackgroundDefaults defaults = {
        .color = { 10, 20, 30 }, .gradient = { viewer::Rgb{ 40, 50, 60 }, viewer::Rgb{ 70, 80, 90 } }
    };
    frame::FrameInput input;
    input.look.background_colors = viewer::background_colors({}, frame::Background::Gradient, defaults);
    viewer::State state(viewer::Settings{}, input, viewer::LaunchCamera{}, {}, defaults);
    const Clock::time_point now = Clock::now();
    const auto expect_mode = [&](frame::Background mode, const char *name)
    {
        ASSERT_EQ(state.frame_input().look.background, mode);
        ASSERT_EQ(message_text(state), std::string("Background: ") + name);
        const std::array<vec3, 2> colors = viewer::background_colors({}, mode, defaults);
        for (size_t i = 0; i < colors.size(); ++i)
        {
            const vec3 &got = state.frame_input().look.background_colors.at(i);
            ASSERT_TRUE(got.x == colors.at(i).x && got.y == colors.at(i).y && got.z == colors.at(i).z);
        }
    };
    ASSERT_TRUE(state.apply(viewer::Action::NextBackground, now).render);
    expect_mode(frame::Background::Color, "color");
    ASSERT_TRUE(state.apply(viewer::Action::NextBackground, now).render);
    expect_mode(frame::Background::Environment, "environment");
    ASSERT_TRUE(state.apply(viewer::Action::NextBackground, now).render);
    expect_mode(frame::Background::Gradient, "gradient");
    ASSERT_TRUE(state.apply(viewer::Action::PreviousBackground, now).render);
    expect_mode(frame::Background::Environment, "environment");
    ASSERT_TRUE(state.apply(viewer::Action::PreviousBackground, now).render);
    expect_mode(frame::Background::Color, "color");
    ASSERT_TRUE(state.apply(viewer::Action::PreviousBackground, now).render);
    expect_mode(frame::Background::Gradient, "gradient");

    // A transparent background still changes the mode, and the bar says so.
    viewer::Settings chosen;
    chosen.background_color = viewer::BackgroundColor{ .top = { 1, 2, 3 }, .bottom = {} };
    input.look.transparent_background = true;
    viewer::State transparent(chosen, input, viewer::LaunchCamera{}, {}, defaults);
    transparent.apply(viewer::Action::NextBackground, now);
    ASSERT_EQ(transparent.frame_input().look.background, frame::Background::Color);
    ASSERT_EQ(message_text(transparent), std::string("Background: color (output transparent)"));
    for (const vec3 &got : transparent.frame_input().look.background_colors)
    {
        ASSERT_NEAR(got.x, 1.0 / 255.0, 1e-7);
        ASSERT_NEAR(got.y, 2.0 / 255.0, 1e-7);
        ASSERT_NEAR(got.z, 3.0 / 255.0, 1e-7);
    }
}

// launch_input turned the headlight on without --headlight; L turns it off like any other time,
// and on again it is the user's.
TEST(viewer_state, the_automatic_headlight_shows_until_l_turns_it_off)
{
    frame::FrameInput input;
    input.headlight = true;
    viewer::State state(viewer::Settings{}, input, viewer::LaunchCamera{}, {}, viewer::KITTY_BACKGROUND);
    viewer::HudState hud = state.hud(std::nullopt);
    ASSERT_TRUE(hud.headlight && hud.headlight_automatic);
    state.apply(viewer::Action::ToggleHeadlight, Clock::now());
    hud = state.hud(std::nullopt);
    ASSERT_FALSE(hud.headlight || hud.headlight_automatic);
    state.apply(viewer::Action::ToggleHeadlight, Clock::now());
    hud = state.hud(std::nullopt);
    ASSERT_TRUE(hud.headlight);
    ASSERT_FALSE(hud.headlight_automatic);

    viewer::Settings asked;
    asked.headlight = true;
    const viewer::State chosen(asked, input, viewer::LaunchCamera{}, {}, viewer::KITTY_BACKGROUND);
    ASSERT_FALSE(chosen.hud(std::nullopt).headlight_automatic);
}

// A reload can add or remove the lights that decide the automatic headlight, but keeps the user's.
TEST(viewer_state, a_reload_decides_the_automatic_headlight_again)
{
    frame::FrameInput lit;
    frame::FrameInput dark;
    dark.headlight = true;
    viewer::State state(viewer::Settings{}, lit, viewer::LaunchCamera{}, {}, viewer::KITTY_BACKGROUND);
    state.replace_scene({}, viewer::LaunchCamera{}, dark, true);
    ASSERT_TRUE(state.frame_input().headlight);
    ASSERT_TRUE(state.hud(std::nullopt).headlight_automatic);
    state.replace_scene({}, viewer::LaunchCamera{}, lit, true);
    ASSERT_FALSE(state.frame_input().headlight);

    state.apply(viewer::Action::ToggleHeadlight, Clock::now());
    state.replace_scene({}, viewer::LaunchCamera{}, lit, true);
    ASSERT_TRUE(state.frame_input().headlight);
    ASSERT_FALSE(state.hud(std::nullopt).headlight_automatic);
    state.replace_scene({}, viewer::LaunchCamera{}, lit, false);
    ASSERT_FALSE(state.frame_input().headlight);
}

// Arrows turn the scene the way the arrow points, 15 degrees a press.
TEST(viewer_state, arrows_orbit_like_a_drag)
{
    const dvec3 pivot{};
    viewer::State state = camera_state(framed_camera());
    const auto turned = [&](viewer::Action action, bool horizontal, double sign)
    {
        const frame::FreeCamera before = camera_of(state);
        const dvec3 side_point = near_side(state, pivot);
        const Screen side_before = project(state, side_point);
        ASSERT_TRUE(state.apply(action, Clock::now()).render);
        const Screen after = project(state, side_point);
        if (horizontal)
        {
            ASSERT_TRUE((after.x - side_before.x) * sign > 0.0);
            ASSERT_NEAR(std::fabs(yaw_between(forward(before), forward(camera_of(state)))), 15.0 * DEGREE, 1e-12);
        }
        else
        {
            ASSERT_TRUE((after.y - side_before.y) * sign > 0.0);
            const double pitch_change = std::asin(-forward(camera_of(state)).y) - std::asin(-forward(before).y);
            ASSERT_NEAR(std::fabs(pitch_change), 15.0 * DEGREE, 1e-12);
        }
        // The pivot stays in the middle.
        assert_screen_near(project(state, pivot), {}, 1e-12);
    };
    turned(viewer::Action::OrbitRight, true, 1.0);
    turned(viewer::Action::OrbitLeft, true, -1.0);
    turned(viewer::Action::OrbitDown, false, 1.0);
    turned(viewer::Action::OrbitUp, false, -1.0);
}

// An arrow held into the pitch clamp stops at straight up, still a valid view, and then
// renders nothing.
TEST(viewer_state, pitch_stops_at_the_clamp)
{
    viewer::State state = camera_state(framed_camera());
    for (int i = 0; i < 12; ++i)
    {
        state.apply(viewer::Action::OrbitUp, Clock::now());
    }
    const frame::FreeCamera &camera = camera_of(state);
    assert_vec_near(forward(camera), { 0.0, 1.0, 0.0 }, 1e-12);
    ASSERT_NEAR(dot(forward(camera), up(camera)), 0.0, 1e-12);
    ASSERT_NEAR(length(up(camera)), 1.0, 1e-12);
    ASSERT_TRUE(
        std::isfinite(camera.position.x) && std::isfinite(camera.position.y) && std::isfinite(camera.position.z)
    );
    assert_screen_near(project(state, {}), {}, 1e-12);
    ASSERT_FALSE(state.apply(viewer::Action::OrbitUp, Clock::now()).render);
    for (int i = 0; i < 12; ++i)
    {
        state.apply(viewer::Action::OrbitDown, Clock::now());
    }
    assert_vec_near(forward(camera_of(state)), { 0.0, -1.0, 0.0 }, 1e-12);
}

// Shift+arrows move the scene a tenth of the viewport height the arrow's way, in both
// projections.
TEST(viewer_state, shift_arrows_pan)
{
    for (const scene::Projection projection : { scene::Projection::Perspective, scene::Projection::Orthographic })
    {
        viewer::LaunchCamera camera = framed_camera();
        camera.projection = projection;
        viewer::State state = camera_state(camera);
        state.apply(viewer::Action::PanRight, Clock::now());
        assert_screen_near(project(state, {}), { 0.1, 0.0 }, 1e-12);
        state.apply(viewer::Action::PanUp, Clock::now());
        assert_screen_near(project(state, {}), { 0.1, -0.1 }, 1e-12);
        state.apply(viewer::Action::PanLeft, Clock::now());
        state.apply(viewer::Action::PanDown, Clock::now());
        assert_screen_near(project(state, {}), {}, 1e-12);
    }
}

// + and - scale the scene about the pivot by 1.25; the near plane follows the distance.
TEST(viewer_state, keys_zoom_at_the_pivot)
{
    for (const scene::Projection projection : { scene::Projection::Perspective, scene::Projection::Orthographic })
    {
        viewer::LaunchCamera camera = framed_camera();
        camera.projection = projection;
        viewer::State state = camera_state(camera);
        // A point in the plane through the pivot facing the camera.
        const frame::FreeCamera &start = camera_of(state);
        const dvec3 side = rotate(start.orientation, { 0.2, 0.1, 0.0 });
        const Screen before = project(state, side);
        state.apply(viewer::Action::ZoomIn, Clock::now());
        const Screen after = project(state, side);
        ASSERT_NEAR(after.x, before.x * 1.25, 1e-12);
        ASSERT_NEAR(after.y, before.y * 1.25, 1e-12);
        assert_screen_near(project(state, {}), {}, 1e-12);
        if (projection == scene::Projection::Perspective)
        {
            ASSERT_NEAR(camera_of(state).znear, orbit_near(length(camera_of(state).position), 1.0), 1e-15);
        }
        state.apply(viewer::Action::ZoomOut, Clock::now());
        assert_screen_near(project(state, side), before, 1e-12);
    }
}

// Left drags turn half a circle over the viewport height and follow the cursor.
TEST(viewer_state, drags_orbit_with_the_cursor)
{
    viewer::State state = camera_state(framed_camera());
    const frame::FreeCamera before = camera_of(state);
    const Screen side_before = project(state, near_side(state, {}));
    state.apply(viewer::Action::DragOrbit, Clock::now(), { .dx = 0.25 });
    ASSERT_TRUE(project(state, (before.position * 0.5)).x > side_before.x);
    state.apply(viewer::Action::DragOrbit, Clock::now(), { .dx = 0.75 });
    ASSERT_NEAR(std::fabs(yaw_between(forward(before), forward(camera_of(state)))), std::numbers::pi, 1e-12);

    viewer::State tipped = camera_state(framed_camera());
    const frame::FreeCamera level = camera_of(tipped);
    const Screen side_level = project(tipped, near_side(tipped, {}));
    tipped.apply(viewer::Action::DragOrbit, Clock::now(), { .dy = 0.25 });
    ASSERT_TRUE(project(tipped, (level.position * 0.5)).y > side_level.y);
    // A quarter of the height tips 45 degrees.
    ASSERT_NEAR(std::asin(-forward(camera_of(tipped)).y) - std::asin(-forward(level).y), 45.0 * DEGREE, 1e-12);
}

// A pan drag keeps the point under the cursor at the pivot's depth exactly under the cursor.
TEST(viewer_state, pan_drags_hold_the_point_under_the_cursor)
{
    for (const scene::Projection projection : { scene::Projection::Perspective, scene::Projection::Orthographic })
    {
        viewer::LaunchCamera camera = framed_camera();
        camera.projection = projection;
        viewer::State state = camera_state(camera);
        const frame::FreeCamera &start = camera_of(state);
        const double height = projection == scene::Projection::Orthographic
                                  ? 2.0 * start.ymag
                                  : 2.0 * length(start.position) * std::tan(start.yfov / 2.0);
        const dvec3 grabbed = rotate(start.orientation, dvec3{ 0.2, 0.1, 0.0 } * height);
        assert_screen_near(project(state, grabbed), { 0.2, -0.1 }, 1e-12);
        state.apply(viewer::Action::DragPan, Clock::now(), { .dx = 0.05, .dy = 0.03 });
        assert_screen_near(project(state, grabbed), { 0.25, -0.07 }, 1e-12);
    }
}

// The wheel zooms 1.1 a step about the point under the cursor on the pivot's plane; past the
// image (the HUD row) it takes the nearest point of the image.
TEST(viewer_state, wheel_zooms_toward_the_cursor)
{
    for (const scene::Projection projection : { scene::Projection::Perspective, scene::Projection::Orthographic })
    {
        viewer::LaunchCamera camera = framed_camera();
        camera.projection = projection;
        viewer::State state = camera_state(camera);
        const frame::FreeCamera start = camera_of(state);
        const double height = projection == scene::Projection::Orthographic
                                  ? 2.0 * start.ymag
                                  : 2.0 * length(start.position) * std::tan(start.yfov / 2.0);
        const dvec3 under = rotate(start.orientation, dvec3{ 0.3, -0.2, 0.0 } * height);
        const dvec3 other = rotate(start.orientation, dvec3{ -0.1, 0.1, 0.0 } * height);
        ASSERT_TRUE(state.apply(viewer::Action::WheelZoom, Clock::now(), { .x = 0.3, .y = 0.2, .steps = 2 }).render);
        assert_screen_near(project(state, under), { 0.3, 0.2 }, 1e-12);
        const Screen moved = project(state, other);
        ASSERT_NEAR(moved.x, 0.3 + ((-0.1 - 0.3) * 1.21), 1e-12);
        ASSERT_NEAR(moved.y, 0.2 + ((-0.1 - 0.2) * 1.21), 1e-12);

        viewer::State hud = camera_state(camera);
        const dvec3 bottom = rotate(start.orientation, dvec3{ 0.0, -0.5, 0.0 } * height);
        hud.apply(viewer::Action::WheelZoom, Clock::now(), { .x = 0.0, .y = 0.53, .steps = -1 });
        assert_screen_near(project(hud, bottom), { 0.0, 0.5 }, 1e-12);
    }
}

// The horizontal wheel turns about the up axis as a left drag to the right does, 5 degrees a step.
TEST(viewer_state, horizontal_wheel_turns)
{
    viewer::State state = camera_state(framed_camera());
    const frame::FreeCamera before = camera_of(state);
    const Screen side_before = project(state, near_side(state, {}));
    state.apply(viewer::Action::WheelTurn, Clock::now(), { .steps = 1 });
    ASSERT_TRUE(project(state, before.position * 0.5).x > side_before.x);
    ASSERT_NEAR(std::fabs(yaw_between(forward(before), forward(camera_of(state)))), 5.0 * DEGREE, 1e-12);
}

// 1, 3 and 7 look from the front, right and top, 9 from the other side; the pivot and the
// distance stay.
TEST(viewer_state, standard_views)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.orbit.pivot = { 0.2, 0.1, 0.0 };
    viewer::State state = camera_state(camera);
    const double distance = length(camera_of(state).position - camera.orbit.pivot);
    const auto view = [&](viewer::Action action, const dvec3 &look)
    {
        state.apply(action, Clock::now());
        assert_vec_near(forward(camera_of(state)), look, 1e-12);
        assert_screen_near(project(state, camera.orbit.pivot), {}, 1e-12);
        ASSERT_NEAR(length(camera_of(state).position - camera.orbit.pivot), distance, 1e-12);
    };
    view(viewer::Action::ViewFront, { 0.0, 0.0, -1.0 });
    // Nothing changed, so nothing renders.
    ASSERT_FALSE(state.apply(viewer::Action::ViewFront, Clock::now()).render);
    view(viewer::Action::ViewOpposite, { 0.0, 0.0, 1.0 });
    view(viewer::Action::ViewRight, { -1.0, 0.0, 0.0 });
    view(viewer::Action::ViewOpposite, { 1.0, 0.0, 0.0 });
    view(viewer::Action::ViewTop, { 0.0, -1.0, 0.0 });
    view(viewer::Action::ViewOpposite, { 0.0, 1.0, 0.0 });
}

// 5 keeps the pivot's apparent size both ways, and the HUD tag follows.
TEST(viewer_state, projection_toggle_keeps_the_size_at_the_pivot)
{
    viewer::State state = camera_state(framed_camera());
    const dvec3 side = rotate(camera_of(state).orientation, { 0.3, 0.2, 0.0 });
    const Screen before = project(state, side);
    ASSERT_FALSE(state.hud(std::nullopt).orthographic);
    state.apply(viewer::Action::ToggleProjection, Clock::now());
    ASSERT_TRUE(camera_of(state).projection == scene::Projection::Orthographic);
    ASSERT_TRUE(state.hud(std::nullopt).orthographic);
    assert_screen_near(project(state, side), before, 1e-12);
    state.apply(viewer::Action::ZoomIn, Clock::now());
    const Screen zoomed = project(state, side);
    state.apply(viewer::Action::ToggleProjection, Clock::now());
    ASSERT_TRUE(camera_of(state).projection == scene::Projection::Perspective);
    ASSERT_FALSE(state.hud(std::nullopt).orthographic);
    assert_screen_near(project(state, side), zoomed, 1e-12);
}

// The orthographic eye backs off until the scene's sphere lies past the near plane, however far
// in the view zooms.
TEST(viewer_state, orthographic_near_plane_keeps_the_scene)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.projection = scene::Projection::Orthographic;
    camera.orbit.distance = 0.5;
    viewer::State state = camera_state(camera);
    for (int i = 0; i < 20; ++i)
    {
        state.apply(viewer::Action::ZoomIn, Clock::now());
    }
    const frame::FreeCamera &c = camera_of(state);
    const double depth_of_center = dot(dvec3{} - c.position, forward(c));
    ASSERT_TRUE(depth_of_center - 1.0 > c.znear);
}

// F frames the bounding sphere at the current aspect, keeping the orientation. The sphere's
// silhouette touches the top and bottom of the viewport at 16:9 and its left and right at 9:16.
TEST(viewer_state, frame_fits_the_sphere)
{
    for (const bool wide : { true, false })
    {
        for (const scene::Projection projection : { scene::Projection::Perspective, scene::Projection::Orthographic })
        {
            viewer::LaunchCamera camera = framed_camera();
            camera.projection = projection;
            camera.scene_center = { 1.0, 2.0, 3.0 };
            camera.scene_radius = 2.0;
            viewer::State state = camera_state(camera);
            state.set_output_size(wide ? 160 : 90, wide ? 90 : 160);
            const dvec3 look = forward(camera_of(state));
            state.apply(viewer::Action::Frame, Clock::now());
            assert_vec_near(forward(camera_of(state)), look, 1e-12);
            assert_screen_near(project(state, camera.scene_center), {}, 1e-12);
            const frame::FreeCamera &c = camera_of(state);
            double widest = 0.0;
            double tallest = 0.0;
            for (int i = 0; i < 64; ++i)
            {
                const double a = i * (2.0 * std::numbers::pi / 64.0);
                const dvec3 rim = rotate(c.orientation, { std::cos(a), std::sin(a), 0.0 });
                // Perspective sees the sphere's outline nearer the eye than the center's plane.
                dvec3 point = camera.scene_center + (rim * camera.scene_radius);
                if (projection == scene::Projection::Perspective)
                {
                    const double d = length(c.position - camera.scene_center);
                    const double r = camera.scene_radius;
                    point = camera.scene_center + (rim * (r * std::sqrt(1.0 - ((r * r) / (d * d))))) -
                            (forward(c) * ((r * r) / d));
                }
                const Screen s = project(c, point);
                widest = std::max(widest, std::fabs(s.x));
                tallest = std::max(tallest, std::fabs(s.y));
            }
            // In viewport heights, so half the width is 8/9 at 16:9 and 9/32 at 9:16.
            if (wide)
            {
                ASSERT_NEAR(tallest, 0.5, 1e-3);
                ASSERT_TRUE(widest <= 8.0 / 9.0);
            }
            else
            {
                ASSERT_NEAR(widest, 9.0 / 32.0, 1e-3);
                ASSERT_TRUE(tallest < 0.5);
            }
        }
    }
}

// R restores the launch camera exactly, after the projection, pivot and view all changed.
TEST(viewer_state, reset_restores_the_launch_camera)
{
    viewer::State state = camera_state(framed_camera());
    const frame::FreeCamera launch = camera_of(state);
    state.apply(viewer::Action::ToggleProjection, Clock::now());
    state.apply(viewer::Action::DragPan, Clock::now(), { .dx = 0.1, .dy = 0.2 });
    state.apply(viewer::Action::WheelZoom, Clock::now(), { .x = 0.1, .steps = 3 });
    state.apply(viewer::Action::ViewTop, Clock::now());
    state.apply(viewer::Action::Frame, Clock::now());
    ASSERT_TRUE(state.apply(viewer::Action::Reset, Clock::now()).render);
    ASSERT_TRUE(identical(camera_of(state), launch));
    ASSERT_FALSE(state.apply(viewer::Action::Reset, Clock::now()).render);
}

namespace
{
    using namespace std::chrono_literals;

    viewer::Settings spinning(viewer::SpinDirection direction = viewer::SpinDirection::Left)
    {
        viewer::Settings settings;
        settings.spin = true;
        settings.spin_speed = 45.0;
        settings.spin_direction = direction;
        return settings;
    }

    double turned_since(const frame::FreeCamera &before, const viewer::State &state)
    {
        return yaw_between(forward(before), forward(camera_of(state)));
    }
} // namespace

// One second at 45 degrees a second turns 45 degrees; left moves the near side left.
TEST(viewer_state, spin_turns_by_frame_time)
{
    for (const viewer::SpinDirection direction : { viewer::SpinDirection::Left, viewer::SpinDirection::Right })
    {
        viewer::State state = camera_state(framed_camera(), spinning(direction));
        ASSERT_TRUE(state.continuous());
        const frame::FreeCamera before = camera_of(state);
        const Screen side_before = project(state, near_side(state, {}));
        const Clock::time_point start{};
        state.start_frame(start);
        state.start_frame(start + 1s);
        ASSERT_NEAR(std::fabs(turned_since(before, state)), 45.0 * DEGREE, 1e-12);
        const double moved = project(state, before.position * 0.5).x - side_before.x;
        ASSERT_TRUE(direction == viewer::SpinDirection::Left ? moved < 0.0 : moved > 0.0);
    }
}

// Time with help open, suspended, or with spin off adds no angle.
TEST(viewer_state, spin_skips_paused_time)
{
    viewer::State state = camera_state(framed_camera(), spinning());
    const frame::FreeCamera before = camera_of(state);
    Clock::time_point t{};
    state.start_frame(t);
    state.apply(viewer::Action::Help, t);
    state.start_frame(t += 5s);
    state.apply(viewer::Action::Help, t);
    state.start_frame(t += 5s);
    state.pause_clock();
    state.start_frame(t += 5s);
    state.apply(viewer::Action::ToggleSpin, t);
    ASSERT_FALSE(state.continuous());
    state.start_frame(t += 5s);
    state.apply(viewer::Action::ToggleSpin, t);
    state.start_frame(t += 5s);
    ASSERT_NEAR(turned_since(before, state), 0.0, 1e-12);
    // Camera input keeps the spin going.
    state.apply(viewer::Action::PanRight, t);
    state.start_frame(t += 1s);
    ASSERT_NEAR(turned_since(before, state), 45.0 * DEGREE, 1e-12);
    ASSERT_TRUE(state.continuous());
}

// A spin at speed 0 holds the view, so it asks for no frames.
TEST(viewer_state, spin_at_speed_zero_is_not_continuous)
{
    viewer::Settings settings = spinning();
    settings.spin_speed = 0.0;
    const viewer::State state = camera_state(framed_camera(), settings);
    ASSERT_FALSE(state.continuous());
    ASSERT_TRUE(camera_state(framed_camera(), spinning()).continuous());
}

// An hour of 30 fps frames keeps the angle the clock says.
TEST(viewer_state, spin_stays_accurate)
{
    viewer::State state = camera_state(framed_camera(), spinning());
    const frame::FreeCamera before = camera_of(state);
    Clock::time_point t{};
    const auto frame_time = std::chrono::duration_cast<Clock::duration>(1s) / 30;
    for (int i = 0; i <= (30 * 3600) + 7; ++i)
    {
        state.start_frame(t);
        t += frame_time;
    }
    const double seconds = std::chrono::duration<double>((t - frame_time) - Clock::time_point{}).count();
    const double expected = std::remainder(seconds * 45.0 * DEGREE, 2.0 * std::numbers::pi);
    ASSERT_NEAR(std::remainder(turned_since(before, state) - expected, 2.0 * std::numbers::pi), 0.0, 1e-9);
}

namespace
{
    // A scene camera looking at the unit sphere from off its center line, rolled a little.
    viewer::ScenePose scene_pose(scene::Projection projection = scene::Projection::Perspective)
    {
        const dvec3 eye{ 3.0, 1.5, 4.0 };
        const dvec3 back = normalize(eye - dvec3{ 0.3, -0.2, 0.1 });
        const dvec3 screen_up = normalize(cross(back, cross(dvec3{ 0.1, 1.0, 0.0 }, back)));
        // An animated lens differs from the file's.
        return { eye, back, screen_up, projection, 0.7, 1.9 };
    }

    scene::Camera scene_camera(scene::Projection projection)
    {
        scene::Camera camera;
        camera.name = "Overview";
        camera.projection = projection;
        camera.yfov = 0.6;
        camera.ymag = 1.7;
        return camera;
    }

    scene::Scene with_cameras(std::vector<scene::Camera> cameras)
    {
        scene::Scene scene;
        scene.cameras = std::move(cameras);
        return scene;
    }

    viewer::State scene_camera_state(scene::Projection projection)
    {
        viewer::LaunchCamera camera = framed_camera();
        camera.scene_camera = 0;
        viewer::State state(
            viewer::Settings{}, frame::FrameInput{}, camera, with_cameras({ scene_camera(projection) }),
            viewer::KITTY_BACKGROUND
        );
        state.set_output_size(160, 90);
        state.set_scene_pose(scene_pose(projection));
        return state;
    }
} // namespace

// The first camera action starts a free orbit at the scene camera's pose, so the image does not
// jump, and the HUD drops the camera's name; R brings the scene camera back.
TEST(viewer_state, camera_input_leaves_a_scene_camera_in_place)
{
    for (const scene::Projection projection : { scene::Projection::Perspective, scene::Projection::Orthographic })
    {
        viewer::State state = scene_camera_state(projection);
        ASSERT_EQ(state.frame_input().scene_camera, 0U);
        ASSERT_EQ(state.hud(std::nullopt).scene_camera.value_or("(none)"), std::string("Overview"));
        ASSERT_TRUE(state.apply(viewer::Action::DragPan, Clock::now(), {}).render);
        ASSERT_EQ(state.frame_input().scene_camera, scene::NONE);
        ASSERT_FALSE(state.hud(std::nullopt).scene_camera.has_value());

        const viewer::ScenePose pose = scene_pose();
        const frame::FreeCamera &c = camera_of(state);
        ASSERT_TRUE(c.projection == projection);
        assert_vec_near(forward(c), -pose.back, 1e-9);
        assert_vec_near(up(c), pose.up, 1e-9);
        if (projection == scene::Projection::Perspective)
        {
            assert_vec_near(c.position, pose.eye, 1e-9 * length(pose.eye));
            ASSERT_NEAR(c.yfov, 0.7, 1e-15);
        }
        else
        {
            // The orthographic eye may back off along the view axis, which shows the same image.
            const dvec3 offset = c.position - pose.eye;
            assert_vec_near(offset - (pose.back * dot(offset, pose.back)), {}, 1e-9 * length(pose.eye));
            ASSERT_NEAR(c.ymag, 1.9, 1e-15);
        }
        // The pivot is where the view axis passes the sphere's center.
        const double depth = dot(-pose.eye, -pose.back);
        const dvec3 pivot = pose.eye - (pose.back * depth);
        assert_screen_near(project(state, pivot), {}, 1e-9);

        ASSERT_TRUE(state.apply(viewer::Action::Reset, Clock::now()).render);
        ASSERT_EQ(state.frame_input().scene_camera, 0U);
    }
}

// The action applies after the switch, as it would to a free orbit at the scene camera's pose.
TEST(viewer_state, camera_input_then_applies_to_the_free_orbit)
{
    viewer::State state = scene_camera_state(scene::Projection::Perspective);
    state.apply(viewer::Action::OrbitRight, Clock::now());

    const viewer::ScenePose pose = scene_pose();
    viewer::LaunchCamera free_orbit = framed_camera();
    const double depth = dot(-pose.eye, -pose.back);
    free_orbit.orbit = exact_camera(pose.eye, pose.eye - (pose.back * depth), pose.up);
    free_orbit.yfov = 0.7;
    viewer::State expected = camera_state(free_orbit);
    expected.apply(viewer::Action::OrbitRight, Clock::now());
    assert_vec_near(camera_of(state).position, camera_of(expected).position, 1e-9 * length(pose.eye));
    assert_vec_near(forward(camera_of(state)), forward(camera_of(expected)), 1e-9);
    assert_vec_near(up(camera_of(state)), up(camera_of(expected)), 1e-9);
}

// C shows each scene camera for a frame and the spin goes on from its pose. The app passes the
// pose after the frame.
TEST(viewer_state, scene_cameras_cycle_while_spinning)
{
    viewer::Settings settings;
    settings.spin = true;
    viewer::State state(
        settings, frame::FrameInput{}, framed_camera(),
        with_cameras({ scene_camera(scene::Projection::Perspective), scene_camera(scene::Projection::Perspective) }),
        viewer::KITTY_BACKGROUND
    );
    state.set_output_size(160, 90);
    Clock::time_point now{};
    state.start_frame(now);
    const auto next_frame = [&]
    {
        now += std::chrono::milliseconds(1);
        state.start_frame(now);
        return state.frame_input().scene_camera;
    };
    const auto pose_at = [](double x)
    { return viewer::ScenePose{ { x, 0.0, 5.0 }, { 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0 } }; };

    for (const uint32_t camera : { 0U, 1U })
    {
        state.apply(viewer::Action::NextCamera, now);
        ASSERT_EQ(next_frame(), camera);
        const double x = camera == 0 ? 20.0 : -20.0;
        state.set_scene_pose(pose_at(x));
        ASSERT_EQ(next_frame(), scene::NONE);
        ASSERT_NEAR(camera_of(state).position.x, x, 0.1);
    }
    // The free camera is on screen already, so C passes over it.
    state.apply(viewer::Action::NextCamera, now);
    ASSERT_EQ(next_frame(), 0U);
}

// A spin at speed 0 turns nothing, so it takes no scene camera away.
TEST(viewer_state, a_still_spin_keeps_the_scene_camera)
{
    viewer::Settings settings;
    settings.spin = true;
    settings.spin_speed = 0.0;
    viewer::LaunchCamera camera = framed_camera();
    camera.scene_camera = 0;
    viewer::State state(
        settings, frame::FrameInput{}, camera, with_cameras({ scene_camera(scene::Projection::Perspective) }),
        viewer::KITTY_BACKGROUND
    );
    state.set_scene_pose(scene_pose());
    state.start_frame(Clock::time_point{});
    state.start_frame(Clock::time_point{ std::chrono::seconds(1) });
    ASSERT_EQ(state.frame_input().scene_camera, 0U);
}

// The camera R returns to has another pose than the one on screen.
TEST(viewer_state, reset_while_spinning_waits_for_the_launch_camera)
{
    viewer::Settings settings;
    settings.spin = true;
    viewer::LaunchCamera camera = framed_camera();
    camera.scene_camera = 0;
    viewer::State state(
        settings, frame::FrameInput{}, camera,
        with_cameras({ scene_camera(scene::Projection::Perspective), scene_camera(scene::Projection::Perspective) }),
        viewer::KITTY_BACKGROUND
    );
    const Clock::time_point start{};
    state.apply(viewer::Action::NextCamera, start);
    state.start_frame(start);
    state.set_scene_pose({ { -50.0, 0.0, 5.0 }, { 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0 } });
    state.apply(viewer::Action::Reset, start);
    state.start_frame(start + std::chrono::milliseconds(1));
    ASSERT_EQ(state.frame_input().scene_camera, 0U);
}

// With the sphere's center behind the eye, the pivot goes the sphere's radius ahead.
TEST(viewer_state, scene_camera_facing_away_pivots_at_the_radius)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.scene_camera = 0;
    camera.scene_radius = 2.0;
    viewer::State state(
        viewer::Settings{}, frame::FrameInput{}, camera, with_cameras({ scene_camera(scene::Projection::Perspective) }),
        viewer::KITTY_BACKGROUND
    );
    state.set_output_size(160, 90);
    state.set_scene_pose({ { 0.0, 0.0, 5.0 }, { 0.0, 0.0, -1.0 }, { 0.0, 1.0, 0.0 } });
    state.apply(viewer::Action::ZoomIn, Clock::now());
    // Zooming in by 1.25 toward a pivot 2 ahead moves the eye 0.4.
    assert_vec_near(camera_of(state).position, { 0.0, 0.0, 5.4 }, 1e-12);
}

// Playback advances by the time between frame starts, times the speed, and wraps at the range's
// end; a paused animation stays put.
TEST(viewer_state, playback_follows_the_clock)
{
    viewer::Settings settings = playing();
    settings.animation_speed = 2.0;
    viewer::State state = animated({ 1.5 }, settings);
    ASSERT_TRUE(state.continuous());
    const Clock::time_point start{};
    state.start_frame(start);
    ASSERT_NEAR(state.frame_input().time, 0.0, 1e-12);
    state.start_frame(start + std::chrono::milliseconds(250));
    ASSERT_NEAR(state.frame_input().time, 0.5, 1e-12);
    state.start_frame(start + std::chrono::milliseconds(1000));
    // 2 s of animation time in a 1.5 s range.
    ASSERT_NEAR(state.frame_input().time, 0.5, 1e-12);

    ASSERT_TRUE(state.apply(viewer::Action::TogglePlay, start).render);
    ASSERT_FALSE(state.continuous());
    state.start_frame(start + std::chrono::milliseconds(2000));
    ASSERT_NEAR(state.frame_input().time, 0.5, 1e-12);
    // Playing again starts the count afresh: the paused second does not play.
    state.apply(viewer::Action::TogglePlay, start);
    state.start_frame(start + std::chrono::milliseconds(3000));
    state.start_frame(start + std::chrono::milliseconds(3100));
    ASSERT_NEAR(state.frame_input().time, 0.7, 1e-12);
}

// A negative speed plays backward through the start into the end of the range.
TEST(viewer_state, negative_speed_plays_backward)
{
    viewer::Settings settings = playing();
    settings.animation_speed = -1.0;
    settings.animation_time = 0.25;
    viewer::State state = animated({ 1.0 }, settings);
    const Clock::time_point start{};
    state.start_frame(start);
    state.start_frame(start + std::chrono::milliseconds(500));
    ASSERT_NEAR(state.frame_input().time, 0.75, 1e-12);
    const std::optional<viewer::HudAnimation> hud = state.hud(std::nullopt).animation;
    ASSERT_TRUE(hud.has_value());
    ASSERT_NEAR(hud->speed, -1.0, 0.0);
    ASSERT_NEAR(hud->time, 0.75, 1e-12);
    ASSERT_NEAR(hud->duration, 1.0, 0.0);
}

// Steps move one 1/30 s frame and pause; the speed halves and doubles within its limits and keeps
// its sign.
TEST(viewer_state, steps_and_speed)
{
    viewer::Settings settings = playing();
    settings.animation_speed = -1.0;
    viewer::State state = animated({ 1.0 }, settings);
    ASSERT_TRUE(state.continuous());
    ASSERT_TRUE(state.apply(viewer::Action::StepForward, Clock::now()).render);
    ASSERT_FALSE(state.continuous());
    ASSERT_NEAR(state.frame_input().time, 1.0 / 30.0, 1e-12);
    state.apply(viewer::Action::StepBack, Clock::now());
    state.apply(viewer::Action::StepBack, Clock::now());
    ASSERT_NEAR(state.frame_input().time, 1.0 - (1.0 / 30.0), 1e-12);

    state.apply(viewer::Action::Faster, Clock::now());
    ASSERT_NEAR(animation_of(state).speed, -2.0, 0.0);
    for (int i = 0; i < 20; ++i)
    {
        state.apply(viewer::Action::Slower, Clock::now());
    }
    ASSERT_NEAR(animation_of(state).speed, -1.0 / 64.0, 0.0);
    for (int i = 0; i < 20; ++i)
    {
        state.apply(viewer::Action::Faster, Clock::now());
    }
    ASSERT_NEAR(animation_of(state).speed, -64.0, 0.0);
}

// Speed 0 holds the pose without drawing frames; > starts it at the slowest speed and < keeps it.
TEST(viewer_state, speed_zero_holds_the_pose)
{
    viewer::Settings settings = playing();
    settings.animation_speed = 0.0;
    viewer::State state = animated({ 1.0 }, settings);
    ASSERT_TRUE(animation_of(state).playing);
    ASSERT_FALSE(state.continuous());
    state.apply(viewer::Action::Slower, Clock::now());
    ASSERT_NEAR(animation_of(state).speed, 0.0, 0.0);
    ASSERT_FALSE(state.continuous());
    state.apply(viewer::Action::Faster, Clock::now());
    ASSERT_NEAR(animation_of(state).speed, 1.0 / 64.0, 0.0);
    ASSERT_TRUE(state.continuous());
}

// { and } step through each animation, then all at once, then none, each from its start. Play
// carries between animations; none pauses, so the next one starts paused.
TEST(viewer_state, animations_cycle)
{
    viewer::Settings settings = playing();
    settings.animation_time = 0.5;
    viewer::State state = animated({ 1.0, 2.0, 3.0 }, settings);
    state.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, 1U);
    ASSERT_NEAR(state.frame_input().time, 0.0, 0.0);
    ASSERT_EQ(animation_of(state).name, std::string("clip1"));
    ASSERT_TRUE(state.continuous());

    state.apply(viewer::Action::NextAnimation, Clock::now());
    state.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, frame::ALL_ANIMATIONS);
    ASSERT_TRUE(state.continuous());
    state.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, scene::NONE);
    ASSERT_FALSE(state.continuous());
    ASSERT_FALSE(state.hud(std::nullopt).animation.has_value());
    ASSERT_EQ(state.hud(std::nullopt).unshown_animations.value_or(0), 3U);

    state.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, 0U);
    ASSERT_FALSE(state.continuous());
    state.apply(viewer::Action::PreviousAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, scene::NONE);
    state.apply(viewer::Action::PreviousAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, frame::ALL_ANIMATIONS);
    state.apply(viewer::Action::PreviousAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, 2U);
}

// Animations that move the same property have no all-at-once stop; --animation all still stands
// where none does.
TEST(viewer_state, overlapping_animations_skip_all)
{
    scene::Scene scene = animated_scene({ 1.0, 2.0 });
    scene.nodes.resize(std::max(scene.nodes.size(), size_t{ 1 }));
    for (scene::Animation &animation : scene.animations)
    {
        scene::AnimationChannel channel;
        channel.sampler = 0;
        channel.node = 0;
        animation.channels.push_back(channel);
    }
    frame::FrameInput input;
    input.animation = 1;
    viewer::State state(viewer::Settings{}, input, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND);
    state.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, scene::NONE);
    state.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(state.frame_input().animation, 0U);

    input.animation = frame::ALL_ANIMATIONS;
    viewer::State all(viewer::Settings{}, input, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND);
    all.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(all.frame_input().animation, 0U);
    viewer::State back(viewer::Settings{}, input, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND);
    back.apply(viewer::Action::PreviousAnimation, Clock::now());
    ASSERT_EQ(back.frame_input().animation, 1U);

    // One animation has no all-at-once stop either.
    input.animation = 0;
    viewer::State one(
        viewer::Settings{}, input, viewer::LaunchCamera{}, animated_scene({ 1.0 }), viewer::KITTY_BACKGROUND
    );
    one.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(one.frame_input().animation, scene::NONE);
}

// The file's own pose shows how many animations there are; Space plays the first.
TEST(viewer_state, space_plays_the_first_animation_from_the_file_pose)
{
    viewer::State state(
        viewer::Settings{}, frame::FrameInput{}, viewer::LaunchCamera{}, animated_scene({ 1.0 }),
        viewer::KITTY_BACKGROUND
    );
    ASSERT_FALSE(state.hud(std::nullopt).animation.has_value());
    ASSERT_EQ(state.hud(std::nullopt).unshown_animations.value_or(0), 1U);
    ASSERT_FALSE(state.continuous());
    state.apply(viewer::Action::TogglePlay, Clock::now());
    ASSERT_EQ(state.frame_input().animation, 0U);
    ASSERT_TRUE(state.continuous());
    ASSERT_FALSE(state.hud(std::nullopt).unshown_animations.has_value());
}

// A new file starts playing or not as --play says; a reload keeps playing.
TEST(viewer_state, a_new_file_starts_from_play)
{
    frame::FrameInput input;
    input.animation = 0;
    const scene::Scene scene = animated_scene({ 1.0 });
    viewer::State state(viewer::Settings{}, input, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND);
    state.apply(viewer::Action::TogglePlay, Clock::now());
    ASSERT_TRUE(state.continuous());
    state.replace_scene(scene, viewer::LaunchCamera{}, input, true);
    ASSERT_TRUE(state.continuous());
    state.replace_scene(scene, viewer::LaunchCamera{}, input, false);
    ASSERT_FALSE(state.continuous());

    viewer::State played(playing(), input, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND);
    played.apply(viewer::Action::TogglePlay, Clock::now());
    ASSERT_FALSE(played.continuous());
    played.replace_scene(scene, viewer::LaunchCamera{}, input, false);
    ASSERT_TRUE(played.continuous());

    // However the file's own pose comes about, under --play too, the next animation starts paused.
    frame::FrameInput rest;
    viewer::State none(playing(), rest, viewer::LaunchCamera{}, scene, viewer::KITTY_BACKGROUND);
    none.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_EQ(none.frame_input().animation, 0U);
    ASSERT_FALSE(none.continuous());
    played.replace_scene(scene, viewer::LaunchCamera{}, rest, false);
    played.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_FALSE(played.continuous());
    // A reload that loses the animation shown falls back to the file's own pose.
    played.apply(viewer::Action::TogglePlay, Clock::now());
    ASSERT_TRUE(played.continuous());
    played.replace_scene(animated_scene({}), viewer::LaunchCamera{}, rest, true);
    played.replace_scene(scene, viewer::LaunchCamera{}, rest, true);
    played.apply(viewer::Action::NextAnimation, Clock::now());
    ASSERT_FALSE(played.continuous());
}

// --animation all plays every animation on one clock over their union.
TEST(viewer_state, all_animations_share_a_clock)
{
    frame::FrameInput input;
    input.animation = frame::ALL_ANIMATIONS;
    viewer::State state(
        viewer::Settings{}, input, viewer::LaunchCamera{}, animated_scene({ 1.0, 2.5 }), viewer::KITTY_BACKGROUND
    );
    const std::optional<viewer::HudAnimation> hud = state.hud(std::nullopt).animation;
    ASSERT_TRUE(hud.has_value());
    ASSERT_EQ(hud->name, std::string("all"));
    ASSERT_NEAR(hud->duration, 2.5, 0.0);
}

// Without animations the keys say so instead of rendering.
TEST(viewer_state, animation_keys_without_animations)
{
    viewer::State state = launched();
    for (const viewer::Action action :
         { viewer::Action::TogglePlay, viewer::Action::NextAnimation, viewer::Action::Faster })
    {
        const viewer::Changes changes = state.apply(action, Clock::now());
        ASSERT_FALSE(changes.render);
        ASSERT_TRUE(changes.hud);
        ASSERT_EQ(message_text(state), std::string("This file has no animations"));
    }
    ASSERT_FALSE(state.continuous());
}

// Spin and playback share the frame clock: turning one off while the other runs keeps the count.
TEST(viewer_state, spin_and_playback_share_the_clock)
{
    viewer::Settings settings = playing();
    settings.spin = true;
    viewer::State state = animated({ 10.0 }, settings);
    const Clock::time_point start{};
    state.start_frame(start);
    state.apply(viewer::Action::ToggleSpin, start + std::chrono::milliseconds(100));
    state.start_frame(start + std::chrono::milliseconds(200));
    ASSERT_NEAR(state.frame_input().time, 0.2, 1e-12);
}

// What the app does while the GPU compiles what the animation needs.
TEST(viewer_state, a_held_animation_goes_on_from_its_time)
{
    viewer::Settings settings = playing();
    viewer::State state = animated({ 10.0 }, settings);
    const Clock::time_point start{};
    const auto at = [&](int ms) { state.start_frame(start + std::chrono::milliseconds(ms)); };
    at(0);
    at(100);
    state.hold_animation(true);
    ASSERT_FALSE(state.continuous());
    ASSERT_TRUE(animation_of(state).playing);
    at(600);
    ASSERT_NEAR(state.frame_input().time, 0.1, 1e-12);
    state.hold_animation(false);
    ASSERT_TRUE(state.continuous());
    at(1000);
    at(1050);
    ASSERT_NEAR(state.frame_input().time, 0.15, 1e-12);

    // A step is not held.
    state.hold_animation(true);
    state.apply(viewer::Action::StepForward, start);
    ASSERT_TRUE(state.frame_input().time > 0.15);

    // The loop draws no frame while nothing else moves, and a spin at speed 0 moves nothing.
    for (const bool spin : { false, true })
    {
        settings.spin = spin;
        settings.spin_speed = 0.0;
        viewer::State waiting = animated({ 10.0 }, settings);
        waiting.start_frame(start);
        waiting.hold_animation(true);
        ASSERT_FALSE(waiting.continuous());
        waiting.hold_animation(false);
        waiting.start_frame(start + std::chrono::seconds(2));
        ASSERT_EQ(waiting.frame_input().time, 0.0);
    }
    settings = playing();

    settings.spin = true;
    viewer::State spinning = animated({ 10.0 }, settings);
    spinning.hold_animation(true);
    ASSERT_TRUE(spinning.continuous());
    spinning.start_frame(start);
    const dvec3 before = spinning.frame_input().camera.position;
    spinning.start_frame(start + std::chrono::milliseconds(100));
    ASSERT_EQ(spinning.frame_input().time, 0.0);
    ASSERT_TRUE(length(spinning.frame_input().camera.position - before) > 0.0);
}

// The cursor's ray meets the surface at depth_at's distance: along the ray for perspective,
// along the view axis from the cursor's spot for orthographic.
TEST(viewer_state, surface_point_follows_the_projection)
{
    frame::View view;
    view.inverse_view = mat4::identity();
    view.eye = { 0.0, 0.0, 5.0 };
    const double half = std::tan(20.0 * DEGREE);
    view.projection.m[1][1] = static_cast<float>(1.0 / half);
    const std::optional<dvec3> center = viewer::surface_point(view, 0.0, 0.0, 5.0F);
    ASSERT_TRUE(center.has_value());
    assert_vec_near(center.value_or(dvec3{}), { 0.0, 0.0, 0.0 }, 1e-12);
    // A quarter viewport height right and above the center.
    const std::optional<dvec3> off = viewer::surface_point(view, 0.25, -0.25, 2.0F);
    const dvec3 ray = normalize(dvec3{ 0.5 * half, 0.5 * half, -1.0 });
    assert_vec_near(off.value_or(dvec3{}), view.eye + (ray * 2.0), 1e-6);
    ASSERT_FALSE(viewer::surface_point(view, 0.0, 0.0, std::numeric_limits<float>::infinity()).has_value());

    view.projection_kind = scene::Projection::Orthographic;
    view.projection.m[1][1] = 1.0F / 1.5F;
    const std::optional<dvec3> flat = viewer::surface_point(view, 0.25, 0.0, 3.0F);
    assert_vec_near(flat.value_or(dvec3{}), { 0.75, 0.0, 2.0 }, 1e-6);
}

// The pivot moves to the clicked surface and the camera turns to it from where it stands; with no
// surface the bar says so.
TEST(viewer_state, double_click_moves_the_pivot)
{
    viewer::LaunchCamera camera = framed_camera();
    viewer::State state = camera_state(camera);
    const dvec3 eye = camera_of(state).position;
    const dvec3 target{ 0.4, -0.2, 0.3 };
    viewer::Pointer pointer;
    pointer.surface = target;
    ASSERT_TRUE(state.apply(viewer::Action::SetPivot, Clock::now(), pointer).render);
    assert_vec_near(camera_of(state).position, eye, 1e-9);
    assert_vec_near(forward(camera_of(state)), normalize(target - eye), 1e-9);
    assert_screen_near(project(state, target), {}, 1e-9);

    pointer.surface.reset();
    ASSERT_FALSE(state.apply(viewer::Action::SetPivot, Clock::now(), pointer).render);
    ASSERT_EQ(message_text(state), std::string("No surface under the cursor"));
}

// First-person mode turns around the eye, moves along the view, and zoom keys set the speed.
TEST(viewer_state, first_person_looks_and_moves)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.scene_radius = 2.0;
    viewer::State state = camera_state(camera);
    ASSERT_TRUE(state.apply(viewer::Action::ToggleFirstPerson, Clock::now()).render);
    ASSERT_TRUE(state.first_person());
    ASSERT_NEAR(state.hud(std::nullopt).first_person_speed.value_or(0.0), 1.0, 0.0);
    const dvec3 eye = camera_of(state).position;
    const dvec3 ahead = forward(camera_of(state));

    state.apply(viewer::Action::OrbitLeft, Clock::now());
    assert_vec_near(camera_of(state).position, eye, 1e-9);
    // Looking left turns the view toward the camera's left.
    ASSERT_TRUE(dot(forward(camera_of(state)), cross(ahead, up(camera_of(state)))) < 0.0);
    state.apply(viewer::Action::OrbitRight, Clock::now());
    assert_vec_near(forward(camera_of(state)), ahead, 1e-9);

    // One step without release events: 1/30 s at half the scene's radius per second.
    ASSERT_TRUE(state.apply(viewer::Action::MoveForward, Clock::now()).render);
    assert_vec_near(camera_of(state).position, eye + (ahead * (0.5 * 2.0 / 30.0)), 1e-9);

    const viewer::Changes faster = state.apply(viewer::Action::ZoomIn, Clock::now());
    ASSERT_FALSE(faster.render);
    ASSERT_TRUE(faster.hud);
    ASSERT_NEAR(state.hud(std::nullopt).first_person_speed.value_or(0.0), 1.25, 1e-12);

    ASSERT_TRUE(state.apply(viewer::Action::ToggleFirstPerson, Clock::now()).render);
    ASSERT_FALSE(state.hud(std::nullopt).first_person_speed.has_value());
}

// Held keys move by the time between frames and stop on release; leaving the mode lets go.
TEST(viewer_state, held_keys_walk_with_the_clock)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.first_person = true;
    viewer::State state = camera_state(camera);
    ASSERT_FALSE(state.continuous());
    const dvec3 eye = camera_of(state).position;
    const dvec3 ahead = forward(camera_of(state));
    const Clock::time_point start{};
    state.hold(viewer::Action::MoveForward, true);
    state.hold(viewer::Action::MoveLeft, true);
    state.hold(viewer::Action::MoveLeft, false);
    ASSERT_TRUE(state.continuous());
    state.start_frame(start);
    state.start_frame(start + std::chrono::milliseconds(500));
    assert_vec_near(camera_of(state).position, eye + (ahead * 0.25), 1e-9);
    state.hold(viewer::Action::MoveForward, false);
    ASSERT_FALSE(state.continuous());

    // Leaving first person lets go of the held keys, so coming back does not walk.
    state.hold(viewer::Action::MoveBack, true);
    state.apply(viewer::Action::ToggleFirstPerson, Clock::now());
    state.apply(viewer::Action::ToggleFirstPerson, Clock::now());
    ASSERT_FALSE(state.continuous());
}

// Walking moves the free camera, so it leaves an active scene camera at its pose.
TEST(viewer_state, walking_leaves_the_scene_camera)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.first_person = true;
    viewer::State state(
        viewer::Settings{}, frame::FrameInput{}, camera, with_cameras({ scene::Camera{} }), viewer::KITTY_BACKGROUND
    );
    state.apply(viewer::Action::NextCamera, Clock::now());
    ASSERT_EQ(state.frame_input().scene_camera, 0U);
    state.set_scene_pose(scene_pose());
    state.hold(viewer::Action::MoveForward, true);
    state.start_frame(Clock::time_point{});
    state.start_frame(Clock::time_point{} + std::chrono::milliseconds(100));
    ASSERT_EQ(state.frame_input().scene_camera, scene::NONE);

    state.hold(viewer::Action::MoveForward, false);
    state.apply(viewer::Action::NextCamera, Clock::now());
    ASSERT_EQ(state.frame_input().scene_camera, 0U);
    state.apply(viewer::Action::MoveForward, Clock::now());
    ASSERT_EQ(state.frame_input().scene_camera, scene::NONE);
}

// The keys are still down across a reload, so the walk goes on; another file starts still.
TEST(viewer_state, held_keys_survive_a_reload)
{
    viewer::LaunchCamera camera = framed_camera();
    camera.first_person = true;
    viewer::State state = camera_state(camera);
    state.hold(viewer::Action::MoveForward, true);
    state.replace_scene(scene::Scene{}, camera, frame::FrameInput{}, true);
    ASSERT_TRUE(state.continuous());
    state.replace_scene(scene::Scene{}, camera, frame::FrameInput{}, false);
    ASSERT_FALSE(state.continuous());
}

// C goes through the scene cameras and back to the free camera, which kept its pose.
TEST(viewer_state, cameras_cycle_through_the_free_camera)
{
    scene::Camera first;
    first.name = "first";
    // The second has no name, so the bar gives its index.
    scene::Camera second;
    viewer::State state(
        viewer::Settings{}, frame::FrameInput{}, framed_camera(), with_cameras({ first, second }),
        viewer::KITTY_BACKGROUND
    );
    const dvec3 eye = camera_of(state).position;
    ASSERT_TRUE(state.apply(viewer::Action::NextCamera, Clock::now()).render);
    ASSERT_EQ(state.hud(std::nullopt).scene_camera.value_or("(none)"), std::string("first"));
    state.apply(viewer::Action::NextCamera, Clock::now());
    ASSERT_EQ(state.frame_input().scene_camera, 1U);
    ASSERT_EQ(state.hud(std::nullopt).scene_camera.value_or("(none)"), std::string("#1"));
    state.apply(viewer::Action::NextCamera, Clock::now());
    ASSERT_EQ(state.frame_input().scene_camera, scene::NONE);
    assert_vec_near(camera_of(state).position, eye, 0.0);
    state.apply(viewer::Action::PreviousCamera, Clock::now());
    ASSERT_EQ(state.frame_input().scene_camera, 1U);

    viewer::State none = launched();
    ASSERT_FALSE(none.apply(viewer::Action::NextCamera, Clock::now()).render);
    ASSERT_EQ(message_text(none), std::string("This file has no cameras"));
}

// U switches between +y and +z and asks the app to frame the scene again; the new launch camera
// keeps first-person mode.
TEST(viewer_state, up_axis_cycles_and_reframes)
{
    viewer::State state = launched();
    const viewer::Changes changes = state.apply(viewer::Action::CycleUp, Clock::now());
    ASSERT_TRUE(changes.reframe);
    ASSERT_TRUE(changes.render);
    ASSERT_TRUE(state.frame_input().up == scene::Axis::PosZ);
    ASSERT_EQ(message_text(state), std::string("Up axis: +z"));
    state.apply(viewer::Action::ToggleFirstPerson, Clock::now());
    viewer::LaunchCamera relaunched = framed_camera();
    relaunched.orbit.pivot = { 0.0, 3.0, 0.0 };
    state.relaunch(relaunched);
    ASSERT_TRUE(state.first_person());
    const dvec3 eye = viewer::free_camera(relaunched).position;
    assert_vec_near(camera_of(state).position, eye, 1e-12);
    state.apply(viewer::Action::Reset, Clock::now());
    ASSERT_FALSE(state.first_person());
    assert_vec_near(camera_of(state).position, eye, 1e-12);
    state.apply(viewer::Action::CycleUp, Clock::now());
    ASSERT_TRUE(state.frame_input().up == scene::Axis::PosY);
}
