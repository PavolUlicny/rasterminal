#include "tests/test.h"
#include "src/frame/frame_input.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"

#include <chrono>
#include <optional>
#include <string>

namespace
{
    using Clock = viewer::State::Clock;

    viewer::State launched(const viewer::Settings &settings = {})
    {
        return { settings, frame::FrameInput{} };
    }

    std::string message_text(const viewer::State &state)
    {
        const std::optional<viewer::HudMessage> message = state.hud(std::nullopt).message;
        return message ? message->text : std::string("(none)");
    }

    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got '" + actual + "', expected '" + expected + "'");
        }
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
    ASSERT_EQ(state.hud(12.0).fps.value_or(-1.0), 12.0);
    state.apply(viewer::Action::ToggleFps, Clock::now());
    ASSERT_FALSE(state.hud(12.0).fps.has_value());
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
    expect_text(message_text(state), std::string("(none)"));
    ASSERT_TRUE(state.apply(viewer::Action::Quit, Clock::now()).quit);
}

TEST(viewer_state, unavailable_actions_name_themselves)
{
    viewer::State state = launched();
    const viewer::Changes changes = state.apply(viewer::Action::OrbitLeft, Clock::now());
    ASSERT_TRUE(changes.hud);
    ASSERT_FALSE(changes.render);
    expect_text(message_text(state), std::string("orbit-left is not available yet"));
    const std::optional<viewer::HudMessage> message = state.hud(std::nullopt).message;
    ASSERT_TRUE(message.has_value());
    ASSERT_EQ(message->kind, viewer::MessageKind::Info);
}

// Every action is either wired here or has the task that wires it, so none does nothing silently.
TEST(viewer_state, every_action_is_wired_or_pending)
{
    for (const viewer::ActionInfo &info : viewer::ACTIONS)
    {
        viewer::State state = launched();
        const viewer::Changes changes = state.apply(info.action, Clock::now());
        const bool wired = changes.quit || changes.help || changes.render || state.fps_shown();
        const bool pending = !viewer::pending_task(info.action).empty();
        if (wired == pending)
        {
            ASSERT_FAIL(std::string(info.name) + (wired ? " is wired but listed as pending" : " does nothing"));
        }
        if (pending)
        {
            expect_text(message_text(state), std::string(info.name) + " is not available yet");
        }
    }
    expect_text(std::string(viewer::pending_task(viewer::Action::OrbitLeft)), std::string("3.6"));
    expect_text(std::string(viewer::pending_task(viewer::Action::NextFile)), std::string("6.3"));
}

TEST(viewer_state, messages_expire_in_order)
{
    viewer::State state = launched();
    const Clock::time_point start = Clock::now();
    ASSERT_FALSE(state.message_deadline().has_value());
    state.queue_message({ "first", viewer::MessageKind::Warning }, start);
    state.queue_message({ "second", viewer::MessageKind::Info }, start);
    expect_text(message_text(state), std::string("first"));
    ASSERT_TRUE(state.message_deadline() == start + viewer::MESSAGE_TIME);

    ASSERT_FALSE(state.expire_messages(start + viewer::MESSAGE_TIME - std::chrono::milliseconds(1)));
    const Clock::time_point second_shown = start + viewer::MESSAGE_TIME;
    ASSERT_TRUE(state.expire_messages(second_shown));
    expect_text(message_text(state), std::string("second"));
    // The next message gets its full time from when it shows.
    ASSERT_TRUE(state.message_deadline() == second_shown + viewer::MESSAGE_TIME);

    ASSERT_TRUE(state.expire_messages(second_shown + viewer::MESSAGE_TIME));
    expect_text(message_text(state), std::string("(none)"));
    ASSERT_FALSE(state.message_deadline().has_value());
    ASSERT_FALSE(state.expire_messages(second_shown + 2 * viewer::MESSAGE_TIME));
}

// A key's message replaces whatever is shown, so repeated keys do not build a queue.
TEST(viewer_state, an_action_message_replaces_the_queue)
{
    viewer::State state = launched();
    const Clock::time_point start = Clock::now();
    state.queue_message({ "first", viewer::MessageKind::Warning }, start);
    state.queue_message({ "second", viewer::MessageKind::Warning }, start);
    const Clock::time_point later = start + std::chrono::seconds(1);
    state.apply(viewer::Action::NextStyle, later);
    expect_text(message_text(state), std::string("next-style is not available yet"));
    ASSERT_TRUE(state.message_deadline() == later + viewer::MESSAGE_TIME);
    ASSERT_TRUE(state.expire_messages(later + viewer::MESSAGE_TIME));
    expect_text(message_text(state), std::string("(none)"));
}

TEST(viewer_state, fills_the_frame_input)
{
    frame::FrameInput input;
    input.headlight = true;
    input.look.edges = true;
    input.camera.projection = scene::Projection::Orthographic;
    viewer::State state(viewer::Settings{}, input);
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
