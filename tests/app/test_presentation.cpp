#include "src/app/terminal/presentation.h"

#include "src/output/adapt/frame_sender.h"
#include "src/output/protocol.h"
#include "src/terminal/capabilities.h"
#include "src/viewer/settings.h"
#include "tests/test.h"

#include <cstdint>
#include <optional>
#include <string>

namespace
{
    std::string limits(const viewer::Settings &settings)
    {
        const auto text = [](std::optional<uint32_t> fps) { return fps ? std::to_string(*fps) : "none"; };
        const app::FrameLimits found = app::frame_limits(settings);
        return text(found.animation) + " " + text(found.drag);
    }

    viewer::Settings with_max(std::optional<uint32_t> fps)
    {
        viewer::Settings settings;
        settings.max_fps = fps;
        settings.max_fps_given = true;
        return settings;
    }
} // namespace

TEST(presentation, a_drag_may_be_faster_than_the_default_limit)
{
    ASSERT_EQ(limits({}), std::string("60 120"));
    ASSERT_EQ(limits(with_max(30)), std::string("30 30"));
    ASSERT_EQ(limits(with_max(60)), std::string("60 60"));
    ASSERT_EQ(limits(with_max(std::nullopt)), std::string("none none"));
}

TEST(presentation, a_target_above_the_limit_raises_it)
{
    viewer::Settings settings;
    settings.target_fps = 24;
    ASSERT_EQ(limits(settings), std::string("60 120"));
    settings.target_fps = 144;
    ASSERT_EQ(limits(settings), std::string("144 144"));
    settings = with_max(30);
    settings.target_fps = 45;
    ASSERT_EQ(limits(settings), std::string("45 45"));
    settings = with_max(std::nullopt);
    settings.target_fps = 45;
    ASSERT_EQ(limits(settings), std::string("none none"));
}

TEST(presentation, the_sender_asks_what_the_terminal_answers)
{
    const viewer::Settings settings;
    terminal::Capabilities caps;
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).question == output::Question::None);
    caps.answers_attributes = true;
    ASSERT_TRUE(
        app::sender_options(settings, output::Protocol::Kitty, caps).question == output::Question::DeviceAttributes
    );
    caps.answers_status = true;
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).question == output::Question::Status);
}

TEST(presentation, the_first_picture_is_small_where_the_link_may_be_slow)
{
    const viewer::Settings settings;
    terminal::Capabilities caps;
    ASSERT_FALSE(app::sender_options(settings, output::Protocol::Kitty, caps).starts_small);
    caps.slow_answer = true;
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).starts_small);
    caps.slow_answer = false;
    caps.over_ssh = true;
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).starts_small);
}

// ssh to this computer and su keep the variables, and the frames still cross no link.
TEST(presentation, shared_memory_is_local)
{
    const viewer::Settings settings;
    terminal::Capabilities caps;
    caps.answers_status = true;
    caps.over_ssh = true;
    ASSERT_FALSE(app::sender_options(settings, output::Protocol::Kitty, caps).local);
    caps.kitty_shared_memory = true;
    const output::FrameSender::Options options = app::sender_options(settings, output::Protocol::Kitty, caps);
    ASSERT_TRUE(options.local);
    ASSERT_FALSE(options.starts_small);
    // The other protocols do not use it.
    ASSERT_FALSE(app::sender_options(settings, output::Protocol::Blocks, caps).local);
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Blocks, caps).starts_small);
}

TEST(presentation, the_sender_follows_the_quality_and_target_options)
{
    viewer::Settings settings;
    output::FrameSender::Options options = app::sender_options(settings, output::Protocol::Kitty, {});
    ASSERT_EQ(options.worst.value_or(0), 3.0);
    ASSERT_EQ(options.best.value_or(0), 100.0);
    ASSERT_FALSE(options.target_fps.has_value());

    settings.motion_quality = viewer::IntegerRange{ .min = 20, .max = 60 };
    settings.target_fps = 24;
    options = app::sender_options(settings, output::Protocol::Kitty, {});
    ASSERT_EQ(options.worst.value_or(0), 20.0);
    ASSERT_EQ(options.best.value_or(0), 60.0);
    ASSERT_EQ(options.target_fps.value_or(0), 24.0);
}
