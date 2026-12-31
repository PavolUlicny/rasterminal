#include "src/app/terminal/presentation.h"

#include "src/output/adapt/frame_sender.h"
#include "src/app/common/supersample.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/query.h"
#include "src/terminal/terminals.h"
#include "src/viewer/settings.h"
#include "tests/test.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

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
    ASSERT_EQ(limits({}), std::string("30 120"));
    ASSERT_EQ(limits(with_max(30)), std::string("30 30"));
    ASSERT_EQ(limits(with_max(60)), std::string("60 60"));
    ASSERT_EQ(limits(with_max(std::nullopt)), std::string("none none"));
}

TEST(presentation, a_target_above_the_limit_raises_it)
{
    viewer::Settings settings;
    settings.target_fps = 24;
    ASSERT_EQ(limits(settings), std::string("30 120"));
    settings.target_fps = 144;
    ASSERT_EQ(limits(settings), std::string("144 144"));
    settings = with_max(30);
    settings.target_fps = 45;
    ASSERT_EQ(limits(settings), std::string("45 45"));
    settings = with_max(std::nullopt);
    settings.target_fps = 45;
    ASSERT_EQ(limits(settings), std::string("none none"));
}

// Unset leaves it to what the terminal's font is known to have.
TEST(presentation, the_glyphs_option_goes_to_the_presenter)
{
    viewer::Settings settings;
    ASSERT_FALSE(app::presenter_options(settings, {}).glyphs.has_value());
    settings.glyphs = viewer::Glyphs::Full;
    ASSERT_TRUE(app::presenter_options(settings, {}).glyphs == terminal::BlockGlyphs::Full);
    settings.glyphs = viewer::Glyphs::Reduced;
    ASSERT_TRUE(app::presenter_options(settings, {}).glyphs == terminal::BlockGlyphs::Reduced);
}

TEST(presentation, only_blocks_keep_the_samples)
{
    const auto sampling_of = [](output::Protocol protocol)
    { return app::sampling(protocol, output::make_presenter(protocol, {}, {}, nullptr)->traits()); };
    const app::Sampling blocks = sampling_of(output::Protocol::Blocks);
    ASSERT_EQ(blocks.most_kept, 2u);
    ASSERT_EQ(blocks.point_scale, 2.0F);
    ASSERT_EQ(blocks.budgets.cpu, app::sample_budgets(output::Protocol::Blocks).cpu);
    for (const output::Protocol protocol : { output::Protocol::Sixel, output::Protocol::Kitty })
    {
        ASSERT_EQ(sampling_of(protocol).most_kept, 0u);
        ASSERT_EQ(sampling_of(protocol).point_scale, 1.0F);
    }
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

// Nothing says how late the pictures are, so they come at a rate a slow link takes.
TEST(presentation, a_hidden_link_gets_a_fixed_rate)
{
    viewer::Settings settings;
    terminal::Capabilities caps;
    caps.answers_status = true;
    caps.over_ssh = true;
    caps.hides_link = true;
    const auto sender = [&] { return app::sender_options(settings, output::Protocol::Blocks, caps); };
    ASSERT_TRUE(sender().question == output::Question::None);
    ASSERT_EQ(sender().target_fps.value_or(0), 10.0);
    ASSERT_TRUE(sender().most_per_frame > 0);
    settings.max_fps = std::nullopt;
    ASSERT_EQ(sender().target_fps.value_or(0), 10.0);
    settings.max_fps = 5;
    ASSERT_EQ(sender().target_fps.value_or(0), 5.0);
    settings.target_fps = 30;
    ASSERT_EQ(sender().target_fps.value_or(0), 30.0);
    ASSERT_EQ(sender().most_per_frame, 0u);
    settings.target_fps.reset();
    settings.motion_quality = viewer::IntegerRange{ .min = 100, .max = 100 };
    ASSERT_EQ(sender().target_fps.value_or(0), 5.0);
    ASSERT_EQ(sender().most_per_frame, 0u);
    caps.hides_link = false;
    settings.motion_quality.reset();
    ASSERT_EQ(sender().most_per_frame, 0u);
}

TEST(presentation, the_color_question_carries_the_others)
{
    terminal::Capabilities caps;
    caps.answers_status = true;
    ASSERT_TRUE(app::sender_options({}, output::Protocol::Blocks, caps).carrier.empty());
    caps.passes_color_question = true;
    ASSERT_EQ(app::sender_options({}, output::Protocol::Blocks, caps).carrier, std::string_view(terminal::QUERY_COLOR));
}

TEST(presentation, the_first_picture_is_small_where_the_link_may_be_slow)
{
    const viewer::Settings settings;
    terminal::Capabilities caps;
    ASSERT_FALSE(app::sender_options(settings, output::Protocol::Kitty, caps).starts_small);
    caps.slow_answer = true;
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).starts_small);
    ASSERT_FALSE(app::sender_options(settings, output::Protocol::Kitty, caps).over_ssh);
    caps.slow_answer = false;
    caps.over_ssh = true;
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).starts_small);
    ASSERT_TRUE(app::sender_options(settings, output::Protocol::Kitty, caps).over_ssh);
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
    ASSERT_FALSE(options.max_fps.has_value()); // the default does not slow down a drag

    settings.motion_quality = viewer::IntegerRange{ .min = 20, .max = 60 };
    settings.target_fps = 24;
    options = app::sender_options(settings, output::Protocol::Kitty, {});
    ASSERT_EQ(options.worst.value_or(0), 20.0);
    ASSERT_EQ(options.best.value_or(0), 60.0);
    ASSERT_EQ(options.target_fps.value_or(0), 24.0);

    settings.max_fps_given = true;
    settings.max_fps = 15;
    ASSERT_EQ(app::sender_options(settings, output::Protocol::Kitty, {}).max_fps.value_or(0), 15.0);
}
