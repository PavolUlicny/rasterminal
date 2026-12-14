#include "tests/test.h"
#include "src/app/terminal/headless.h"

#include <cstdint>

// At 30 fps a 1 s range is 30 frames: the end equals the start of the loop, so it is not rendered.
TEST(output_sequence, forward_stops_before_the_end)
{
    const app::FrameSequence sequence = app::output_sequence(0.0, 1.0 / 30.0, 1.0);
    ASSERT_EQ(sequence.count, 30U);
    ASSERT_NEAR(sequence.time(29), 29.0 / 30.0, 1e-12);
    const app::FrameSequence later = app::output_sequence(0.5, 0.25, 1.0);
    ASSERT_EQ(later.count, 2U);
    ASSERT_NEAR(later.time(1), 0.75, 1e-12);
}

// A start past the range counts from its offset, as playback loops it.
TEST(output_sequence, start_past_the_range_wraps)
{
    const app::FrameSequence sequence = app::output_sequence(2.5, 0.25, 1.0);
    ASSERT_EQ(sequence.count, 2U);
    ASSERT_NEAR(sequence.time(0), 2.5, 0.0);
}

// Backward from the offset down to just above 0, or a whole pass from the start.
TEST(output_sequence, backward)
{
    const app::FrameSequence partial = app::output_sequence(0.5, -0.25, 1.0);
    ASSERT_EQ(partial.count, 2U);
    ASSERT_NEAR(partial.time(1), 0.25, 1e-12);
    const app::FrameSequence whole = app::output_sequence(0.0, -0.25, 1.0);
    ASSERT_EQ(whole.count, 4U);
    ASSERT_NEAR(whole.time(3), -0.75, 1e-12);
}

// Without an animation the sequence is the one frame at the start time.
TEST(output_sequence, no_range_is_one_frame)
{
    ASSERT_EQ(app::output_sequence(0.0, 1.0 / 30.0, 0.0).count, 1U);
    ASSERT_EQ(app::output_sequence(0.3, 1.0 / 30.0, -1.0).count, 1U);
}

// 0.1 * 3 is one rounding above 0.3, so a start of 0.3 sits a sliver before the span's end. It is
// the loop's start, and the sequence is the whole loop, forward or backward.
TEST(output_sequence, a_start_on_a_boundary_covers_the_loop)
{
    const double span = 0.1 * 3.0;
    ASSERT_EQ(app::output_sequence(0.3, 0.1, span).count, 3U);
    ASSERT_EQ(app::output_sequence(0.3, -0.1, span).count, 3U);
    ASSERT_EQ(app::output_sequence(span * 2.0, 0.1, span).count, 3U);
}

// A negative start plays from where the loop puts it.
TEST(output_sequence, a_negative_start_wraps)
{
    const app::FrameSequence sequence = app::output_sequence(-0.25, 0.25, 1.0);
    ASSERT_EQ(sequence.count, 1U);
}
