#include "tests/test.h"
#include "src/app/terminal/launch.h"
#include "src/output/protocol.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

namespace
{
    bool same(const viewer::Rgb &a, const viewer::Rgb &b)
    {
        return a.r == b.r && a.g == b.g && a.b == b.b;
    }

    bool same(const viewer::BackgroundDefaults &a, const viewer::BackgroundDefaults &b)
    {
        return same(a.color, b.color) && same(a.gradient[0], b.gradient[0]) && same(a.gradient[1], b.gradient[1]);
    }
} // namespace

// The color mode picks between the blocks defaults only; the pixel protocols ignore it.
TEST(app_launch, presenter_backgrounds_follow_the_presenter)
{
    for (const ColorMode color : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        ASSERT_TRUE(same(app::presenter_backgrounds(output::Protocol::Kitty, color), viewer::KITTY_BACKGROUND));
        ASSERT_TRUE(same(app::presenter_backgrounds(output::Protocol::Sixel, color), viewer::SIXEL_BACKGROUND));
    }
    ASSERT_TRUE(
        same(app::presenter_backgrounds(output::Protocol::Blocks, ColorMode::TrueColor), viewer::BLOCKS_BACKGROUND)
    );
    ASSERT_TRUE(
        same(app::presenter_backgrounds(output::Protocol::Blocks, ColorMode::Palette256), viewer::BLOCKS_256_BACKGROUND)
    );
}
