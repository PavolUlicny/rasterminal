#include "tests/test.h"
#include "src/app/terminal/launch.h"
#include "src/app/terminal/supersample.h"
#include "src/import/diagnostics.h"
#include "src/output/protocol.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <cstddef>
#include <cstdio>
#include <string>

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

    std::string printed(const importer::Diagnostics &notes)
    {
        std::FILE *file = std::tmpfile();
        if (file == nullptr)
        {
            return "no temporary file";
        }
        app::print_import_notes(notes, file);
        if (std::fflush(file) != 0 || std::fseek(file, 0, SEEK_SET) != 0)
        {
            std::fclose(file);
            return "cannot read the temporary file back";
        }
        std::string text;
        char buffer[256];
        size_t count = 0;
        while ((count = std::fread(buffer, 1, sizeof(buffer), file)) > 0)
        {
            text.append(buffer, count);
        }
        std::fclose(file);
        return text;
    }
} // namespace

// The color mode picks between the blocks defaults only; the pixel protocols ignore it.
TEST(app_launch, presenter_defaults_follow_the_presenter)
{
    const auto same_defaults = [](const viewer::PresenterDefaults &a, const viewer::PresenterDefaults &b)
    { return same(a.backgrounds, b.backgrounds) && a.fxaa == b.fxaa; };
    for (const ColorMode color : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        ASSERT_TRUE(same_defaults(app::presenter_defaults(output::Protocol::Kitty, color), viewer::KITTY_DEFAULTS));
        ASSERT_TRUE(same_defaults(app::presenter_defaults(output::Protocol::Sixel, color), viewer::SIXEL_DEFAULTS));
    }
    ASSERT_TRUE(
        same_defaults(app::presenter_defaults(output::Protocol::Blocks, ColorMode::TrueColor), viewer::BLOCKS_DEFAULTS)
    );
    ASSERT_TRUE(same_defaults(
        app::presenter_defaults(output::Protocol::Blocks, ColorMode::Palette256), viewer::BLOCKS_256_DEFAULTS
    ));
}

TEST(app_launch, import_notes_print_one_line_each_then_the_dropped_count)
{
    importer::Diagnostics notes;
    notes.note("a");
    notes.note("b");
    ASSERT_TRUE(printed(notes) == "note: a\nnote: b\n");

    importer::Diagnostics many;
    std::string expected;
    for (size_t i = 0; i < importer::Diagnostics::MAX_MESSAGES + 2; ++i)
    {
        many.note("n" + std::to_string(i));
    }
    for (size_t i = 0; i < importer::Diagnostics::MAX_MESSAGES; ++i)
    {
        expected += "note: n" + std::to_string(i) + "\n";
    }
    expected += "note: 2 more notes not shown\n";
    ASSERT_TRUE(printed(many) == expected);
}

// A mesh name can carry an OSC 52 clipboard write, which must not reach the terminal.
TEST(app_launch, notes_replace_controls_from_the_file)
{
    importer::Diagnostics notes;
    notes.note("mesh \x1b]52;c;aGk=\x07 \xc2\x9b"
               "2J");
    ASSERT_TRUE(printed(notes) == "note: mesh ?]52;c;aGk=? ??2J\n");
}
