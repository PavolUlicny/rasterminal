#include "tests/test.h"
#include "tests/input_test_util.h"
#include "src/input/bindings.h"
#include "src/input/mapper.h"
#include "src/terminal/input.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using input::Phase;
    using input::Result;
    using terminal::MouseButton;
    using terminal::MouseKind;
    using Time = std::chrono::steady_clock::time_point;
    using std::chrono::milliseconds;

    const Time T0{};

    std::string printable(std::string_view bytes)
    {
        std::string out;
        for (const char c : bytes)
        {
            out += c == '\033' ? std::string("\\e") : std::string(1, c);
        }
        return out;
    }

    // One event decoded by the terminal grammar, so the tests feed what a terminal sends.
    terminal::InputEvent decode(std::string_view bytes)
    {
        const terminal::detail::ParseResult r =
            terminal::detail::parse_input(bytes.data(), static_cast<int>(bytes.size()));
        if (r.kind != terminal::detail::ParseResult::Kind::Complete || r.consumed != static_cast<int>(bytes.size()))
        {
            ASSERT_FAIL("not one event: " + printable(bytes));
        }
        return r.event;
    }

    terminal::InputEvent mouse(MouseKind kind, MouseButton button, uint32_t x, uint32_t y, bool pixels = false)
    {
        terminal::InputEvent event;
        event.type = terminal::InputEvent::Type::Mouse;
        event.mouse.kind = kind;
        event.mouse.button = button;
        event.mouse.x = x;
        event.mouse.y = y;
        event.mouse.pixels = pixels;
        return event;
    }

    struct Fixture
    {
        input::Bindings bindings = viewer_bindings();
        input::Mapper mapper;

        explicit Fixture(input::MapperOptions options = {}) : mapper(bindings, options) {}

        std::optional<Result> feed(std::string_view bytes, Time now = T0) { return mapper.feed(decode(bytes), now); }

        // The kitty keyboard flags reply with event types, then a release that pairs with nothing.
        void confirm_releases()
        {
            ASSERT_FALSE(feed("\033[?31u"));
            ASSERT_FALSE(feed("\033[102;1:3u"));
        }

        // The action a key sequence fires, empty for none.
        std::string fires(std::string_view bytes)
        {
            const std::optional<Result> result = feed(bytes);
            if (!result)
            {
                return {};
            }
            ASSERT_EQ(result->type, Result::Type::Action);
            ASSERT_EQ(result->phase, Phase::Fire);
            return std::string(bindings.name(result->action));
        }
    };

    Result expect(const Fixture &f, const std::optional<Result> &result, std::string_view action, Phase phase)
    {
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result->type, Result::Type::Action);
        ASSERT_TRUE(f.bindings.name(result->action) == action);
        ASSERT_EQ(result->phase, phase);
        return *result;
    }

    void expect_fires(Fixture &f, std::string_view bytes, std::string_view action)
    {
        const std::string fired = f.fires(bytes);
        if (fired != action)
        {
            ASSERT_FAIL(printable(bytes) + " fired \"" + fired + "\", not \"" + std::string(action) + "\"");
        }
    }

    void expect_type(const std::optional<Result> &result, Result::Type type)
    {
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result->type, type);
    }

    // A Windows console has no job control, so Ctrl+Z suspends only on POSIX and is nothing there.
    void expect_suspend(Fixture &f, std::string_view bytes)
    {
#ifdef _WIN32
        ASSERT_FALSE(f.feed(bytes));
#else
        expect_type(f.feed(bytes), Result::Type::Suspend);
#endif
    }
} // namespace

TEST(input_mapper, matches_text_on_any_layout)
{
    Fixture f;
    expect_fires(f, "?", "help");
    // US layout: Shift and the slash key.
    expect_fires(f, "\033[47;2;63u", "help");
    // German layout: Shift and the sharp s key.
    expect_fires(f, "\033[223;2;63u", "help");
    expect_fires(f, "\033[61;2;43u", "zoom-in");
    // Alt typed the text on some layouts; a legacy Alt+key keeps its text too.
    expect_fires(f, "\033[56;3;123u", "previous-animation");
    expect_fires(f, "\033f", "frame");
    // Text the bindings do not have fires nothing, whatever key typed it.
    expect_fires(f, "\033[1100;1;1100u", "");
}

TEST(input_mapper, ctrl_matches_the_base_layout_key)
{
    Fixture f;
    expect_fires(f, "\x12", "reload");
    expect_fires(f, "\033[114;5u", "reload");
    // Russian layout: the key at R's place types U+043A.
    expect_fires(f, "\033[1082::114;5u", "reload");
    expect_fires(f, "\033[1079::112;5u", "screenshot");
    // Without Ctrl the base key does not take part.
    expect_fires(f, "\033[1082::114;1;1082u", "");
    // Ctrl+Alt and Super chords are not bindings.
    expect_fires(f, "\033[114;7u", "");
    expect_fires(f, "\033[102;9;102u", "");
}

TEST(input_mapper, caps_lock_falls_back_to_the_lowercase_binding)
{
    Fixture f;
    // Legacy Caps Lock looks like Shift; kitty reports the lock bit with uppercase text.
    expect_fires(f, "F", "frame");
    expect_fires(f, "\033[102;65;70u", "frame");
    expect_fires(f, "\033[102;2;70u", "frame");
    // Where the uppercase letter is bound, it reverses the cycle.
    expect_fires(f, "M", "previous-style");
    expect_fires(f, "\033[109;65;77u", "previous-style");
    expect_fires(f, "\033[109;2;77u", "previous-style");
    // Caps Lock and Shift together type lowercase.
    expect_fires(f, "\033[109;66;109u", "next-style");
    // Without associated text the key code and Shift decide.
    expect_fires(f, "\033[109;2u", "previous-style");
    expect_fires(f, "\033[102;2u", "frame");
}

TEST(input_mapper, ignores_lock_modifiers)
{
    Fixture f;
    // Num Lock, Caps Lock and both.
    expect_fires(f, "\033[102;129;102u", "frame");
    expect_fires(f, "\033[114;69u", "reload");
    expect_fires(f, "\033[114;197u", "reload");
    expect_fires(f, "\033[1;129A", "orbit-up");
    expect_fires(f, "\033[1;130A", "pan-up");
    expect_type(f.feed("\033[99;69u"), Result::Type::Quit);
}

TEST(input_mapper, legacy_and_kitty_encodings_agree)
{
    struct Pair
    {
        std::string_view legacy;
        std::string_view kitty;
        std::string_view action;
    };
    const std::vector<Pair> pairs = {
        { "q", "\033[113;1;113u", "quit" },          { "C", "\033[99;2;67u", "previous-camera" },
        { "+", "\033[61;2;43u", "zoom-in" },         { "=", "\033[61;1;61u", "zoom-in" },
        { "\x12", "\033[114;5u", "reload" },         { "\x10", "\033[112;5u", "screenshot" },
        { "\033[A", "\033[1;1A", "orbit-up" },       { "\033[D", "\033[1;1D", "orbit-left" },
        { "\033[1;2B", "\033[1;2B", "pan-down" },    { "\033[1;2C", "\033[1;2:1C", "pan-right" },
        { "\t", "\033[9u", "toggle-first-person" },  { " ", "\033[32;1;32u", "toggle-play" },
        { "\033[5~", "\033[5;1~", "previous-file" }, { "\033[6~", "\033[6;1:1~", "next-file" },
        { "1", "\033[57400;129;49u", "view-front" },
    };
    Fixture f;
    for (const Pair &pair : pairs)
    {
        expect_fires(f, pair.legacy, pair.action);
        expect_fires(f, pair.kitty, pair.action);
    }
    // Shift+Tab is not Tab.
    expect_fires(f, "\033[Z", "");
    expect_fires(f, "\033[9;2u", "");
}

TEST(input_mapper, interrupt_and_suspend_whatever_the_bindings)
{
    Fixture f;
    const std::vector<input::ConfigLine> lines = { { "quit", "none", "config", 1 } };
    ASSERT_FALSE(f.bindings.apply(lines));
    expect_type(f.feed("\x03"), Result::Type::Quit);
    expect_type(f.feed("\033[99;5u"), Result::Type::Quit);
    expect_type(f.feed("\033[1089::99;5u"), Result::Type::Quit);
    expect_suspend(f, "\x1a");
    expect_suspend(f, "\033[122;5u");
    // Their releases are nothing.
    ASSERT_FALSE(f.feed("\033[99;5:3u"));
    expect_fires(f, "q", "");
}

TEST(input_mapper, first_person_shadows_the_orbit_layer)
{
    Fixture f;
    expect_fires(f, "a", "toggle-ao");
    expect_fires(f, "w", "");
    f.mapper.set_first_person(true);
    expect(f, f.feed("w"), "move-forward", Phase::Step);
    expect(f, f.feed("a"), "move-left", Phase::Step);
    expect(f, f.feed("s"), "move-back", Phase::Step);
    expect(f, f.feed("d"), "move-right", Phase::Step);
    expect(f, f.feed("e"), "move-up", Phase::Step);
    expect(f, f.feed("v"), "move-down", Phase::Step);
    // The first-person layer takes the letter whole, Shift included.
    expect(f, f.feed("V"), "move-down", Phase::Step);
    // Every other binding works in both.
    expect_fires(f, "m", "next-style");
    expect_fires(f, "M", "previous-style");
    expect_fires(f, "\033[A", "orbit-up");
    expect_fires(f, "\t", "toggle-first-person");
    f.mapper.set_first_person(false);
    expect_fires(f, "a", "toggle-ao");
    expect_fires(f, "V", "previous-variant");
}

TEST(input_mapper, no_input_keeps_quit_only)
{
    Fixture f({ .no_input = true });
    f.confirm_releases();
    expect_fires(f, "q", "quit");
    expect_fires(f, "\033[113;1;113u", "quit");
    expect_fires(f, "f", "");
    expect_fires(f, "?", "");
    expect_fires(f, "\x12", "");
    expect_type(f.feed("\x03"), Result::Type::Quit);
    f.mapper.set_first_person(true);
    ASSERT_FALSE(f.feed("\033[119;1;119u"));
    ASSERT_FALSE(f.mapper.feed(mouse(MouseKind::Wheel, MouseButton::WheelUp, 1, 1), T0));
    ASSERT_FALSE(f.mapper.feed(mouse(MouseKind::Press, MouseButton::Left, 1, 1), T0));
    ASSERT_FALSE(f.mapper.feed(mouse(MouseKind::Press, MouseButton::Left, 1, 1), T0));
}

// Under the kitty keyboard flags Ctrl+C and Ctrl+Z arrive as keys instead of signals, and
// --no-input must not swallow them.
TEST(input_mapper, no_input_keeps_interrupt_and_suspend)
{
    for (const bool key_releases : { false, true })
    {
        Fixture f({ .no_input = true });
        if (key_releases)
        {
            f.confirm_releases();
        }
        expect_type(f.feed("\x03"), Result::Type::Quit);
        expect_type(f.feed("\033[99;5u"), Result::Type::Quit);
        expect_suspend(f, "\x1a");
        expect_suspend(f, "\033[122;5u");
        ASSERT_FALSE(f.feed("\033[122;5:3u"));
    }
}

TEST(input_mapper, held_keys_start_and_stop_with_releases)
{
    Fixture f;
    f.confirm_releases();
    f.mapper.set_first_person(true);
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
    ASSERT_FALSE(f.feed("\033[119;1:2;119u"));
    ASSERT_FALSE(f.feed("\033[119;1:2;119u"));
    expect(f, f.feed("\033[119;1:3u"), "move-forward", Phase::Stop);
    ASSERT_FALSE(f.feed("\033[119;1:3u"));
    // Shift+W falls back to W; the release carries no text and pairs by key code.
    expect(f, f.feed("\033[119;2;87u"), "move-forward", Phase::Start);
    expect(f, f.feed("\033[119;2:3u"), "move-forward", Phase::Stop);
    // Two keys at once.
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
    expect(f, f.feed("\033[97;1;97u"), "move-left", Phase::Start);
    expect(f, f.feed("\033[119;1:3u"), "move-forward", Phase::Stop);
    expect(f, f.feed("\033[97;1:3u"), "move-left", Phase::Stop);
    // Triggers fire on press and repeat, never on release.
    expect_fires(f, "\033[102;1;102u", "frame");
    expect_fires(f, "\033[102;1:2;102u", "frame");
    ASSERT_FALSE(f.feed("\033[102;1:3u"));
}

TEST(input_mapper, held_keys_step_without_releases)
{
    Fixture f;
    f.mapper.set_first_person(true);
    // A legacy key repeat is another press.
    expect(f, f.feed("w"), "move-forward", Phase::Step);
    expect(f, f.feed("w"), "move-forward", Phase::Step);
    expect(f, f.feed("e"), "move-up", Phase::Step);
}

// zellij takes only the first flag, so its keys come without releases.
TEST(input_mapper, the_flags_reply_decides_releases)
{
    Fixture f;
    f.mapper.set_first_person(true);
    f.confirm_releases();
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
    expect(f, f.feed("\033[119;1:3u"), "move-forward", Phase::Stop);
    ASSERT_FALSE(f.feed("\033[?1u"));
    expect(f, f.feed("\033[119u"), "move-forward", Phase::Step);
    // Event types without every key as an escape code: a plain key could not show a lie.
    ASSERT_FALSE(f.feed("\033[?3u"));
    expect(f, f.feed("\033[119u"), "move-forward", Phase::Step);
}

// Neovim's terminal reports flags 31 and never sends a release, even for keys it encodes.
TEST(input_mapper, releases_wait_for_one_to_arrive)
{
    Fixture f;
    f.mapper.set_first_person(true);
    ASSERT_FALSE(f.feed("\033[?31u"));
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Step);
    expect(f, f.feed("\033[119;1:2;119u"), "move-forward", Phase::Step);
    // A key held from before the first release starts its hold on the next repeat.
    ASSERT_FALSE(f.feed("\033[102;1:3u"));
    expect(f, f.feed("\033[119;1:2;119u"), "move-forward", Phase::Start);
    expect(f, f.feed("\033[119;1:3u"), "move-forward", Phase::Stop);
}

// Neovim's terminal sends a tap as its plain byte, and so does a paste where releases work.
TEST(input_mapper, a_plain_key_suspends_release_events)
{
    Fixture f;
    f.mapper.set_first_person(true);
    f.confirm_releases();
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
    ASSERT_FALSE(f.mapper.take_lost_holds());
    expect(f, f.feed("e"), "move-up", Phase::Step);
    ASSERT_TRUE(f.mapper.take_lost_holds());
    ASSERT_FALSE(f.mapper.take_lost_holds());
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Step);
    ASSERT_FALSE(f.feed("\033[119;1:3u"));
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
}

TEST(input_mapper, release_after_leaving_first_person_ends_the_move)
{
    Fixture f;
    f.confirm_releases();
    f.mapper.set_first_person(true);
    expect(f, f.feed("\033[115;1;115u"), "move-back", Phase::Start);
    f.mapper.set_first_person(false);
    // S is toggle-shadows in the orbit layer, but this S is still the held move.
    ASSERT_FALSE(f.feed("\033[115;1:2;115u"));
    expect(f, f.feed("\033[115;1:3u"), "move-back", Phase::Stop);
    expect_fires(f, "\033[115;1;115u", "toggle-shadows");
}

// While suspended the terminal reports no releases, so a key let go then and pressed again after
// the resume would otherwise read as the old hold's repeat and never start.
TEST(input_mapper, release_all_forgets_held_keys)
{
    Fixture f;
    f.confirm_releases();
    f.mapper.set_first_person(true);
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
    f.mapper.release_all();
    expect(f, f.feed("\033[119;1;119u"), "move-forward", Phase::Start);
}

TEST(input_mapper, drags_report_deltas_per_button)
{
    Fixture f;
    // From the press position, then from each previous drag event.
    ASSERT_FALSE(f.feed("\033[<0;10;20M"));
    Result r = expect(f, f.feed("\033[<32;12;25M"), "drag-orbit", Phase::Fire);
    ASSERT_EQ(r.dx, 2);
    ASSERT_EQ(r.dy, 5);
    ASSERT_EQ(r.x, 12u);
    ASSERT_EQ(r.y, 25u);
    ASSERT_FALSE(r.pixels);
    r = expect(f, f.feed("\033[<32;11;25M"), "drag-orbit", Phase::Fire);
    ASSERT_EQ(r.dx, -1);
    ASSERT_EQ(r.dy, 0);
    ASSERT_FALSE(f.feed("\033[<0;11;25m"));

    ASSERT_FALSE(f.feed("\033[<2;5;5M"));
    r = expect(f, f.feed("\033[<34;6;3M"), "drag-pan", Phase::Fire);
    ASSERT_EQ(r.dx, 1);
    ASSERT_EQ(r.dy, -2);

    ASSERT_FALSE(f.feed("\033[<1;40;40M"));
    r = expect(f, f.feed("\033[<33;37;44M"), "drag-pan", Phase::Fire);
    ASSERT_EQ(r.dx, -3);
    ASSERT_EQ(r.dy, 4);
    // Buttons keep separate anchors: right resumes from its own last event.
    r = expect(f, f.feed("\033[<34;7;3M"), "drag-pan", Phase::Fire);
    ASSERT_EQ(r.dx, 1);
    ASSERT_EQ(r.dy, 0);
}

TEST(input_mapper, drags_in_pixels)
{
    Fixture f;
    ASSERT_FALSE(f.mapper.feed(mouse(MouseKind::Press, MouseButton::Left, 100, 200, true), T0));
    const Result r = expect(
        f, f.mapper.feed(mouse(MouseKind::Drag, MouseButton::Left, 117, 190, true), T0), "drag-orbit", Phase::Fire
    );
    ASSERT_EQ(r.dx, 17);
    ASSERT_EQ(r.dy, -10);
    ASSERT_TRUE(r.pixels);
}

TEST(input_mapper, a_drag_without_a_press_starts_at_its_first_event)
{
    Fixture f;
    ASSERT_FALSE(f.feed("\033[<32;10;10M"));
    const Result r = expect(f, f.feed("\033[<32;13;10M"), "drag-orbit", Phase::Fire);
    ASSERT_EQ(r.dx, 3);
    // After a release the next drag has no anchor again.
    ASSERT_FALSE(f.feed("\033[<0;13;10m"));
    ASSERT_FALSE(f.feed("\033[<32;20;10M"));
    // A release naming no button ends every drag.
    ASSERT_FALSE(f.feed("\033[<2;1;1M"));
    ASSERT_FALSE(f.mapper.feed(mouse(MouseKind::Release, MouseButton::None, 1, 1), T0));
    ASSERT_FALSE(f.feed("\033[<34;2;2M"));
}

TEST(input_mapper, wheel_steps_in_four_directions)
{
    struct Case
    {
        std::string_view bytes;
        std::string_view action;
        int32_t steps;
    };
    const std::vector<Case> cases = {
        { "\033[<64;3;4M", "wheel-zoom", 1 },
        { "\033[<65;3;4M", "wheel-zoom", -1 },
        { "\033[<66;3;4M", "wheel-turn", -1 },
        { "\033[<67;3;4M", "wheel-turn", 1 },
    };
    Fixture f;
    for (const Case &c : cases)
    {
        const Result r = expect(f, f.feed(c.bytes), c.action, Phase::Fire);
        ASSERT_EQ(r.steps, c.steps);
        ASSERT_EQ(r.x, 3u);
        ASSERT_EQ(r.y, 4u);
    }
}

TEST(input_mapper, double_click_within_both_thresholds)
{
    Fixture f;
    const auto press = [&](uint32_t x, uint32_t y, bool pixels, int ms)
    { return f.mapper.feed(mouse(MouseKind::Press, MouseButton::Left, x, y, pixels), T0 + milliseconds(ms)); };

    // Pixels: 400 ms and 4 pixels are inside.
    ASSERT_FALSE(press(100, 100, true, 0));
    const Result r = expect(f, press(100, 104, true, 400), "set-pivot", Phase::Fire);
    ASSERT_EQ(r.x, 100u);
    ASSERT_EQ(r.y, 104u);
    ASSERT_TRUE(r.pixels);

    // Too late, then too far; each miss becomes the first press of a new pair.
    ASSERT_FALSE(press(100, 100, true, 1000));
    ASSERT_FALSE(press(100, 100, true, 1401));
    ASSERT_FALSE(press(103, 104, true, 1500));
    expect(f, press(104, 101, true, 1600), "set-pivot", Phase::Fire);

    // Cells: the same cell only.
    ASSERT_FALSE(press(10, 10, false, 3000));
    ASSERT_FALSE(press(11, 10, false, 3100));
    expect(f, press(11, 10, false, 3200), "set-pivot", Phase::Fire);
}

TEST(input_mapper, a_third_press_starts_over)
{
    Fixture f;
    const auto press = [&](int ms)
    { return f.mapper.feed(mouse(MouseKind::Press, MouseButton::Left, 5, 5), T0 + milliseconds(ms)); };
    ASSERT_FALSE(press(0));
    expect(f, press(100), "set-pivot", Phase::Fire);
    ASSERT_FALSE(press(200));
    expect(f, press(300), "set-pivot", Phase::Fire);
}

TEST(input_mapper, clicks_alone_do_nothing)
{
    Fixture f;
    ASSERT_FALSE(f.feed("\033[<0;5;5M"));
    ASSERT_FALSE(f.feed("\033[<0;5;5m"));
    // Other buttons neither click nor double-click.
    ASSERT_FALSE(f.feed("\033[<2;9;9M", T0 + milliseconds(1000)));
    ASSERT_FALSE(f.feed("\033[<2;9;9M", T0 + milliseconds(1100)));
    ASSERT_FALSE(f.feed("\033[<1;9;9M", T0 + milliseconds(1200)));
    ASSERT_FALSE(f.feed("\033[<1;9;9M", T0 + milliseconds(1300)));
}
