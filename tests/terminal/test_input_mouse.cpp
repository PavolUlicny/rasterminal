#include "tests/test.h"
#include "src/terminal/input.h"

#include <cstdint>
#include <string>

// SGR mouse reports (xterm ctlseqs, "Mouse Tracking": "Extended coordinates" for the 1006 form,
// "Button-event tracking" for drags, "Wheel mice" and "Other buttons" for the high bits).

namespace
{
    using PK = terminal::detail::ParseResult::Kind;
    using terminal::MouseButton;
    using terminal::MouseKind;

    constexpr uint8_t SHIFT = terminal::modifier_bit(terminal::Modifier::Shift);
    constexpr uint8_t ALT = terminal::modifier_bit(terminal::Modifier::Alt);
    constexpr uint8_t CTRL = terminal::modifier_bit(terminal::Modifier::Ctrl);

    terminal::detail::ParseResult parse(const std::string &bytes)
    {
        return terminal::detail::parse_input(bytes.data(), static_cast<int>(bytes.size()));
    }

    std::string sgr(int button, int x, int y, char final_byte)
    {
        return "\033[<" + std::to_string(button) + ";" + std::to_string(x) + ";" + std::to_string(y) + final_byte;
    }

    void expect_dropped_whole(const std::string &bytes)
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Drop);
        ASSERT_EQ(r.consumed, static_cast<int>(bytes.size()));
    }

    // Require one mouse event that consumes the whole input. The grammar never knows about
    // pixels; the reader sets that.
    void expect_mouse(
        const std::string &bytes,
        MouseKind kind,
        MouseButton button,
        uint8_t modifiers = 0,
        uint32_t x = 5,
        uint32_t y = 6
    )
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Complete);
        ASSERT_EQ(r.consumed, static_cast<int>(bytes.size()));
        ASSERT_EQ(r.event.type, terminal::InputEvent::Type::Mouse);
        ASSERT_EQ(r.event.mouse.kind, kind);
        ASSERT_EQ(r.event.mouse.button, button);
        ASSERT_EQ(r.event.mouse.modifiers, modifiers);
        ASSERT_EQ(r.event.mouse.x, x);
        ASSERT_EQ(r.event.mouse.y, y);
        ASSERT_FALSE(r.event.mouse.pixels);
    }

    const MouseButton BUTTONS[] = { MouseButton::Left, MouseButton::Middle, MouseButton::Right };
} // namespace

TEST(parse_mouse, each_button_press_and_release)
{
    for (int b = 0; b < 3; b++)
    {
        expect_mouse(sgr(b, 5, 6, 'M'), MouseKind::Press, BUTTONS[b]);
        // SGR keeps the button number on release.
        expect_mouse(sgr(b, 5, 6, 'm'), MouseKind::Release, BUTTONS[b]);
    }
    // A release that does not say which button.
    expect_mouse(sgr(3, 5, 6, 'm'), MouseKind::Release, MouseButton::None);
    // A press must name a button.
    expect_dropped_whole(sgr(3, 5, 6, 'M'));
    const std::string whole = sgr(0, 5, 6, 'M');
    for (size_t n = 1; n < whole.size(); n++)
    {
        ASSERT_EQ(parse(whole.substr(0, n)).kind, PK::Incomplete);
    }
}

TEST(parse_mouse, drags_name_the_held_button)
{
    // Mode 1002 reports motion only while a button is held, as that button + 32.
    for (int b = 0; b < 3; b++)
    {
        expect_mouse(sgr(32 + b, 7, 8, 'M'), MouseKind::Drag, BUTTONS[b], 0, 7, 8);
    }
    // Motion with nothing held (any-event tracking, which the session does not enable).
    expect_mouse(sgr(35, 7, 8, 'M'), MouseKind::Drag, MouseButton::None, 0, 7, 8);
    // Motion is never a release.
    expect_dropped_whole(sgr(32, 5, 6, 'm'));
}

TEST(parse_mouse, wheel_in_four_directions)
{
    expect_mouse(sgr(64, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelUp);
    expect_mouse(sgr(65, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelDown);
    expect_mouse(sgr(66, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelLeft);
    expect_mouse(sgr(67, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelRight);
    // Wheel buttons have no release reports.
    for (int b = 64; b < 68; b++)
    {
        expect_dropped_whole(sgr(b, 5, 6, 'm'));
    }
}

TEST(parse_mouse, modifiers_on_buttons_drags_and_wheel)
{
    expect_mouse(sgr(4, 5, 6, 'M'), MouseKind::Press, MouseButton::Left, SHIFT);
    expect_mouse(sgr(8 + 2, 5, 6, 'M'), MouseKind::Press, MouseButton::Right, ALT);
    expect_mouse(sgr(16 + 1, 5, 6, 'm'), MouseKind::Release, MouseButton::Middle, CTRL);
    expect_mouse(sgr(28, 5, 6, 'M'), MouseKind::Press, MouseButton::Left, SHIFT | ALT | CTRL);
    expect_mouse(sgr(32 + 16 + 2, 5, 6, 'M'), MouseKind::Drag, MouseButton::Right, CTRL);
    // The direction stays in the low bits whatever the modifiers.
    expect_mouse(sgr(64 + 16, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelUp, CTRL);
    expect_mouse(sgr(64 + 4 + 1, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelDown, SHIFT);
    expect_mouse(sgr(64 + 8 + 3, 5, 6, 'M'), MouseKind::Wheel, MouseButton::WheelRight, ALT);
}

TEST(parse_mouse, extra_buttons_are_dropped)
{
    // +128 selects buttons 8 to 11; nothing is bound to them.
    for (int b = 128; b < 132; b++)
    {
        expect_dropped_whole(sgr(b, 5, 6, 'M'));
        expect_dropped_whole(sgr(b, 5, 6, 'm'));
    }
    expect_dropped_whole(sgr(128 + 32, 5, 6, 'M'));
    expect_dropped_whole(sgr(128 + 64, 5, 6, 'M'));
    expect_dropped_whole(sgr(128 + 16 + 1, 5, 6, 'M'));
}

TEST(parse_mouse, large_coordinates)
{
    // Pixel reports (mode 1016) on a large window reach five digits.
    expect_mouse(sgr(0, 9999, 9999, 'M'), MouseKind::Press, MouseButton::Left, 0, 9999, 9999);
    expect_mouse(sgr(32, 65535, 40000, 'M'), MouseKind::Drag, MouseButton::Left, 0, 65535, 40000);
    expect_dropped_whole(sgr(0, 65536, 6, 'M'));
    expect_dropped_whole(sgr(0, 5, 65536, 'M'));
    // Reject overflow instead of reporting a clamped drag origin.
    expect_dropped_whole("\033[<0;99999999999999999999;6M");
    // SGR coordinates are 1-based.
    expect_dropped_whole(sgr(0, 0, 6, 'M'));
    expect_dropped_whole(sgr(0, 5, 0, 'M'));
}

TEST(parse_mouse, scans_to_its_final_before_deciding)
{
    // Consume malformed CSI sequences through their terminator.
    expect_dropped_whole("\033[<0 1;2M");   // stray space among the parameters
    expect_dropped_whole("\033[<0;5:6;7M"); // sub-parameter separator
    expect_dropped_whole("\033[<0;5;6#M");  // CSI intermediate byte
    expect_dropped_whole("\033[<0;5;6;9M"); // a fourth parameter
    expect_dropped_whole("\033[<0;5;6A");   // terminated, but not a mouse final
    // Private CSI sequences must not fall through to arrow parsing.
    expect_dropped_whole("\033[<0;1;1A");
}

TEST(parse_mouse, malformed_reports_are_dropped_not_reported)
{
    // Reject reports without all three mouse parameters.
    expect_dropped_whole("\033[<M");
    expect_dropped_whole("\033[<0M");
    expect_dropped_whole("\033[<0;5M");
    expect_dropped_whole("\033[<;;M"); // separators present, values absent
    // The button parameter holds eight flag bits.
    expect_dropped_whole("\033[<999999;5;6M");
    expect_dropped_whole("\033[<256;5;6M");
}
