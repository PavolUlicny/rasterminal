#include "tests/test.h"
#include "src/terminal/input.h"

#include <cstdint>
#include <string>

// The kitty keyboard protocol with flags 31, as the session pushes them. Section names refer to
// https://sw.kovidgoyal.net/kitty/keyboard-protocol/.

namespace
{
    using PK = terminal::detail::ParseResult::Kind;
    using terminal::KeyKind;
    using terminal::NO_CODE_POINT;
    namespace keys = terminal::keys;

    constexpr uint8_t SHIFT = terminal::modifier_bit(terminal::Modifier::Shift);
    constexpr uint8_t ALT = terminal::modifier_bit(terminal::Modifier::Alt);
    constexpr uint8_t CTRL = terminal::modifier_bit(terminal::Modifier::Ctrl);
    constexpr uint8_t SUPER = terminal::modifier_bit(terminal::Modifier::Super);
    constexpr uint8_t CAPS = terminal::modifier_bit(terminal::Modifier::CapsLock);
    constexpr uint8_t NUM = terminal::modifier_bit(terminal::Modifier::NumLock);

    terminal::detail::ParseResult parse(const std::string &bytes)
    {
        return terminal::detail::parse_input(bytes.data(), static_cast<int>(bytes.size()));
    }

    void expect_dropped_whole(const std::string &bytes)
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Drop);
        ASSERT_EQ(r.consumed, static_cast<int>(bytes.size()));
    }

    struct Expected
    {
        uint32_t key = 0;
        uint8_t modifiers = 0;
        KeyKind kind = KeyKind::Press;
        uint32_t text = NO_CODE_POINT;
        uint32_t base = NO_CODE_POINT;
    };

    void expect_key(const std::string &bytes, const Expected &want)
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Complete);
        ASSERT_EQ(r.consumed, static_cast<int>(bytes.size()));
        ASSERT_EQ(r.event.type, terminal::InputEvent::Type::Key);
        ASSERT_EQ(r.event.key.key, want.key);
        ASSERT_EQ(r.event.key.modifiers, want.modifiers);
        ASSERT_EQ(r.event.key.kind, want.kind);
        ASSERT_EQ(r.event.key.text, want.text);
        ASSERT_EQ(r.event.key.base, want.base);
    }

    terminal::KeyEvent key_of(const std::string &bytes)
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Complete);
        ASSERT_EQ(r.event.type, terminal::InputEvent::Type::Key);
        return r.event.key;
    }
} // namespace

TEST(parse_kitty, every_field_present_and_absent)
{
    // "An overview": only the key code is mandatory; modifiers default to 1, the event to press.
    expect_key("\033[97u", { 'a' });
    expect_key("\033[97;1u", { 'a' });
    expect_key("\033[97;1:1u", { 'a' });
    expect_key("\033[97;;97u", { 'a', 0, KeyKind::Press, 'a' });
    expect_key("\033[97;:1u", { 'a' });
    // "Text as code points": shift+a -> CSI 97 ; 2 ; 65 u.
    expect_key("\033[97;2;65u", { 'a', SHIFT, KeyKind::Press, 'A' });
    // "Key codes": the shifted key alone, the base key alone after an empty shifted subfield,
    // and both.
    expect_key("\033[97:65;2;65u", { 'a', SHIFT, KeyKind::Press, 'A' });
    expect_key("\033[1089::99;5u", { 1089, CTRL, KeyKind::Press, NO_CODE_POINT, 'c' });
    expect_key("\033[1089:1057:99;6;1057u", { 1089, SHIFT | CTRL, KeyKind::Press, 1057, 'c' });
    expect_key("\033[1089::99;1;1089u", { 1089, 0, KeyKind::Press, 1089, 'c' });
    const char *const complete[] = { "\033[1089:1057:99;6:3u", "\033[97;2;65u" };
    for (const char *full : complete)
    {
        const std::string s(full);
        for (size_t n = 1; n < s.size(); n++)
        {
            ASSERT_EQ(parse(s.substr(0, n)).kind, PK::Incomplete);
        }
    }
}

TEST(parse_kitty, press_repeat_and_release)
{
    // "Event types": 1 press, 2 repeat, 3 release, as a subfield of the modifiers.
    expect_key("\033[119;1:1;119u", { 'w', 0, KeyKind::Press, 'w' });
    expect_key("\033[119;1:2;119u", { 'w', 0, KeyKind::Repeat, 'w' });
    // Release events carry no text, even when the terminal sends it.
    expect_key("\033[119;1:3;119u", { 'w', 0, KeyKind::Release });
    expect_key("\033[119;1:3u", { 'w', 0, KeyKind::Release });
    expect_key("\033[119;2:3u", { 'w', SHIFT, KeyKind::Release });
    // The legacy-shaped forms carry event types too ("Disambiguate escape codes").
    expect_key("\033[1;1:3A", { keys::UP, 0, KeyKind::Release });
    expect_key("\033[1;5:2C", { keys::RIGHT, CTRL, KeyKind::Repeat });
    expect_key("\033[3;1:3~", { keys::DEL, 0, KeyKind::Release });
    expect_key("\033[6;2:2~", { keys::PAGE_DOWN, SHIFT, KeyKind::Repeat });
    expect_key("\033[1;1:3P", { keys::F1, 0, KeyKind::Release });
    expect_dropped_whole("\033[119;1:0u");
    expect_dropped_whole("\033[119;1:4u");
    expect_dropped_whole("\033[119;1:1:1u");
}

TEST(parse_kitty, all_keys_as_escape_codes)
{
    // "Report all keys as escape codes" and "Functional key definitions".
    expect_key("\033[27u", { keys::ESC });
    expect_key("\033[13u", { keys::ENTER });
    expect_key("\033[9u", { keys::TAB });
    expect_key("\033[9;2u", { keys::TAB, SHIFT });
    expect_key("\033[127u", { keys::BACKSPACE });
    expect_key("\033[127;5:3u", { keys::BACKSPACE, CTRL, KeyKind::Release });
    expect_key("\033[32;1;32u", { ' ', 0, KeyKind::Press, ' ' });
    // F3 is CSI 13~ under the protocol ("Functional key definitions").
    expect_key("\033[13~", { keys::F1 + 2 });
    expect_key("\033[1;3S", { keys::F1 + 3, ALT });
    expect_key("\033[1;9H", { keys::HOME, SUPER });
}

TEST(parse_kitty, keypad_keys_are_the_keys_they_stand_for)
{
    // "Functional key definitions": KP_0 is 57399, through KP_DELETE at 57426.
    expect_key("\033[57399;129;48u", { '0', NUM, KeyKind::Press, '0' });
    expect_key("\033[57408u", { '9' });
    expect_key("\033[57409u", { '.' });
    expect_key("\033[57413;129;43u", { '+', NUM, KeyKind::Press, '+' });
    expect_key("\033[57414u", { keys::ENTER });
    expect_key("\033[57416u", { ',' });
    expect_key("\033[57417u", { keys::LEFT });
    expect_key("\033[57420u", { keys::DOWN });
    expect_key("\033[57421u", { keys::PAGE_UP });
    expect_key("\033[57426u", { keys::DEL });
}

TEST(parse_kitty, other_private_use_keys_are_dropped)
{
    // "Non-Unicode keys": 57344 to 63743 are function keys, none of them bound.
    expect_dropped_whole("\033[57427u");     // KP_BEGIN
    expect_dropped_whole("\033[57358;65u");  // CAPS_LOCK
    expect_dropped_whole("\033[57360;129u"); // NUM_LOCK
    expect_dropped_whole("\033[57376u");     // F13
    expect_dropped_whole("\033[57441;2u");   // LEFT_SHIFT, "Report all keys as escape codes"
    expect_dropped_whole("\033[57441;1:3u");
    expect_dropped_whole("\033[63743u");
    expect_dropped_whole("\033[1;5E"); // KP_BEGIN's legacy-shaped form
}

TEST(parse_kitty, text_with_several_code_points_drops_the_event)
{
    // "Text as code points": several code points are colon-separated. The event holds one, and
    // the first alone would match a binding the user did not type.
    expect_dropped_whole("\033[97;;97:769u");
    expect_dropped_whole("\033[97;;97:98:99u");
    expect_dropped_whole("\033[97;;97:98:99:100u");
}

TEST(parse_kitty, text_without_a_key_uses_the_text)
{
    // "Text as code points": alt+a -> CSI 0 ; ; 229 u when the OS consumed the modifier.
    expect_key("\033[0;;229u", { 229, 0, KeyKind::Press, 229 });
    expect_dropped_whole("\033[0u");
    expect_dropped_whole("\033[0;1:3u");
}

TEST(parse_kitty, lock_bits_arrive_in_the_modifiers)
{
    // "Modifiers": caps_lock 64, num_lock 128, moved to our CapsLock and NumLock bits.
    expect_key("\033[97;65u", { 'a', CAPS });
    expect_key("\033[97;129u", { 'a', NUM });
    expect_key("\033[97;194;65u", { 'a', SHIFT | CAPS | NUM, KeyKind::Press, 'A' });
    expect_key("\033[1;133A", { keys::UP, CTRL | NUM });
    // Every wire bit at once: hyper (16) and meta (32) have no bit here.
    expect_key("\033[97;256u", { 'a', SHIFT | ALT | CTRL | SUPER | CAPS | NUM });
    expect_key("\033[97;17u", { 'a' });
    expect_key("\033[97;33u", { 'a' });
}

TEST(parse_kitty, malformed_sequences_are_dropped_whole)
{
    expect_dropped_whole("\033[u");                  // no key code
    expect_dropped_whole("\033[;5u");                // an empty key code
    expect_dropped_whole("\033[97;0u");              // modifier field 0
    expect_dropped_whole("\033[97;257u");            // modifier field past 256
    expect_dropped_whole("\033[97;1;97;1u");         // a fourth field
    expect_dropped_whole("\033[97:65:97:1u");        // a fourth subfield
    expect_dropped_whole("\033[97;1:1:1u");          // a third modifier subfield
    expect_dropped_whole("\033[2u");                 // a control code is no key
    expect_dropped_whole("\033[155u");               // a C1 control
    expect_dropped_whole("\033[55296u");             // a surrogate
    expect_dropped_whole("\033[1114112u");           // past U+10FFFF
    expect_dropped_whole("\033[99999999999999999u"); // past the parameter ceiling
    expect_dropped_whole("\033[97;;7u");             // control text
    expect_dropped_whole("\033[97;;55296u");         // surrogate text
    expect_dropped_whole("\033[1089::7;5u");         // control base key
    expect_dropped_whole("\033[97:1;2u");            // control shifted key
    expect_dropped_whole("\033[?31u");               // the flags reply
    expect_dropped_whole("\033[>31u");               // a push echoed back
    expect_dropped_whole("\033[=31;1u");
}

TEST(parse_kitty, ctrl_c_and_ctrl_z_are_interrupt_and_suspend)
{
    // "Disambiguate escape codes": ctrl+c arrives as CSI u instead of SIGINT.
    ASSERT_TRUE(terminal::is_interrupt(key_of("\033[99;5u")));
    ASSERT_TRUE(terminal::is_suspend(key_of("\033[122;5u")));
    ASSERT_FALSE(terminal::is_suspend(key_of("\033[99;5u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[122;5u")));
    // Lock bits are not part of the chord.
    const char *const locked_chords[] = { "\033[99;69u", "\033[99;133u", "\033[99;197u" };
    for (const char *locked : locked_chords)
    {
        ASSERT_TRUE(terminal::is_interrupt(key_of(locked)));
    }
    ASSERT_TRUE(terminal::is_suspend(key_of("\033[122;197u")));
    // A held Ctrl+C repeats; its release is not a second request.
    ASSERT_TRUE(terminal::is_interrupt(key_of("\033[99;5:2u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[99;5:3u")));
    // Other chords and the plain letter are not.
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[99;1u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[99u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[99;6u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[99;7u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[99;13u")));
    // A Cyrillic layout matches on the base-layout key ("Key codes").
    ASSERT_TRUE(terminal::is_interrupt(key_of("\033[1089::99;5u")));
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[1089;5u")));
    // A Latin key never falls back to its base key.
    ASSERT_FALSE(terminal::is_interrupt(key_of("\033[118::99;5u")));
}
