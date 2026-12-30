#include "tests/test.h"
#include "src/terminal/input.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// Leftover sequence bytes become live keybindings.

namespace
{
    using PK = terminal::detail::ParseResult::Kind;
    using terminal::KeyKind;
    using terminal::NO_CODE_POINT;
    namespace keys = terminal::keys;

    constexpr uint8_t SHIFT = terminal::modifier_bit(terminal::Modifier::Shift);
    constexpr uint8_t ALT = terminal::modifier_bit(terminal::Modifier::Alt);
    constexpr uint8_t CTRL = terminal::modifier_bit(terminal::Modifier::Ctrl);

    terminal::detail::ParseResult parse(const std::string &bytes)
    {
        return terminal::detail::parse_input(bytes.data(), static_cast<int>(bytes.size()));
    }

    // Require an unbound sequence to be consumed whole.
    void expect_dropped_whole(const std::string &bytes)
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Drop);
        ASSERT_EQ(r.consumed, static_cast<int>(bytes.size()));
    }

    // Require exactly one key press event that consumes the whole input.
    void expect_key(const std::string &bytes, uint32_t key, uint8_t modifiers = 0, uint32_t text = NO_CODE_POINT)
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.kind, PK::Complete);
        ASSERT_EQ(r.consumed, static_cast<int>(bytes.size()));
        ASSERT_EQ(r.event.type, terminal::InputEvent::Type::Key);
        ASSERT_EQ(r.event.key.key, key);
        ASSERT_EQ(r.event.key.modifiers, modifiers);
        ASSERT_EQ(r.event.key.kind, KeyKind::Press);
        ASSERT_EQ(r.event.key.text, text);
        ASSERT_EQ(r.event.key.base, NO_CODE_POINT);
    }

    // A printable character types itself.
    void expect_char(const std::string &bytes, uint32_t cp, uint8_t modifiers = 0)
    {
        expect_key(bytes, cp, modifiers, cp);
    }

    // Every proper prefix must remain buffered as Incomplete.
    void expect_every_prefix_incomplete(const std::string &bytes)
    {
        for (size_t n = 1; n < bytes.size(); n++)
        {
            const terminal::detail::ParseResult r = parse(bytes.substr(0, n));
            ASSERT_EQ(r.kind, PK::Incomplete);
        }
    }

    // Drops one byte at a time until the input is empty, never reporting an event.
    void expect_dropped_byte_by_byte(const std::string &bytes)
    {
        std::string rest = bytes;
        while (!rest.empty())
        {
            const terminal::detail::ParseResult r = parse(rest);
            ASSERT_EQ(r.kind, PK::Drop);
            ASSERT_EQ(r.consumed, 1);
            rest.erase(0, 1);
        }
    }

    std::string csi(const std::string &params, char final_byte)
    {
        return "\033[" + params + final_byte;
    }

    // The encoded modifier field is 1 + bits; the low four wire bits are ours unchanged.
    std::string modifier_field(int bits)
    {
        return std::to_string(1 + bits);
    }
} // namespace

TEST(parse_input, printable_characters_type_themselves)
{
    expect_char("q", 'q');
    expect_char("1", '1');
    expect_char(" ", ' ');
    expect_char("?", '?');
    expect_char("~", '~');
    expect_char("[", '[');
}

TEST(parse_input, an_uppercase_letter_is_the_letter_with_shift)
{
    for (uint32_t upper = 'A'; upper <= 'Z'; upper++)
    {
        expect_key(std::string(1, static_cast<char>(upper)), upper + 0x20, SHIFT, upper);
    }
}

TEST(parse_input, control_bytes_are_ctrl_chords_or_named_keys)
{
    for (int b = 1; b <= 26; b++)
    {
        if (b == 0x08 || b == 0x09 || b == 0x0D)
        {
            continue;
        }
        expect_key(std::string(1, static_cast<char>(b)), static_cast<uint32_t>('a' + b - 1), CTRL);
    }
    expect_key(std::string(1, '\0'), ' ', CTRL);
    expect_key("\x1c", '\\', CTRL);
    expect_key("\x1d", ']', CTRL);
    expect_key("\x1e", '^', CTRL);
    expect_key("\x1f", '_', CTRL);
    expect_key("\t", keys::TAB);
    expect_key("\r", keys::ENTER);
    // Terminals send either byte for Backspace (kitty "Legacy functional keys", C0 controls).
    expect_key("\x7f", keys::BACKSPACE);
    expect_key("\x08", keys::BACKSPACE);
}

TEST(parse_input, utf8_characters_decode_to_code_points)
{
    expect_char("\xC3\xA9", 0xE9);             // 2 bytes
    expect_char("\xE2\x82\xAC", 0x20AC);       // 3 bytes
    expect_char("\xF0\x9F\x98\x80", 0x1F600);  // 4 bytes
    expect_char("\xF4\x8F\xBF\xBF", 0x10FFFF); // the last code point
    expect_char("\xD0\xB0", 0x430);            // Cyrillic a stays as typed
    expect_every_prefix_incomplete("\xF0\x9F\x98\x80");
}

TEST(parse_input, invalid_utf8_is_dropped_byte_by_byte)
{
    expect_dropped_byte_by_byte("\x80");             // a lone continuation byte
    expect_dropped_byte_by_byte("\xC0\x80");         // overlong NUL
    expect_dropped_byte_by_byte("\xC1\xBF");         // overlong DEL
    expect_dropped_byte_by_byte("\xE0\x80\xAF");     // overlong '/'
    expect_dropped_byte_by_byte("\xF0\x80\x80\xAF"); // overlong '/'
    expect_dropped_byte_by_byte("\xED\xA0\x80");     // a surrogate
    expect_dropped_byte_by_byte("\xF4\x90\x80\x80"); // above U+10FFFF
    expect_dropped_byte_by_byte("\xF5\xFE\xFF");     // leads no character uses

    // A lead cut short by a non-continuation byte drops alone; the next byte is a key.
    const terminal::detail::ParseResult cut = parse("\xE2\x82q");
    ASSERT_EQ(cut.kind, PK::Drop);
    ASSERT_EQ(cut.consumed, 1);
    expect_dropped_byte_by_byte("\x82");
    expect_char("q", 'q');

    // A C1 control in UTF-8 is valid but not text: dropped whole.
    expect_dropped_whole("\xC2\x9B");
}

TEST(parse_input, bare_escape_is_incomplete_not_a_key)
{
    // ESC stays incomplete because it can begin any escape sequence; the reader times it out.
    ASSERT_EQ(parse("\033").kind, PK::Incomplete);
    ASSERT_EQ(parse("").kind, PK::Incomplete);
    ASSERT_EQ(parse("\033[").kind, PK::Incomplete);
    ASSERT_EQ(parse("\033O").kind, PK::Incomplete);
}

TEST(parse_input, escape_before_a_key_is_alt)
{
    expect_char("\033x", 'x', ALT);
    expect_key("\033A", 'a', ALT | SHIFT, 'A');
    // ESC P, X, ], ^ and _ start strings, so Alt with those keys waits for a terminator and
    // is discarded when it stalls.
    ASSERT_EQ(parse("\033X").kind, PK::Incomplete);
    expect_char("\033;", ';', ALT);
    expect_char("\033 ", ' ', ALT);
    expect_char("\033\xC3\xA9", 0xE9, ALT);
    expect_key("\033\x01", 'a', ALT | CTRL);
    expect_key("\033\r", keys::ENTER, ALT);
    expect_key("\033\x7f", keys::BACKSPACE, ALT);
    expect_every_prefix_incomplete("\033\xE2\x82\xAC");

    // When the rest is not a key only the ESC goes, and the rest drops on its own.
    const terminal::detail::ParseResult r = parse("\033\x80");
    ASSERT_EQ(r.kind, PK::Drop);
    ASSERT_EQ(r.consumed, 1);
}

TEST(parse_input, alt_arrow_reports_the_arrow)
{
    // altSendsEscape prefixes the original sequence with another ESC.
    const terminal::detail::ParseResult r = parse("\033\033[A");
    ASSERT_EQ(r.kind, PK::Drop);
    ASSERT_EQ(r.consumed, 1);
    expect_key("\033[A", keys::UP);
}

TEST(parse_input, arrows_home_and_end_in_csi_and_ss3)
{
    struct Case
    {
        char final_byte;
        uint32_t key;
    };
    const Case cases[] = {
        { 'A', keys::UP },   { 'B', keys::DOWN }, { 'C', keys::RIGHT },
        { 'D', keys::LEFT }, { 'H', keys::HOME }, { 'F', keys::END },
    };
    for (const Case &c : cases)
    {
        expect_key(csi("", c.final_byte), c.key);
        // Cursor key mode (DECCKM) sends SS3.
        expect_key(std::string("\033O") + c.final_byte, c.key);
        expect_key(csi("1;1", c.final_byte), c.key);
    }
    expect_every_prefix_incomplete("\033[A");
    expect_every_prefix_incomplete("\033OA");
}

TEST(parse_input, every_modifier_combination_on_arrows_and_tilde_keys)
{
    // xterm's modifier parameter: 1 + Shift 1, Alt 2, Ctrl 4, Super 8 (xterm's Meta).
    for (int bits = 0; bits < 16; bits++)
    {
        const auto mods = static_cast<uint8_t>(bits);
        expect_key(csi("1;" + modifier_field(bits), 'A'), keys::UP, mods);
        expect_key(csi("1;" + modifier_field(bits), 'D'), keys::LEFT, mods);
        expect_key(csi("1;" + modifier_field(bits), 'H'), keys::HOME, mods);
        expect_key(csi("5;" + modifier_field(bits), '~'), keys::PAGE_UP, mods);
        expect_key(csi("3;" + modifier_field(bits), '~'), keys::DEL, mods);
        expect_key(csi("24;" + modifier_field(bits), '~'), keys::F12, mods);
    }
    expect_every_prefix_incomplete("\033[1;5A");
    expect_every_prefix_incomplete("\033[6;2~");
}

TEST(parse_input, tilde_keys)
{
    expect_key("\033[2~", keys::INSERT);
    expect_key("\033[3~", keys::DEL);
    expect_key("\033[5~", keys::PAGE_UP);
    expect_key("\033[6~", keys::PAGE_DOWN);
    // Home and End have two numbers each across terminals (kitty "Functional key definitions").
    expect_key("\033[1~", keys::HOME);
    expect_key("\033[7~", keys::HOME);
    expect_key("\033[4~", keys::END);
    expect_key("\033[8~", keys::END);
}

TEST(parse_input, function_keys_f1_to_f12)
{
    const char ss3[] = { 'P', 'Q', 'R', 'S' };
    for (int i = 0; i < 4; i++)
    {
        const auto key = keys::F1 + static_cast<uint32_t>(i);
        expect_key(std::string("\033O") + ss3[i], key);
        expect_key(csi("1;2", ss3[i]), key, SHIFT);
    }
    // Every tilde number for F1 to F12, the gaps at 16 and 22 included.
    const int numbers[] = { 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 23, 24 };
    for (int i = 0; i < 12; i++)
    {
        const auto key = keys::F1 + static_cast<uint32_t>(i);
        expect_key(csi(std::to_string(numbers[i]), '~'), key);
        expect_key(csi(std::to_string(numbers[i]) + ";5", '~'), key, CTRL);
    }
    expect_dropped_whole("\033[16~");
    expect_dropped_whole("\033[22~");
    // CSI R is F3 only with modifiers: bare, it is a cursor position report.
    expect_dropped_whole("\033[R");
    expect_dropped_whole("\033[12;40R");
}

TEST(parse_input, shift_tab_is_tab_with_shift)
{
    expect_key("\033[Z", keys::TAB, SHIFT);
    expect_dropped_whole("\033[1;5Z");
}

TEST(parse_input, malformed_or_unknown_key_csi_consumed_to_final)
{
    expect_dropped_whole("\033[200~");                         // bracketed paste start
    expect_dropped_whole("\033[29~");                          // Menu
    expect_dropped_whole("\033[~");                            // no number
    expect_dropped_whole("\033[2:3~");                         // a subfield on the number
    expect_dropped_whole("\033[2;5;1~");                       // a third field
    expect_dropped_whole("\033[1;5X");                         // no key has this final
    expect_dropped_whole("\033[E");                            // keypad Begin
    expect_dropped_whole("\033[2A");                           // cursor-up count, not a key
    expect_dropped_whole("\033[1;0A");                         // modifier field 0
    expect_dropped_whole("\033[1;257A");                       // modifier field past 256
    expect_dropped_whole("\033[1;5;1A");                       // a third field
    expect_dropped_whole("\033[1;5:4A");                       // event type 4
    expect_dropped_whole("\033[1;5:0A");                       // event type 0
    expect_dropped_whole("\033[1 A");                          // intermediate byte
    expect_dropped_whole("\033[1;5$A");                        // intermediate byte after the parameters
    expect_dropped_whole("\033[" + std::string(9, '9') + "~"); // past the parameter ceiling
    expect_every_prefix_incomplete("\033[200~");
}

TEST(parse_input, parameterized_ss3_consumed_whole)
{
    // Scan parameterized SS3 forms through the final byte.
    expect_dropped_whole("\033O1;2Q");
    expect_dropped_whole("\033O5P");
    expect_every_prefix_incomplete("\033O1;2Q");
    expect_dropped_whole("\033OE"); // keypad Begin
    expect_dropped_whole("\033Oz");

    // Stop the SS3 scan before a non-parameter byte.
    const terminal::detail::ParseResult plus = parse("\033O1+");
    ASSERT_EQ(plus.kind, PK::Drop);
    ASSERT_EQ(plus.consumed, 3);
    expect_char("+", '+');
}

TEST(parse_input, cell_size_report)
{
    // XTWINOPS sends height before width.
    const terminal::detail::ParseResult r = parse("\033[6;33;15t");
    ASSERT_EQ(r.kind, PK::Complete);
    ASSERT_EQ(r.consumed, 10);
    ASSERT_EQ(r.event.type, terminal::InputEvent::Type::CellSize);
    ASSERT_EQ(r.event.x, 15);
    ASSERT_EQ(r.event.y, 33);
    expect_every_prefix_incomplete("\033[6;33;15t");
}

TEST(parse_input, cell_size_report_malformed_drops)
{
    expect_dropped_whole("\033[4;33;15t");   // different XTWINOPS report
    expect_dropped_whole("\033[6;33t");      // short of its three parameters
    expect_dropped_whole("\033[6;33;15;2t"); // a fourth parameter
    expect_dropped_whole("\033[6;0;15t");    // zero is not a cell size
    expect_dropped_whole("\033[6;33;1001t"); // past the sanity ceiling
    expect_dropped_whole("\033[t");          // no parameters at all
    expect_dropped_whole("\033[6;3:3;15t");  // non-numeric parameter byte (sub-parameter colon)
}

TEST(parse_input, sixel_geometry_report)
{
    // XTSMGRAPHICS sends width before height.
    const terminal::detail::ParseResult r = parse("\033[?2;0;480;312S");
    ASSERT_EQ(r.kind, PK::Complete);
    ASSERT_EQ(r.consumed, 15);
    ASSERT_EQ(r.event.type, terminal::InputEvent::Type::SixelGeometry);
    ASSERT_EQ(r.event.x, 480);
    ASSERT_EQ(r.event.y, 312);
    expect_every_prefix_incomplete("\033[?2;0;480;312S");
}

TEST(parse_input, sixel_geometry_report_malformed_drops)
{
    expect_dropped_whole("\033[?1;0;1024S");       // item 1: colour registers, not geometry
    expect_dropped_whole("\033[?1;0;100;100S");    // wrong item at the full arity
    expect_dropped_whole("\033[?2;3;0S");          // failure status
    expect_dropped_whole("\033[?2;3;10;10S");      // failure status at the full arity
    expect_dropped_whole("\033[?2;;480;312S");     // empty status
    expect_dropped_whole("\033[?2;0;1000S");       // short of its four parameters
    expect_dropped_whole("\033[?2;0;10;10;2S");    // a fifth parameter
    expect_dropped_whole("\033[?2;0;0;100S");      // zero is not a size
    expect_dropped_whole("\033[2;0;100;100S");     // no private marker
    expect_dropped_whole("\033[?2;0;1000001;10S"); // past the accumulation cap
    expect_dropped_whole("\033[?2;0;10:10;5S");    // sub-parameter colon
    expect_dropped_whole("\033[?S");               // no parameters at all
    // Without the private marker a bare S is F4 (kitty "Legacy functional keys").
    expect_key("\033[S", terminal::keys::F1 + 3);
}

TEST(parse_input, sixel_register_body)
{
    // Only the startup scanner reads item 1; mid-session it drops whole (above).
    const auto body = [](const std::string &csi, int &n)
    { return terminal::detail::parse_sixel_registers_body(csi.data(), 2, static_cast<int>(csi.size()) - 1, n); };
    int n = 0;
    ASSERT_TRUE(body("\033[?1;0;1024S", n));
    ASSERT_EQ(n, 1024);
    ASSERT_TRUE(body("\033[?1;0;1S", n));
    ASSERT_EQ(n, 1);
    n = 7;
    ASSERT_FALSE(body("\033[?1;0;0S", n));       // zero registers
    ASSERT_FALSE(body("\033[?1;0;1000001S", n)); // past the accumulation cap
    ASSERT_FALSE(body("\033[?1;0S", n));         // no count
    ASSERT_FALSE(body("\033[?1;3;16S", n));      // failure status
    ASSERT_FALSE(body("\033[?1;0;16;16S", n));   // a fourth parameter
    ASSERT_FALSE(body("\033[?2;0;16S", n));      // another item
    ASSERT_FALSE(body("\033[?1;;16S", n));       // empty status
    ASSERT_FALSE(body("\033[1;0;16S", n));       // no private marker
    ASSERT_FALSE(body("\033[?1;0;1:6S", n));     // sub-parameter colon
    ASSERT_EQ(n, 7);
}

TEST(parse_input, keyboard_flags_report)
{
    const terminal::detail::ParseResult r = parse("\033[?31u");
    ASSERT_EQ(r.kind, PK::Complete);
    ASSERT_EQ(r.consumed, 6);
    ASSERT_EQ(r.event.type, terminal::InputEvent::Type::KeyboardFlags);
    ASSERT_EQ(r.event.x, 31);
    expect_every_prefix_incomplete("\033[?31u");
    ASSERT_EQ(parse("\033[?0u").event.x, 0);
    expect_dropped_whole("\033[?u");        // the query echoed back
    expect_dropped_whole("\033[?3;1u");     // a second parameter
    expect_dropped_whole("\033[?1000001u"); // past the accumulation cap
}

TEST(parse_input, focus_reports)
{
    const terminal::detail::ParseResult r = parse("\033[O");
    ASSERT_EQ(r.kind, PK::Complete);
    ASSERT_EQ(r.consumed, 3);
    ASSERT_EQ(r.event.type, terminal::InputEvent::Type::FocusOut);
    expect_dropped_whole("\033[I");
    expect_dropped_whole("\033[1O");
}

// A key from its own bytes is plain; from an escape sequence it is not, which is how the mapper
// tells a terminal that accepted the kitty flags without sending keys their way.
TEST(parse_input, keys_typed_as_their_bytes_are_plain)
{
    for (const char *bytes : { "w", "W", "\t", "\x01", "\xc3\xa9", "\033w" })
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.event.type, terminal::InputEvent::Type::Key);
        ASSERT_TRUE(r.event.key.plain);
    }
    for (const char *bytes : { "\033[119u", "\033[A", "\033OP", "\033[2~" })
    {
        const terminal::detail::ParseResult r = parse(bytes);
        ASSERT_EQ(r.event.type, terminal::InputEvent::Type::Key);
        ASSERT_FALSE(r.event.key.plain);
    }
}

TEST(parse_input, answers_to_status_and_attribute_questions)
{
    using Type = terminal::InputEvent::Type;
    const struct
    {
        const char *bytes;
        Type type;
    } answers[] = {
        { "\033[0n", Type::Status },
        { "\033[3n", Type::Status },
        // xterm's, which would end in live keybindings.
        { "\033[?62;1;2;6;7;8;9;15;16;17;18;21;22;23;24;42;44;45;46c", Type::DeviceAttributes },
        { "\033[>41;390;0c", Type::SecondaryDeviceAttributes },
    };
    for (const auto &answer : answers)
    {
        const terminal::detail::ParseResult r = parse(answer.bytes);
        ASSERT_EQ(r.event.type, answer.type);
        ASSERT_EQ(static_cast<size_t>(r.consumed), std::strlen(answer.bytes));
    }
    // A color scheme change and rxvt's Shift+Right come unasked.
    expect_dropped_whole("\033[?997;1n");
    expect_dropped_whole("\033[c");
    expect_dropped_whole("\033[0c");
}

TEST(parse_input, linux_console_function_keys_dropped)
{
    // Linux VC function keys use a second '[' that is also a legal CSI final.
    expect_dropped_whole("\033[[A");
    expect_dropped_whole("\033[[C");
    expect_dropped_whole("\033[[E");
    expect_every_prefix_incomplete("\033[[A");
}

TEST(parse_input, x10_mouse_report_consumed_by_count)
{
    // X10 mouse reports have three payload bytes after the CSI final.
    expect_dropped_whole("\033[M\x20\x51\x21");
    expect_dropped_whole("\033[M\x20\x72\x21"); // 'r' would reset the view
    // Wrapped X10 coordinates may contain NUL or ESC.
    expect_dropped_whole(std::string("\033[M\x20\x00Q", 6));
    expect_dropped_whole("\033[M\x20\x1b\x21");
    expect_dropped_whole("\033[M\x20\x51\x1b"); // ESC as the y coordinate
    expect_every_prefix_incomplete("\033[M\x20\x51\x21");
}

TEST(parse_input, string_sequences_consumed_through_terminator)
{
    // BEL terminates OSC; ST terminates every string family.
    expect_dropped_whole("\033]0;quit me\a");
    // BEL is payload in DCS, SOS, PM, and APC.
    expect_dropped_whole("\033X status\033\\");
    expect_dropped_whole("\033^private\033\\");
    expect_dropped_whole("\033_app\033\\");
    expect_dropped_whole("\033Pdata\awith bel\033\\"); // BEL survives as payload
    ASSERT_EQ(parse("\033X status\a").kind, PK::Incomplete);
    expect_dropped_whole("\033P1$r0m\033\\");
    expect_dropped_whole("\033]11;rgb:1e1e/1e1e/1e1e\033\\");
    expect_every_prefix_incomplete("\033]0;title\a");
}

TEST(parse_input, long_string_payload_consumed_whole)
{
    // A long clipboard reply must not leak payload as keypresses.
    expect_dropped_whole("\033]52;c;" + std::string(400, 'A') + "q\a");
}

TEST(parse_input, a_truncated_sequence_never_swallows_the_next_one)
{
    // Leave ESC for the next sequence.
    struct Case
    {
        const char *bytes;
        int consumed;
    };
    const Case cases[] = {
        { "\033[1\033[A", 3 },    // generic CSI scan
        { "\033O1\033[A", 3 },    // parameterized SS3 scan
        { "\033[<0;1\033[A", 6 }, // SGR mouse scan
        // Counted forms must also leave the next ESC untouched.
        { "\033O\033[A", 2 },  // single-shot SS3
        { "\033[[\033[A", 3 }, // Linux VC F1-F5
    };
    for (const Case &c : cases)
    {
        const std::string s(c.bytes);
        const terminal::detail::ParseResult r = parse(s);
        ASSERT_EQ(r.kind, PK::Drop);
        ASSERT_EQ(r.consumed, c.consumed);
        // The remaining sequence must still parse as one event.
        expect_key(s.substr(static_cast<size_t>(r.consumed)), keys::UP);
    }
}

TEST(parse_input, a_string_sequence_treats_an_embedded_esc_as_payload)
{
    // ESC ends CSI parameters but remains payload unless it begins ST in a string.
    ASSERT_EQ(parse("\033]0;abc\033[A").kind, PK::Incomplete);
    ASSERT_EQ(parse("\033]52;c;AAA\033[<64;1;1MAAA").kind, PK::Incomplete);

    expect_dropped_whole("\033]0;abc\033[A\a");
    expect_dropped_whole("\033P q \033[<64;1;1M more\033\\");
    expect_dropped_whole("\033]0;abc\033\\");
}

TEST(parse_input, grammar_properties_hold_over_every_short_byte_string)
{
    // Check parser invariants over every string of up to four bytes from an alphabet that reaches
    // every grammar branch.
    const char alphabet[] = { '\033', '[', ']', 'O',  'M',  '<', ';',  ':', '0',    '1',   'A',
                              'u',    '~', 'q', '\a', '\\', 'P', '\0', ' ', '\xC3', '\xA9' };
    const auto same_event = [](const terminal::InputEvent &a, const terminal::InputEvent &b)
    {
        return a.type == b.type && a.key.key == b.key.key && a.key.modifiers == b.key.modifiers &&
               a.key.kind == b.key.kind && a.key.text == b.key.text && a.key.base == b.key.base &&
               a.mouse.button == b.mouse.button && a.mouse.kind == b.mouse.kind &&
               a.mouse.modifiers == b.mouse.modifiers && a.mouse.x == b.mouse.x && a.mouse.y == b.mouse.y &&
               a.x == b.x && a.y == b.y;
    };

    // clang-tidy rejects a recursive lambda here.
    std::vector<std::string> stack = { std::string() };
    while (!stack.empty())
    {
        const std::string s = stack.back();
        stack.pop_back();
        const terminal::detail::ParseResult r = parse(s);

        // Over-consumption would underflow the reader's buffer compaction, and a complete event
        // that consumes nothing would keep its loop from ending.
        ASSERT_TRUE(r.consumed >= 0);
        ASSERT_TRUE(r.consumed <= static_cast<int>(s.size()));
        ASSERT_EQ(r.kind == PK::Incomplete, r.consumed == 0);

        if (r.kind != PK::Incomplete)
        {
            for (char extra : alphabet)
            {
                const terminal::detail::ParseResult r2 = parse(s + extra);
                ASSERT_EQ(r2.kind, r.kind);
                ASSERT_EQ(r2.consumed, r.consumed);
                ASSERT_TRUE(same_event(r2.event, r.event));
            }
        }
        if (s.size() < 4)
        {
            for (char c : alphabet)
            {
                stack.push_back(s + c);
            }
        }
    }
}
