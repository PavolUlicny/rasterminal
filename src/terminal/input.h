#pragma once

// Stateless terminal input grammar: bytes to key, mouse and reply events. src/terminal/input_reader.h
// owns buffering and timing.

#include <chrono>
#include <cstdint>

namespace terminal
{
    // Bits of KeyEvent::modifiers and MouseEvent::modifiers.
    enum class Modifier : uint8_t
    {
        Shift = 1,
        Alt = 2,
        Ctrl = 4,
        Super = 8,
        CapsLock = 16,
        NumLock = 32,
    };

    [[nodiscard]] constexpr uint8_t modifier_bit(Modifier modifier) noexcept
    {
        return static_cast<uint8_t>(modifier);
    }

    // Keys that are not characters, above the Unicode range so that a key is one integer.
    namespace keys
    {
        inline constexpr uint32_t ESC = 0x110000;
        inline constexpr uint32_t ENTER = 0x110001;
        inline constexpr uint32_t TAB = 0x110002;
        inline constexpr uint32_t BACKSPACE = 0x110003;
        inline constexpr uint32_t INSERT = 0x110004;
        // Not DELETE, which windows.h defines as a macro.
        inline constexpr uint32_t DEL = 0x110005;
        inline constexpr uint32_t HOME = 0x110006;
        inline constexpr uint32_t END = 0x110007;
        inline constexpr uint32_t PAGE_UP = 0x110008;
        inline constexpr uint32_t PAGE_DOWN = 0x110009;
        inline constexpr uint32_t UP = 0x11000A;
        inline constexpr uint32_t DOWN = 0x11000B;
        inline constexpr uint32_t LEFT = 0x11000C;
        inline constexpr uint32_t RIGHT = 0x11000D;
        // F1 + n - 1 is Fn.
        inline constexpr uint32_t F1 = 0x110010;
        inline constexpr uint32_t F12 = F1 + 11;
    } // namespace keys

    enum class KeyKind : uint8_t
    {
        Press,
        Repeat,
        Release,
    };

    // No text or no base-layout key. U+0000 is neither.
    inline constexpr uint32_t NO_CODE_POINT = 0;

    struct KeyEvent
    {
        // A code point for a character key, lowercase for letters unless the terminal reports
        // otherwise, or one of keys::.
        uint32_t key = 0;
        uint8_t modifiers = 0;
        KeyKind kind = KeyKind::Press;
        // The one code point the key types. Release events and control chords carry none.
        uint32_t text = NO_CODE_POINT;
        // The key at the same place on the PC-101 layout (kitty's alternate keys), for Ctrl chords
        // on non-Latin layouts.
        uint32_t base = NO_CODE_POINT;
        // The bytes the key types, outside any escape sequence. A terminal that reports every
        // key as an escape code (kitty flag 8) sends no key this way.
        bool plain = false;
    };

    enum class MouseButton : uint8_t
    {
        None,
        Left,
        Middle,
        Right,
        WheelUp,
        WheelDown,
        WheelLeft,
        WheelRight,
    };

    enum class MouseKind : uint8_t
    {
        Press,
        Release,
        Drag,
        Wheel,
    };

    struct MouseEvent
    {
        // A drag names the held button; None is motion with no button held, which button-event
        // tracking (mode 1002) never reports. A release can be None when the terminal does not
        // say which button it was.
        MouseButton button = MouseButton::None;
        MouseKind kind = MouseKind::Press;
        uint8_t modifiers = 0; // Shift, Alt and Ctrl only
        // 1-based cells, or with pixels (mode 1016) 1-based pixels from the text area's top left.
        uint32_t x = 0;
        uint32_t y = 0;
        bool pixels = false;
    };

    struct InputEvent
    {
        enum class Type : uint8_t
        {
            None,
            Key,
            Mouse,
            // XTWINOPS cell size; x/y carry pixel width/height.
            CellSize,
            // XTSMGRAPHICS sixel limit; x/y carry maximum width/height.
            SixelGeometry,
            // The kitty keyboard flags in effect; x carries them.
            KeyboardFlags,
            // The answers to CSI 5 n, CSI c and CSI > c: everything sent before the question has
            // been read.
            Status,
            DeviceAttributes,
            SecondaryDeviceAttributes,
            // The terminal's window lost focus (mode 1004).
            FocusOut,
            // The input hung up or failed; no event follows.
            Closed,
        } type = Type::None;

        KeyEvent key;     // valid when type == Key
        MouseEvent mouse; // valid when type == Mouse
        int x = 0, y = 0; // sizes for CellSize and SixelGeometry, flags for KeyboardFlags
        // When its last byte came. parse_input leaves it to the InputReader.
        std::chrono::steady_clock::time_point at;
    };

    namespace detail
    {
        // Lock state is not part of a chord.
        inline constexpr uint8_t LOCK_MODIFIERS = modifier_bit(Modifier::CapsLock) | modifier_bit(Modifier::NumLock);

        // Ctrl plus one letter, matched on the base-layout key when the key is not ASCII.
        constexpr bool is_ctrl_chord(const KeyEvent &event, uint32_t letter)
        {
            const uint32_t pressed = event.key < 0x80 ? event.key : event.base;
            return event.kind != KeyKind::Release &&
                   (event.modifiers & ~static_cast<unsigned>(LOCK_MODIFIERS)) == modifier_bit(Modifier::Ctrl) &&
                   pressed == letter;
        }
    } // namespace detail

    // Ctrl+C and Ctrl+Z under the kitty keyboard flags, where they arrive as keys instead of
    // signals. The app quits or suspends on them whatever the bindings say.
    [[nodiscard]] inline bool is_interrupt(const KeyEvent &event) noexcept
    {
        return detail::is_ctrl_chord(event, 'c');
    }

    [[nodiscard]] inline bool is_suspend(const KeyEvent &event) noexcept
    {
        return detail::is_ctrl_chord(event, 'z');
    }

    namespace detail
    {
        // ECMA-48 CSI final byte.
        constexpr bool is_csi_final(char c)
        {
            const auto u = static_cast<unsigned char>(c);
            return u >= 0x40 && u <= 0x7E;
        }

        // Numeric parameters and separators; private markers are handled at the prefix.
        constexpr bool is_csi_param(char c)
        {
            return (c >= '0' && c <= '9') || c == ';';
        }

        // CSI scan result: terminator, embedded-ESC boundary, or incomplete input.
        struct Scan
        {
            enum class Kind : std::uint8_t
            {
                Final,
                Boundary,
                Incomplete,
            } kind = Kind::Incomplete;
            int index = 0;
        };

        // Centralize the boundary rule so truncated CSI cannot consume the next sequence.
        inline Scan scan_to_csi_final(const char *buf, int len, int from)
        {
            for (int i = from; i < len; i++)
            {
                if (buf[i] == '\033')
                {
                    return Scan{ Scan::Kind::Boundary, i };
                }
                if (is_csi_final(buf[i]))
                {
                    return Scan{ Scan::Kind::Final, i };
                }
            }
            return Scan{};
        }

        // OSC, DCS, SOS, PM, and APC end at BEL or ST, not a CSI final.
        constexpr bool is_string_introducer(char c)
        {
            return c == ']' || c == 'P' || c == 'X' || c == '^' || c == '_';
        }

        // A sanity ceiling for cells and pixels alike, far above any window.
        constexpr int MAX_MOUSE_COORD = 65535;

        // SGR mouse encodes the button and flags in one byte.
        constexpr int MAX_SGR_BUTTON = 255;

        // Bound parameter accumulation before signed overflow.
        constexpr int MAX_CSI_PARAM_VALUE = 1000000;

        // Shared sanity bound for startup and resize cell-size parsing.
        constexpr int MAX_CELL_REPORT_PX = 1000;

        // X10 has three opaque payload bytes; consume by count, even across ESC.
        constexpr int X10_PAYLOAD_BYTES = 3;

        constexpr uint32_t MAX_CODE_POINT = 0x10FFFF;

        // What a key may type: no C0 or C1 control, no DEL, no surrogate.
        constexpr bool is_text_code_point(uint32_t cp)
        {
            return cp >= 0x20 && (cp < 0x7F || cp > 0x9F) && (cp < 0xD800 || cp > 0xDFFF) && cp <= MAX_CODE_POINT;
        }

        // One front-of-buffer decision: event, ignored input, or incomplete prefix.
        struct ParseResult
        {
            enum class Kind : std::uint8_t
            {
                Complete,
                Drop,
                Incomplete,
            } kind = Kind::Incomplete;
            int consumed = 0;
            InputEvent event;
        };

        inline ParseResult parse_complete(int consumed, const InputEvent &ev)
        {
            ParseResult r;
            r.kind = ParseResult::Kind::Complete;
            r.consumed = consumed;
            r.event = ev;
            return r;
        }

        inline ParseResult parse_drop(int consumed)
        {
            ParseResult r;
            r.kind = ParseResult::Kind::Drop;
            r.consumed = consumed;
            return r;
        }

        inline ParseResult parse_incomplete()
        {
            return ParseResult{};
        }

        inline ParseResult parse_key(int consumed, const KeyEvent &key)
        {
            InputEvent ev;
            ev.type = InputEvent::Type::Key;
            ev.key = key;
            return parse_complete(consumed, ev);
        }

        // A legacy key from one byte below 0x80 other than ESC. Control bytes are Ctrl plus the
        // key that types them, except Tab, Enter and Backspace (both of its bytes).
        constexpr KeyEvent legacy_ascii_key(unsigned char byte)
        {
            constexpr uint8_t ctrl = modifier_bit(Modifier::Ctrl);
            switch (byte)
            {
            case 0x00:
                return KeyEvent{ ' ', ctrl };
            case 0x08:
            case 0x7F:
                return KeyEvent{ keys::BACKSPACE };
            case 0x09:
                return KeyEvent{ keys::TAB };
            case 0x0D:
                return KeyEvent{ keys::ENTER };
            default:
                break;
            }
            if (byte < 0x20)
            {
                // 0x01 to 0x1A are Ctrl+a to Ctrl+z; 0x1C to 0x1F are Ctrl+\ ] ^ _.
                return KeyEvent{ byte <= 0x1A ? byte + 0x60U : byte + 0x40U, ctrl };
            }
            if (byte >= 'A' && byte <= 'Z')
            {
                return KeyEvent{ byte + 0x20U, modifier_bit(Modifier::Shift), KeyKind::Press, byte };
            }
            return KeyEvent{ byte, 0, KeyKind::Press, byte };
        }

        // A legacy key: one byte below 0x80 or one UTF-8 character. Invalid and overlong UTF-8 is
        // dropped a byte at a time; a sequence cut short by the buffer end is Incomplete.
        inline ParseResult parse_legacy_key(const char *buf, int len)
        {
            const auto plain = [](int consumed, KeyEvent key)
            {
                key.plain = true;
                return parse_key(consumed, key);
            };
            const auto lead = static_cast<unsigned char>(buf[0]);
            if (lead < 0x80)
            {
                return plain(1, legacy_ascii_key(lead));
            }
            // RFC 3629: the second byte's range excludes overlong forms, surrogates and code
            // points above U+10FFFF.
            int continuation = 0;
            uint32_t cp = 0;
            unsigned char low = 0x80;
            unsigned char high = 0xBF;
            if (lead >= 0xC2 && lead <= 0xDF)
            {
                continuation = 1;
                cp = lead & 0x1FU;
            }
            else if (lead >= 0xE0 && lead <= 0xEF)
            {
                continuation = 2;
                cp = lead & 0x0FU;
                low = lead == 0xE0 ? 0xA0 : 0x80;
                high = lead == 0xED ? 0x9F : 0xBF;
            }
            else if (lead >= 0xF0 && lead <= 0xF4)
            {
                continuation = 3;
                cp = lead & 0x07U;
                low = lead == 0xF0 ? 0x90 : 0x80;
                high = lead == 0xF4 ? 0x8F : 0xBF;
            }
            else
            {
                return parse_drop(1); // a continuation byte or a lead no character uses
            }
            for (int i = 1; i <= continuation; i++)
            {
                if (i >= len)
                {
                    return parse_incomplete();
                }
                const auto next = static_cast<unsigned char>(buf[i]);
                if (next < (i == 1 ? low : 0x80) || next > (i == 1 ? high : 0xBF))
                {
                    return parse_drop(1);
                }
                cp = (cp << 6U) | (next & 0x3FU);
            }
            if (!is_text_code_point(cp))
            {
                return parse_drop(continuation + 1); // a C1 control
            }
            return plain(continuation + 1, KeyEvent{ cp, 0, KeyKind::Press, cp });
        }

        // Legacy Alt: ESC, then the key's own bytes. When those do not form a key only the ESC is
        // dropped, and the rest parses alone.
        inline ParseResult parse_alt_key(const char *buf, int len)
        {
            ParseResult r = parse_legacy_key(buf + 1, len - 1);
            if (r.kind == ParseResult::Kind::Incomplete)
            {
                return r;
            }
            if (r.kind == ParseResult::Kind::Drop)
            {
                return parse_drop(1);
            }
            r.consumed++;
            r.event.key.modifiers |= modifier_bit(Modifier::Alt);
            return r;
        }

        // The final byte of SS3 keys and of the CSI 1;<mod> forms.
        constexpr uint32_t key_for_final(char c)
        {
            switch (c)
            {
            case 'A':
                return keys::UP;
            case 'B':
                return keys::DOWN;
            case 'C':
                return keys::RIGHT;
            case 'D':
                return keys::LEFT;
            case 'H':
                return keys::HOME;
            case 'F':
                return keys::END;
            case 'P':
                return keys::F1;
            case 'Q':
                return keys::F1 + 1;
            case 'R':
                return keys::F1 + 2;
            case 'S':
                return keys::F1 + 3;
            default:
                return 0;
            }
        }

        // The number of a CSI <n>~ key. Home and End have two numbers each across terminals.
        constexpr uint32_t key_for_tilde(uint32_t n)
        {
            switch (n)
            {
            case 1:
            case 7:
                return keys::HOME;
            case 2:
                return keys::INSERT;
            case 3:
                return keys::DEL;
            case 4:
            case 8:
                return keys::END;
            case 5:
                return keys::PAGE_UP;
            case 6:
                return keys::PAGE_DOWN;
            default:
                break;
            }
            if (n >= 11 && n <= 15)
            {
                return keys::F1 + (n - 11); // F1 to F5
            }
            if (n >= 17 && n <= 21)
            {
                return keys::F1 + 5 + (n - 17); // F6 to F10
            }
            if (n == 23 || n == 24)
            {
                return keys::F1 + 10 + (n - 23); // F11 and F12
            }
            return 0;
        }

        // Kitty's private-use key codes ("Functional key definitions"): KP_0 to KP_DELETE map
        // to the keys they stand for, the rest of the range is dropped.
        constexpr uint32_t KITTY_PRIVATE_FIRST = 57344;
        constexpr uint32_t KITTY_PRIVATE_LAST = 63743;
        constexpr uint32_t KITTY_KEYPAD_FIRST = 57399;
        inline constexpr uint32_t KITTY_KEYPAD[] = {
            '0',        '1',       '2',          '3',         '4',      '5',        '6',           '7',
            '8',        '9',       '.',          '/',         '*',      '-',        '+',           keys::ENTER,
            '=',        ',',       keys::LEFT,   keys::RIGHT, keys::UP, keys::DOWN, keys::PAGE_UP, keys::PAGE_DOWN,
            keys::HOME, keys::END, keys::INSERT, keys::DEL,
        };
        constexpr uint32_t KITTY_KEYPAD_LAST = 57426;
        static_assert(sizeof KITTY_KEYPAD / sizeof KITTY_KEYPAD[0] == KITTY_KEYPAD_LAST - KITTY_KEYPAD_FIRST + 1);

        // A kitty unicode-key-code as a key, or 0 for one this grammar drops.
        constexpr uint32_t key_for_kitty_code(uint32_t code)
        {
            switch (code)
            {
            case 9:
                return keys::TAB;
            case 13:
                return keys::ENTER;
            case 27:
                return keys::ESC;
            case 127:
                return keys::BACKSPACE;
            default:
                break;
            }
            if (code >= KITTY_KEYPAD_FIRST && code <= KITTY_KEYPAD_LAST)
            {
                return KITTY_KEYPAD[code - KITTY_KEYPAD_FIRST];
            }
            if (code >= KITTY_PRIVATE_FIRST && code <= KITTY_PRIVATE_LAST)
            {
                return 0; // F13 and up, media, lock and modifier keys
            }
            return is_text_code_point(code) ? code : 0;
        }

        // The parameters of a key CSI: ';' fields of ':' subfields, each empty or decimal.
        struct KeyParams
        {
            static constexpr int FIELDS = 3;
            static constexpr int SUBFIELDS = 3;
            uint32_t value[FIELDS][SUBFIELDS] = {};
            bool given[FIELDS][SUBFIELDS] = {};
            int subfields[FIELDS] = {};
            int fields = 0; // 0 for an empty parameter string
        };

        // False for any other byte, a value above U+10FFFF, or more fields or subfields than
        // KeyParams holds.
        inline bool parse_key_params(const char *buf, int from, int to, KeyParams &out)
        {
            out = KeyParams{};
            if (from >= to)
            {
                return true;
            }
            int field = 0;
            int sub = 0;
            out.fields = 1;
            out.subfields[0] = 1;
            for (int i = from; i < to; i++)
            {
                const char c = buf[i];
                if (c == ';')
                {
                    if (++field >= KeyParams::FIELDS)
                    {
                        return false;
                    }
                    sub = 0;
                    out.fields = field + 1;
                    out.subfields[field] = 1;
                    continue;
                }
                if (c == ':')
                {
                    if (++sub >= KeyParams::SUBFIELDS)
                    {
                        return false;
                    }
                    out.subfields[field] = sub + 1;
                    continue;
                }
                if (c < '0' || c > '9')
                {
                    return false;
                }
                // The previous value is at most MAX_CODE_POINT, so this cannot overflow.
                uint32_t &v = out.value[field][sub];
                v = (v * 10U) + static_cast<uint32_t>(c - '0');
                out.given[field][sub] = true;
                if (v > MAX_CODE_POINT)
                {
                    return false;
                }
            }
            return true;
        }

        // The second field, modifiers[:event], as kitty and xterm encode it: 1 + bits, empty
        // meaning 1, and event 1 press, 2 repeat, 3 release. Kitty's hyper (16) and meta (32)
        // have no bit here and are ignored; its lock bits (64, 128) move down to ours.
        inline bool decode_modifiers(const KeyParams &params, KeyEvent &out)
        {
            const uint32_t encoded = params.given[1][0] ? params.value[1][0] : 1;
            const uint32_t event = params.given[1][1] ? params.value[1][1] : 1;
            if (params.subfields[1] > 2 || encoded < 1 || encoded > 256 || event < 1 || event > 3)
            {
                return false;
            }
            const uint32_t wire = encoded - 1;
            out.modifiers = static_cast<uint8_t>((wire & 0x0FU) | ((wire >> 2U) & 0x30U));
            out.kind = static_cast<KeyKind>(event - 1);
            return true;
        }

        // CSI 1;<mod>[:event] A..D H F P..S, or the bare final. F3's CSI R form needs its
        // modifiers, which is the only way xterm sends it.
        inline bool decode_letter_key(char final_byte, const KeyParams &params, KeyEvent &out)
        {
            out.key = key_for_final(final_byte);
            if (out.key == 0 || params.fields > 2 || params.subfields[0] > 1 ||
                (params.given[0][0] && params.value[0][0] != 1) || (final_byte == 'R' && params.fields != 2))
            {
                return false;
            }
            return decode_modifiers(params, out);
        }

        // CSI <n>[;<mod>[:event]] ~
        inline bool decode_tilde_key(const KeyParams &params, KeyEvent &out)
        {
            if (params.fields < 1 || params.fields > 2 || params.subfields[0] != 1 || !params.given[0][0])
            {
                return false;
            }
            out.key = key_for_tilde(params.value[0][0]);
            return out.key != 0 && decode_modifiers(params, out);
        }

        // Kitty: CSI code[:shifted[:base]] ; mods[:event] ; text u. Text holds one code point;
        // a key typing several is dropped, since its first alone would match the wrong binding.
        inline bool decode_kitty_key(const KeyParams &params, KeyEvent &out)
        {
            if (!params.given[0][0] || params.subfields[2] > 1 || !decode_modifiers(params, out))
            {
                return false;
            }
            const auto absent_or_text = [](uint32_t cp) { return cp == NO_CODE_POINT || is_text_code_point(cp); };
            out.base = params.value[0][2];
            out.text = params.value[2][0];
            if (!absent_or_text(params.value[0][1]) || !absent_or_text(out.base) || !absent_or_text(out.text))
            {
                return false;
            }
            const uint32_t code = params.value[0][0];
            // Code 0 is text with no key behind it ("Text as code points").
            out.key = code == 0 ? out.text : key_for_kitty_code(code);
            if (out.kind == KeyKind::Release)
            {
                out.text = NO_CODE_POINT;
            }
            return out.key != 0;
        }

        // Parse strict XTWINOPS `6;<height>;<width>` for startup and resize paths.
        inline bool parse_cell_size_body(const char *buf, int from, int to, int &w, int &h)
        {
            int nums[3] = {};
            bool given[3] = {};
            int ni = 0;
            for (int i = from; i < to; i++)
            {
                const char d = buf[i];
                if (d == ';')
                {
                    if (ni >= 2)
                    {
                        return false; // a fourth parameter
                    }
                    ni++;
                    continue;
                }
                if (!is_csi_param(d))
                {
                    return false;
                }
                nums[ni] = (nums[ni] * 10) + (d - '0');
                given[ni] = true;
                if (nums[ni] > MAX_CSI_PARAM_VALUE)
                {
                    return false; // bounds the multiply, like the SGR arm
                }
            }
            if (ni != 2 || !given[0] || !given[1] || !given[2] || nums[0] != 6)
            {
                return false;
            }
            if (nums[1] < 1 || nums[1] > MAX_CELL_REPORT_PX || nums[2] < 1 || nums[2] > MAX_CELL_REPORT_PX)
            {
                return false;
            }
            w = nums[2];
            h = nums[1];
            return true;
        }

        // Decode the XTWINOPS reply to a resize-time cell-size request.
        inline ParseResult parse_cell_size_report(const char *buf, int fin)
        {
            const int consumed = fin + 1;
            int w = 0;
            int h = 0;
            if (!parse_cell_size_body(buf, 2, fin, w, h))
            {
                return parse_drop(consumed);
            }
            InputEvent ev;
            ev.type = InputEvent::Type::CellSize;
            ev.x = w;
            ev.y = h;
            return parse_complete(consumed, ev);
        }

        // Parse strict successful XTSMGRAPHICS `?2;0;<width>;<height>` replies.
        inline bool parse_sixel_geometry_body(const char *buf, int from, int to, int &w, int &h)
        {
            if (from >= to || buf[from] != '?')
            {
                return false;
            }
            int nums[4] = {};
            bool given[4] = {};
            int ni = 0;
            for (int i = from + 1; i < to; i++)
            {
                const char d = buf[i];
                if (d == ';')
                {
                    if (ni >= 3)
                    {
                        return false; // a fifth parameter
                    }
                    ni++;
                    continue;
                }
                if (!is_csi_param(d))
                {
                    return false;
                }
                nums[ni] = (nums[ni] * 10) + (d - '0');
                given[ni] = true;
                if (nums[ni] > MAX_CSI_PARAM_VALUE)
                {
                    return false; // bounds the multiply, like the SGR arm
                }
            }
            if (ni != 3 || !given[0] || !given[1] || !given[2] || !given[3] || nums[0] != 2 || nums[1] != 0)
            {
                return false;
            }
            if (nums[2] < 1 || nums[3] < 1)
            {
                return false;
            }
            w = nums[2];
            h = nums[3];
            return true;
        }

        // Parse strict successful XTSMGRAPHICS `?1;0;<registers>` replies, the sixel colour
        // register count. Only the startup batch asks for it.
        inline bool parse_sixel_registers_body(const char *buf, int from, int to, int &registers)
        {
            if (from >= to || buf[from] != '?')
            {
                return false;
            }
            int nums[3] = {};
            bool given[3] = {};
            int ni = 0;
            for (int i = from + 1; i < to; i++)
            {
                const char d = buf[i];
                if (d == ';')
                {
                    if (ni >= 2)
                    {
                        return false; // a fourth parameter
                    }
                    ni++;
                    continue;
                }
                if (!is_csi_param(d))
                {
                    return false;
                }
                nums[ni] = (nums[ni] * 10) + (d - '0');
                given[ni] = true;
                if (nums[ni] > MAX_CSI_PARAM_VALUE)
                {
                    return false; // bounds the multiply, like the SGR arm
                }
            }
            if (ni != 2 || !given[0] || !given[1] || !given[2] || nums[0] != 1 || nums[1] != 0 || nums[2] < 1)
            {
                return false;
            }
            registers = nums[2];
            return true;
        }

        // Decode the resize-time XTSMGRAPHICS geometry reply.
        inline ParseResult parse_sixel_geometry_report(const char *buf, int fin)
        {
            const int consumed = fin + 1;
            int w = 0;
            int h = 0;
            if (!parse_sixel_geometry_body(buf, 2, fin, w, h))
            {
                return parse_drop(consumed);
            }
            InputEvent ev;
            ev.type = InputEvent::Type::SixelGeometry;
            ev.x = w;
            ev.y = h;
            return parse_complete(consumed, ev);
        }

        // The kitty keyboard flags reply, `?<flags>`.
        inline ParseResult parse_keyboard_flags_report(const char *buf, int fin)
        {
            const int consumed = fin + 1;
            int flags = 0;
            if (fin <= 3)
            {
                return parse_drop(consumed);
            }
            for (int i = 3; i < fin; i++)
            {
                if (buf[i] < '0' || buf[i] > '9')
                {
                    return parse_drop(consumed);
                }
                flags = (flags * 10) + (buf[i] - '0');
                if (flags > MAX_CSI_PARAM_VALUE)
                {
                    return parse_drop(consumed); // bounds the multiply, like the SGR arm
                }
            }
            InputEvent ev;
            ev.type = InputEvent::Type::KeyboardFlags;
            ev.x = flags;
            return parse_complete(consumed, ev);
        }

        // Find the end of an overlong sequence without decoding it. String payload ESCs
        // are not boundaries: swallowing interleaved input is safer than dispatching payload.
        inline int skip_scan(const char *buf, int len)
        {
            if (len < 2)
            {
                return 0; // no introducer to read the family from
            }
            // The retained introducer identifies the terminator family.
            const bool string_seq = is_string_introducer(buf[1]);
            const bool bel_terminates = buf[1] == ']';
            for (int i = 2; i < len; i++)
            {
                if (!string_seq)
                {
                    // ESC cannot be a CSI/SS3 parameter; leave it for the next parse.
                    if (buf[i] == '\033')
                    {
                        return i;
                    }
                    if (is_csi_final(buf[i]))
                    {
                        return i + 1;
                    }
                    continue;
                }
                if (bel_terminates && buf[i] == '\a')
                {
                    return i + 1;
                }
                if (buf[i] == '\033')
                {
                    if (i + 1 >= len)
                    {
                        return 0; // ST's second byte has not arrived yet
                    }
                    if (buf[i + 1] == '\\')
                    {
                        return i + 2; // ST: both bytes are ours
                    }
                    // An ESC not followed by '\\' remains string payload.
                }
            }
            return 0;
        }

        // A CSI that the generic scan ended at fin: a key or a reply.
        inline ParseResult parse_csi(const char *buf, int fin)
        {
            const int consumed = fin + 1;
            const char final_byte = buf[fin];
            if (final_byte == 't')
            {
                return parse_cell_size_report(buf, fin);
            }
            if (final_byte == 'S' && buf[2] == '?')
            {
                return parse_sixel_geometry_report(buf, fin);
            }
            if (final_byte == 'u' && buf[2] == '?')
            {
                return parse_keyboard_flags_report(buf, fin);
            }
            // The operating status, good or not. CSI ? 997 ; 1 n comes unasked, on a color change.
            if (fin == 3 && final_byte == 'n' && (buf[2] == '0' || buf[2] == '3'))
            {
                InputEvent ev;
                ev.type = InputEvent::Type::Status;
                return parse_complete(consumed, ev);
            }
            // Device attributes. rxvt sends CSI c for Shift+Right.
            if (final_byte == 'c' && (buf[2] == '?' || buf[2] == '>'))
            {
                InputEvent ev;
                ev.type =
                    buf[2] == '?' ? InputEvent::Type::DeviceAttributes : InputEvent::Type::SecondaryDeviceAttributes;
                return parse_complete(consumed, ev);
            }
            // Focus reports (mode 1004); focus in needs nothing.
            if (fin == 2 && final_byte == 'O')
            {
                InputEvent ev;
                ev.type = InputEvent::Type::FocusOut;
                return parse_complete(consumed, ev);
            }
            if (fin == 2 && final_byte == 'I')
            {
                return parse_drop(consumed);
            }
            KeyParams params;
            if (!parse_key_params(buf, 2, fin, params))
            {
                return parse_drop(consumed); // a private marker, an intermediate byte or an overflow
            }
            KeyEvent key;
            bool ok = false;
            switch (final_byte)
            {
            case 'u':
                ok = decode_kitty_key(params, key);
                break;
            case '~':
                ok = decode_tilde_key(params, key);
                break;
            case 'Z':
                // Legacy Shift+Tab.
                key = KeyEvent{ keys::TAB, modifier_bit(Modifier::Shift) };
                ok = params.fields == 0;
                break;
            default:
                ok = decode_letter_key(final_byte, params, key);
                break;
            }
            return ok ? parse_key(consumed, key) : parse_drop(consumed);
        }

        // SGR mouse: locate the terminator before validating the body, so malformed
        // reports are dropped whole instead of leaking bytes as keypresses.
        inline ParseResult parse_sgr_mouse(const char *buf, int len)
        {
            const Scan s = scan_to_csi_final(buf, len, 3);
            if (s.kind == Scan::Kind::Incomplete)
            {
                return parse_incomplete();
            }
            if (s.kind == Scan::Kind::Boundary)
            {
                return parse_drop(s.index);
            }
            const int consumed = s.index + 1;
            const char fin = buf[s.index];
            if (fin != 'M' && fin != 'm')
            {
                return parse_drop(consumed); // a CSI, but not a mouse report
            }

            // Require exactly button, x, and y; never repair malformed drag origins.
            int nums[3] = {};
            bool given[3] = {};
            int ni = 0;
            for (int i = 3; i < s.index; i++)
            {
                const char d = buf[i];
                if (d == ';')
                {
                    if (ni >= 2)
                    {
                        return parse_drop(consumed); // a fourth parameter
                    }
                    ni++;
                    continue;
                }
                if (!is_csi_param(d)) // the ';' case is already handled, so: a digit
                {
                    return parse_drop(consumed);
                }
                // The previous value is bounded, so this multiply cannot overflow.
                nums[ni] = (nums[ni] * 10) + (d - '0');
                given[ni] = true;
                if (nums[ni] > MAX_CSI_PARAM_VALUE)
                {
                    return parse_drop(consumed);
                }
            }
            if (ni != 2 || !given[0] || !given[1] || !given[2])
            {
                return parse_drop(consumed); // short of its three parameters
            }
            // SGR coordinates are 1-based; reject impossible drag origins.
            if (nums[1] < 1 || nums[2] < 1 || nums[1] > MAX_MOUSE_COORD || nums[2] > MAX_MOUSE_COORD ||
                nums[0] > MAX_SGR_BUTTON)
            {
                return parse_drop(consumed);
            }

            // xterm's button value: low bits the button, +4 Shift, +8 Alt (xterm's Meta),
            // +16 Ctrl, +32 motion, +64 wheel, +128 buttons 8 to 11.
            const auto flags = static_cast<unsigned int>(nums[0]);
            if ((flags & 128U) != 0U)
            {
                return parse_drop(consumed); // extra buttons: nothing is bound to them
            }
            const unsigned int low = flags & 3U;
            const bool press = fin == 'M';
            InputEvent ev;
            ev.type = InputEvent::Type::Mouse;
            MouseEvent &mouse = ev.mouse;
            mouse.modifiers = static_cast<uint8_t>((flags >> 2U) & 7U);
            mouse.x = static_cast<uint32_t>(nums[1]);
            mouse.y = static_cast<uint32_t>(nums[2]);
            const MouseButton held = low == 3U ? MouseButton::None : static_cast<MouseButton>(low + 1U);
            if ((flags & 64U) != 0U)
            {
                // Wheel events have no release form.
                if (!press)
                {
                    return parse_drop(consumed);
                }
                mouse.kind = MouseKind::Wheel;
                mouse.button = static_cast<MouseButton>(static_cast<unsigned int>(MouseButton::WheelUp) + low);
            }
            else if ((flags & 32U) != 0U)
            {
                if (!press)
                {
                    return parse_drop(consumed); // motion flag on a release
                }
                mouse.kind = MouseKind::Drag;
                mouse.button = held;
            }
            else if (press)
            {
                if (held == MouseButton::None)
                {
                    return parse_drop(consumed); // a press must name a button
                }
                mouse.kind = MouseKind::Press;
                mouse.button = held;
            }
            else
            {
                mouse.kind = MouseKind::Release;
                mouse.button = held;
            }
            return parse_complete(consumed, ev);
        }

        // SS3: one final byte. Parameter bytes signal a non-standard extended form, which must
        // be consumed whole to avoid leaking its tail.
        inline ParseResult parse_ss3(const char *buf, int len)
        {
            if (len < 3)
            {
                return parse_incomplete();
            }
            if (buf[2] == '\033')
            {
                // Preserve the introducer of a following sequence.
                return parse_drop(2);
            }
            if (is_csi_param(buf[2]))
            {
                // Extended SS3 accepts only parameter bytes before its final.
                for (int i = 3; i < len; i++)
                {
                    if (is_csi_param(buf[i]))
                    {
                        continue;
                    }
                    return parse_drop(is_csi_final(buf[i]) ? i + 1 : i);
                }
                return parse_incomplete();
            }
            const uint32_t key = key_for_final(buf[2]);
            return key == 0 ? parse_drop(3) : parse_key(3, KeyEvent{ key });
        }

        // Parse one complete front-of-buffer sequence or request more bytes.
        inline ParseResult parse_input(const char *buf, int len)
        {
            if (len <= 0)
            {
                return parse_incomplete();
            }
            if (buf[0] != '\033')
            {
                return parse_legacy_key(buf, len);
            }
            if (len < 2)
            {
                return parse_incomplete(); // a lone ESC so far; the reader times it out into Esc
            }
            if (buf[1] == 'O')
            {
                return parse_ss3(buf, len);
            }

            // String sequences end at ST; OSC also accepts BEL.
            if (is_string_introducer(buf[1]))
            {
                // BEL is payload outside OSC.
                const bool bel_terminates = buf[1] == ']';
                for (int i = 2; i < len; i++)
                {
                    if (bel_terminates && buf[i] == '\a')
                    {
                        return parse_drop(i + 1);
                    }
                    if (buf[i] == '\033')
                    {
                        if (i + 1 >= len)
                        {
                            return parse_incomplete(); // wait for ST's second byte
                        }
                        if (buf[i + 1] == '\\')
                        {
                            return parse_drop(i + 2); // ST: both bytes are ours
                        }
                        // An ESC not followed by '\\' remains payload; ending here could
                        // dispatch the rest of a terminal reply as user input.
                    }
                }
                return parse_incomplete();
            }

            if (buf[1] == '\033')
            {
                // Drop only the alt prefix so ESC-prefixed arrows remain intact.
                return parse_drop(1);
            }
            if (buf[1] != '[')
            {
                return parse_alt_key(buf, len);
            }
            if (len < 3)
            {
                return parse_incomplete();
            }

            if (buf[2] == '<')
            {
                return parse_sgr_mouse(buf, len);
            }

            // Drop legacy X10 mouse reports by their fixed three-byte payload.
            if (buf[2] == 'M')
            {
                // ESC is a valid wrapped X10 coordinate, so no boundary rule applies.
                const int total = 3 + X10_PAYLOAD_BYTES;
                return len < total ? parse_incomplete() : parse_drop(total);
            }

            // Linux virtual console F1-F5: \033[[A .. \033[[E.
            if (buf[2] == '[')
            {
                if (len < 4)
                {
                    return parse_incomplete();
                }
                // A truncated form must not consume the next sequence introducer.
                // Consume any other trailing byte because \033[[ starts no valid sequence.
                return parse_drop(buf[3] == '\033' ? 3 : 4);
            }

            const Scan s = scan_to_csi_final(buf, len, 2);
            if (s.kind == Scan::Kind::Incomplete)
            {
                return parse_incomplete();
            }
            if (s.kind == Scan::Kind::Boundary)
            {
                return parse_drop(s.index);
            }
            return parse_csi(buf, s.index);
        }
    } // namespace detail
} // namespace terminal
