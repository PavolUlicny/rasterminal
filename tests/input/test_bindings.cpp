#include "tests/test.h"
#include "tests/input_test_util.h"
#include "src/input/bindings.h"
#include "src/terminal/input.h"

#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace
{
    using input::Key;
    using input::Layer;
    using input::MouseGesture;
    namespace keys = terminal::keys;

    void expect_text(const std::string &actual, std::string_view want)
    {
        if (actual != want)
        {
            ASSERT_FAIL("\"" + actual + "\" != \"" + std::string(want) + "\"");
        }
    }

    Key parsed(std::string_view spec)
    {
        const auto result = input::parse_key_spec(spec);
        if (!result)
        {
            ASSERT_FAIL(std::string(spec) + ": " + result.error());
        }
        if (!*result)
        {
            ASSERT_FAIL(std::string(spec) + ": parsed as none");
        }
        return **result;
    }

    void expect_key(std::string_view spec, Key want)
    {
        const Key key = parsed(spec);
        ASSERT_EQ(key.code, want.code);
        ASSERT_EQ(key.shift, want.shift);
        ASSERT_EQ(key.ctrl, want.ctrl);
    }

    void expect_bad(std::string_view spec)
    {
        if (input::parse_key_spec(spec))
        {
            ASSERT_FAIL("accepted \"" + std::string(spec) + "\"");
        }
    }

    input::ActionId id_of(const input::Bindings &bindings, std::string_view name)
    {
        const std::optional<input::ActionId> id = bindings.find(name);
        if (!id)
        {
            ASSERT_FAIL("no action " + std::string(name));
        }
        return *id;
    }

    std::string bound_to(const input::Bindings &bindings, std::string_view spec, Layer layer = Layer::Orbit)
    {
        return action_name(bindings, bindings.find(parsed(spec), layer));
    }

    struct KeyRow
    {
        std::string_view spec;
        Layer layer;
        std::string_view action;
    };

    // The default bindings, table by table, written down separately from
    // src/input/default_bindings.h.
    constexpr std::array CONTROLS_KEYS = {
        KeyRow{ "left", Layer::Orbit, "orbit-left" },
        KeyRow{ "right", Layer::Orbit, "orbit-right" },
        KeyRow{ "up", Layer::Orbit, "orbit-up" },
        KeyRow{ "down", Layer::Orbit, "orbit-down" },
        KeyRow{ "shift+left", Layer::Orbit, "pan-left" },
        KeyRow{ "shift+right", Layer::Orbit, "pan-right" },
        KeyRow{ "shift+up", Layer::Orbit, "pan-up" },
        KeyRow{ "shift+down", Layer::Orbit, "pan-down" },
        KeyRow{ "+", Layer::Orbit, "zoom-in" },
        KeyRow{ "=", Layer::Orbit, "zoom-in" },
        KeyRow{ "-", Layer::Orbit, "zoom-out" },
        KeyRow{ "f", Layer::Orbit, "frame" },
        KeyRow{ "r", Layer::Orbit, "reset" },
        KeyRow{ "1", Layer::Orbit, "view-front" },
        KeyRow{ "3", Layer::Orbit, "view-right" },
        KeyRow{ "7", Layer::Orbit, "view-top" },
        KeyRow{ "9", Layer::Orbit, "view-opposite" },
        KeyRow{ "5", Layer::Orbit, "toggle-projection" },
        KeyRow{ "c", Layer::Orbit, "next-camera" },
        KeyRow{ "C", Layer::Orbit, "previous-camera" },
        KeyRow{ "o", Layer::Orbit, "toggle-spin" },
        KeyRow{ "u", Layer::Orbit, "cycle-up" },
        KeyRow{ "tab", Layer::Orbit, "toggle-first-person" },
        KeyRow{ "w", Layer::FirstPerson, "move-forward" },
        KeyRow{ "a", Layer::FirstPerson, "move-left" },
        KeyRow{ "s", Layer::FirstPerson, "move-back" },
        KeyRow{ "d", Layer::FirstPerson, "move-right" },
        KeyRow{ "e", Layer::FirstPerson, "move-up" },
        KeyRow{ "v", Layer::FirstPerson, "move-down" },
        KeyRow{ "m", Layer::Orbit, "next-style" },
        KeyRow{ "M", Layer::Orbit, "previous-style" },
        KeyRow{ "i", Layer::Orbit, "next-inspection" },
        KeyRow{ "I", Layer::Orbit, "previous-inspection" },
        KeyRow{ "e", Layer::Orbit, "toggle-edges" },
        KeyRow{ "n", Layer::Orbit, "toggle-flat-shading" },
        KeyRow{ "k", Layer::Orbit, "cycle-back-faces" },
        KeyRow{ "t", Layer::Orbit, "toggle-textures" },
        KeyRow{ "v", Layer::Orbit, "next-variant" },
        KeyRow{ "V", Layer::Orbit, "previous-variant" },
        KeyRow{ "b", Layer::Orbit, "next-background" },
        KeyRow{ "B", Layer::Orbit, "previous-background" },
        KeyRow{ "s", Layer::Orbit, "toggle-shadows" },
        KeyRow{ "g", Layer::Orbit, "toggle-ground" },
        KeyRow{ "a", Layer::Orbit, "toggle-ao" },
        KeyRow{ "l", Layer::Orbit, "toggle-headlight" },
        KeyRow{ "space", Layer::Orbit, "toggle-play" },
        KeyRow{ ",", Layer::Orbit, "step-back" },
        KeyRow{ ".", Layer::Orbit, "step-forward" },
        KeyRow{ "{", Layer::Orbit, "previous-animation" },
        KeyRow{ "}", Layer::Orbit, "next-animation" },
        KeyRow{ "<", Layer::Orbit, "slower" },
        KeyRow{ ">", Layer::Orbit, "faster" },
        KeyRow{ "[", Layer::Orbit, "previous-file" },
        KeyRow{ "pageup", Layer::Orbit, "previous-file" },
        KeyRow{ "]", Layer::Orbit, "next-file" },
        KeyRow{ "pagedown", Layer::Orbit, "next-file" },
        KeyRow{ "ctrl+r", Layer::Orbit, "reload" },
        KeyRow{ "ctrl+p", Layer::Orbit, "screenshot" },
        KeyRow{ "?", Layer::Orbit, "help" },
        KeyRow{ "h", Layer::Orbit, "toggle-hud" },
        KeyRow{ "p", Layer::Orbit, "toggle-fps" },
        KeyRow{ "q", Layer::Orbit, "quit" },
    };

    struct MouseRow
    {
        MouseGesture gesture;
        std::string_view action;
    };

    constexpr std::array CONTROLS_MOUSE = {
        MouseRow{ MouseGesture::LeftDrag, "drag-orbit" },        MouseRow{ MouseGesture::RightDrag, "drag-pan" },
        MouseRow{ MouseGesture::MiddleDrag, "drag-pan" },        MouseRow{ MouseGesture::Wheel, "wheel-zoom" },
        MouseRow{ MouseGesture::HorizontalWheel, "wheel-turn" }, MouseRow{ MouseGesture::DoubleClick, "set-pivot" },
    };

    input::ConfigLine line(std::string action, std::string key, int number)
    {
        return { std::move(action), std::move(key), "config", number };
    }
} // namespace

TEST(input_bindings, defaults_match_controls)
{
    const input::Bindings bindings = viewer_bindings();
    for (const KeyRow &row : CONTROLS_KEYS)
    {
        expect_text(bound_to(bindings, row.spec, row.layer), row.action);
    }
    for (const MouseRow &row : CONTROLS_MOUSE)
    {
        expect_text(action_name(bindings, bindings.find(row.gesture)), row.action);
    }

    // Nothing beyond these rows is bound, and no key twice in one layer.
    std::set<std::tuple<Layer, uint32_t, bool, bool>> keys_seen;
    std::set<MouseGesture> gestures_seen;
    size_t count = 0;
    for (input::ActionId id = 0; id < bindings.size(); ++id)
    {
        for (const input::Binding &binding : bindings.bindings(id))
        {
            ++count;
            if (const Key *key = std::get_if<Key>(&binding))
            {
                ASSERT_TRUE(keys_seen.emplace(bindings.layer(id), key->code, key->shift, key->ctrl).second);
            }
            else
            {
                ASSERT_TRUE(gestures_seen.insert(std::get<MouseGesture>(binding)).second);
            }
        }
    }
    ASSERT_EQ(count, CONTROLS_KEYS.size() + CONTROLS_MOUSE.size());
}

TEST(input_bindings, ids_are_dense_in_registration_order)
{
    input::Bindings bindings;
    ASSERT_EQ(bindings.add("quit", input::ActionKind::Trigger, Layer::Orbit), 0u);
    // A name the table does not know registers without a binding.
    const input::ActionId other = bindings.add("not-in-the-table", input::ActionKind::Trigger, Layer::Orbit);
    ASSERT_EQ(other, 1u);
    ASSERT_TRUE(bindings.bindings(other).empty());
    ASSERT_TRUE(bindings.find("not-in-the-table") == std::optional<input::ActionId>(1));
    ASSERT_FALSE(bindings.find("frame"));
    // Table entries for names nobody registered bind nothing.
    ASSERT_FALSE(bindings.find(parsed("f"), Layer::Orbit));
    expect_text(bound_to(bindings, "q"), "quit");
}

TEST(input_bindings, parses_key_names_in_any_case)
{
    const std::array<std::pair<std::string_view, uint32_t>, 27> names = { {
        { "tab", keys::TAB },     { "esc", keys::ESC },        { "space", ' ' },
        { "up", keys::UP },       { "down", keys::DOWN },      { "left", keys::LEFT },
        { "right", keys::RIGHT }, { "pageup", keys::PAGE_UP }, { "pagedown", keys::PAGE_DOWN },
        { "home", keys::HOME },   { "end", keys::END },        { "insert", keys::INSERT },
        { "delete", keys::DEL },  { "enter", keys::ENTER },    { "backspace", keys::BACKSPACE },
        { "f1", keys::F1 },       { "f2", keys::F1 + 1 },      { "f3", keys::F1 + 2 },
        { "f4", keys::F1 + 3 },   { "f5", keys::F1 + 4 },      { "f6", keys::F1 + 5 },
        { "f7", keys::F1 + 6 },   { "f8", keys::F1 + 7 },      { "f9", keys::F1 + 8 },
        { "f10", keys::F1 + 9 },  { "f11", keys::F1 + 10 },    { "f12", keys::F12 },
    } };
    for (const auto &[name, code] : names)
    {
        expect_key(name, Key{ code });
        std::string upper(name);
        for (char &c : upper)
        {
            c = c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
        }
        expect_key(upper, Key{ code });
    }
    expect_key("PageUp", Key{ keys::PAGE_UP });
    expect_key("shift+tab", Key{ keys::TAB, true });
    expect_key("ctrl+space", Key{ ' ', false, true });
}

TEST(input_bindings, parses_prefixes_in_either_order_and_case)
{
    const Key want{ keys::UP, true, true };
    expect_key("ctrl+shift+up", want);
    expect_key("shift+ctrl+up", want);
    expect_key("CTRL+Shift+Up", want);
    expect_key("Shift+cTrL+UP", want);
    expect_key("ctrl+r", Key{ 'r', false, true });
    expect_key("Ctrl+r", Key{ 'r', false, true });
}

TEST(input_bindings, parses_characters)
{
    expect_key("?", Key{ '?' });
    expect_key("+", Key{ '+' });
    // The prefix needs a key after it, so the last `+` is the key.
    expect_key("ctrl++", Key{ '+', false, true });
    // An uppercase letter is the letter with Shift, whichever way it is written.
    expect_key("M", Key{ 'm', true });
    expect_key("shift+m", Key{ 'm', true });
    expect_key("shift+M", Key{ 'm', true });
    expect_key("ctrl+M", Key{ 'm', true, true });
    // Ctrl+Shift+C is not the interrupt chord.
    expect_key("ctrl+shift+c", Key{ 'c', true, true });
    expect_key(" ", Key{ ' ' });
    expect_key("\xC3\xA4", Key{ 0xE4 });
    // Uppercase beyond ASCII is its own character: legacy terminals send it with no Shift bit.
    expect_key("\xC3\x84", Key{ 0xC4 });
    expect_key("\xE2\x82\xAC", Key{ 0x20AC });
    expect_key("\xF0\x9F\x98\x80", Key{ 0x1F600 });
    expect_key("ctrl+\xD0\xBA", Key{ 0x43A, false, true });
}

TEST(input_bindings, parses_none)
{
    // An empty value is the likely way to try unbinding.
    const auto empty = input::parse_key_spec("");
    ASSERT_FALSE(empty.has_value());
    ASSERT_TRUE(empty.error() == "\"\": no key (none unbinds the action)");
    for (const std::string_view spec : { "none", "NONE", "None" })
    {
        const auto result = input::parse_key_spec(spec);
        ASSERT_TRUE(result.has_value());
        ASSERT_FALSE(result->has_value());
    }
    expect_bad("ctrl+none");
    expect_bad("shift+none");
}

TEST(input_bindings, rejects_bad_specs)
{
    for (const std::string_view spec : {
             "",
             "ab",
             "ctrl+",
             "shift+",
             "ctrl+ctrl+a",
             "shift+shift+a",
             "ctrl-a",
             "f0",
             "f13",
             "page up",
             "\x01",
             "\x7F",
             "\xC2\x85",         // C1 control
             "\xC3",             // truncated
             "\xC0\xAF",         // overlong
             "\xED\xA0\x80",     // surrogate
             "\xF4\x90\x80\x80", // past U+10FFFF
             "\xC3\xA4\xC3\xA4", // two characters
             // Shift on a character other than a letter
             "shift+1",
             "shift+?",
             "shift++",
             "shift+space",
             "shift+\xC3\xA4",
             // Always quit and suspend
             "ctrl+c",
             "ctrl+z",
             "CTRL+c",
         })
    {
        expect_bad(spec);
    }
}

TEST(input_bindings, describes_each_binding_one_way)
{
    const std::array<std::pair<std::string_view, std::string_view>, 24> cases = { {
        { "m", "M" },
        { "M", "Shift+M" },
        { "ctrl+r", "Ctrl+R" },
        { "ctrl+shift+r", "Ctrl+Shift+R" },
        { "pageup", "PgUp" },
        { "pagedown", "PgDn" },
        { "space", "Space" },
        { "tab", "Tab" },
        { "shift+tab", "Shift+Tab" },
        { "esc", "Esc" },
        { "up", "Up" },
        { "down", "Down" },
        { "shift+left", "Shift+Left" },
        { "right", "Right" },
        { "home", "Home" },
        { "delete", "Del" },
        { "insert", "Ins" },
        { "shift+f5", "Shift+F5" },
        { "ctrl+f12", "Ctrl+F12" },
        { "backspace", "Backspace" },
        { "?", "?" },
        { "ctrl++", "Ctrl++" },
        { "1", "1" },
        { "\xC3\xA4", "\xC3\xA4" },
    } };
    for (const auto &[spec, text] : cases)
    {
        expect_text(input::describe(parsed(spec)), text);
    }
    expect_text(input::describe(Key{ 0x20AC }), "\xE2\x82\xAC");
    expect_text(input::describe(Key{ 0x1F600 }), "\xF0\x9F\x98\x80");
    expect_text(input::describe(MouseGesture::LeftDrag), "Left drag");
    expect_text(input::describe(MouseGesture::MiddleDrag), "Middle drag");
    expect_text(input::describe(MouseGesture::RightDrag), "Right drag");
    expect_text(input::describe(MouseGesture::Wheel), "Scroll");
    expect_text(input::describe(MouseGesture::HorizontalWheel), "Horizontal scroll");
    expect_text(input::describe(MouseGesture::DoubleClick), "Double-click");
}

TEST(input_bindings, config_replaces_the_defaults)
{
    input::Bindings bindings = viewer_bindings();
    const std::vector<input::ConfigLine> lines = { line("frame", "x", 1) };
    ASSERT_FALSE(bindings.apply(lines));
    expect_text(bound_to(bindings, "x"), "frame");
    expect_text(bound_to(bindings, "f"), "");
    ASSERT_EQ(bindings.bindings(id_of(bindings, "frame")).size(), 1u);
}

TEST(input_bindings, config_lines_add_up)
{
    input::Bindings bindings = viewer_bindings();
    const std::vector<input::ConfigLine> lines = {
        line("frame", "x", 1),
        line("reset", "y", 2),
        line("frame", "ctrl+f", 3),
    };
    ASSERT_FALSE(bindings.apply(lines));
    expect_text(bound_to(bindings, "x"), "frame");
    expect_text(bound_to(bindings, "ctrl+f"), "frame");
    expect_text(bound_to(bindings, "y"), "reset");
    expect_text(bound_to(bindings, "r"), "");
}

TEST(input_bindings, config_takes_a_key_from_a_default_of_its_layer)
{
    input::Bindings bindings = viewer_bindings();
    const std::vector<input::ConfigLine> lines = {
        line("help", "=", 1),
        line("toggle-hud", "w", 2),
        line("frame", "q", 3),
    };
    ASSERT_FALSE(bindings.apply(lines));
    expect_text(bound_to(bindings, "="), "help");
    // zoom-in keeps its other default.
    expect_text(bound_to(bindings, "+"), "zoom-in");
    ASSERT_EQ(bindings.bindings(id_of(bindings, "zoom-in")).size(), 1u);
    expect_text(bound_to(bindings, "q"), "frame");
    ASSERT_TRUE(bindings.bindings(id_of(bindings, "quit")).empty());
    // A key taken in the orbit layer stays bound in the first-person layer.
    expect_text(bound_to(bindings, "w"), "toggle-hud");
    expect_text(bound_to(bindings, "w", Layer::FirstPerson), "move-forward");
}

TEST(input_bindings, config_none_unbinds)
{
    input::Bindings bindings = viewer_bindings();
    const std::vector<input::ConfigLine> lines = { line("quit", "none", 1) };
    ASSERT_FALSE(bindings.apply(lines));
    ASSERT_TRUE(bindings.bindings(id_of(bindings, "quit")).empty());
    expect_text(bound_to(bindings, "q"), "");
}

TEST(input_bindings, config_rejects_two_lines_on_one_key)
{
    input::Bindings bindings = viewer_bindings();
    const std::vector<input::ConfigLine> lines = {
        line("frame", "x", 4),
        line("reset", "y", 5),
        line("reset", "X", 6),
        line("reset", "x", 7),
    };
    const std::optional<std::string> error = bindings.apply(lines);
    ASSERT_TRUE(error.has_value());
    expect_text(*error, "config:7: \"x\" is already bound at config:4");
    // Nothing changed.
    expect_text(bound_to(bindings, "f"), "frame");
    expect_text(bound_to(bindings, "x"), "");

    // The same action twice on one key is also two lines on it.
    const std::vector<input::ConfigLine> twice = { line("frame", "x", 1), line("frame", "x", 2) };
    ASSERT_TRUE(bindings.apply(twice).has_value());

    // Different layers may share a key.
    const std::vector<input::ConfigLine> layers = { line("move-up", "x", 1), line("frame", "x", 2) };
    ASSERT_FALSE(bindings.apply(layers));
    expect_text(bound_to(bindings, "x"), "frame");
    expect_text(bound_to(bindings, "x", Layer::FirstPerson), "move-up");
}

TEST(input_bindings, config_errors_name_the_file_and_line)
{
    input::Bindings bindings = viewer_bindings();
    const auto error_of = [&](const input::ConfigLine &config)
    {
        const std::optional<std::string> error = bindings.apply(std::span<const input::ConfigLine>(&config, 1));
        return error ? *error : std::string();
    };
    expect_text(error_of(line("no-such-action", "x", 3)), "config:3: unknown action \"no-such-action\"");
    expect_text(error_of(line("frame", "ab", 9)), "config:9: \"ab\": not a key name or a single character");
    expect_text(
        error_of(line("frame", "ctrl+c", 2)),
        "config:2: \"ctrl+c\": ctrl+c and ctrl+z are reserved for quitting and suspending"
    );
    expect_text(error_of(line("drag-orbit", "x", 1)), "config:1: drag-orbit is a mouse action and takes no key");
    expect_text(error_of(line("set-pivot", "none", 1)), "config:1: set-pivot is a mouse action and takes no key");
    expect_text(bound_to(bindings, "f"), "frame");
}
