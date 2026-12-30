#include "src/input/bindings.h"

#include "src/input/default_bindings.h"
#include "src/platform/expected.h"
#include "src/terminal/input.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace input
{
    namespace
    {
        struct NamedKey
        {
            std::string_view name;
            uint32_t code;
            std::string_view label;
        };

        // A plain array, so a found entry is a pointer on every standard library.
        constexpr NamedKey NAMED_KEYS[] = {
            NamedKey{ "tab", terminal::keys::TAB, "Tab" },
            NamedKey{ "esc", terminal::keys::ESC, "Esc" },
            NamedKey{ "space", ' ', "Space" },
            NamedKey{ "up", terminal::keys::UP, "Up" },
            NamedKey{ "down", terminal::keys::DOWN, "Down" },
            NamedKey{ "left", terminal::keys::LEFT, "Left" },
            NamedKey{ "right", terminal::keys::RIGHT, "Right" },
            NamedKey{ "pageup", terminal::keys::PAGE_UP, "PgUp" },
            NamedKey{ "pagedown", terminal::keys::PAGE_DOWN, "PgDn" },
            NamedKey{ "home", terminal::keys::HOME, "Home" },
            NamedKey{ "end", terminal::keys::END, "End" },
            NamedKey{ "insert", terminal::keys::INSERT, "Ins" },
            NamedKey{ "delete", terminal::keys::DEL, "Del" },
            NamedKey{ "enter", terminal::keys::ENTER, "Enter" },
            NamedKey{ "backspace", terminal::keys::BACKSPACE, "Backspace" },
            NamedKey{ "f1", terminal::keys::F1, "F1" },
            NamedKey{ "f2", terminal::keys::F1 + 1, "F2" },
            NamedKey{ "f3", terminal::keys::F1 + 2, "F3" },
            NamedKey{ "f4", terminal::keys::F1 + 3, "F4" },
            NamedKey{ "f5", terminal::keys::F1 + 4, "F5" },
            NamedKey{ "f6", terminal::keys::F1 + 5, "F6" },
            NamedKey{ "f7", terminal::keys::F1 + 6, "F7" },
            NamedKey{ "f8", terminal::keys::F1 + 7, "F8" },
            NamedKey{ "f9", terminal::keys::F1 + 8, "F9" },
            NamedKey{ "f10", terminal::keys::F1 + 9, "F10" },
            NamedKey{ "f11", terminal::keys::F1 + 10, "F11" },
            NamedKey{ "f12", terminal::keys::F12, "F12" },
        };

        const NamedKey *named_key(uint32_t code)
        {
            const NamedKey *found = std::ranges::find(NAMED_KEYS, code, &NamedKey::code);
            return found == std::end(NAMED_KEYS) ? nullptr : found;
        }

        constexpr char ascii_lower(char c)
        {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
        }

        bool equals_ignoring_case(std::string_view a, std::string_view b)
        {
            return a.size() == b.size() && std::ranges::equal(a, b, [](char x, char y) { return ascii_lower(x) == y; });
        }

        const NamedKey *named_key(std::string_view text)
        {
            const NamedKey *found =
                std::ranges::find_if(NAMED_KEYS, [&](const NamedKey &n) { return equals_ignoring_case(text, n.name); });
            return found == std::end(NAMED_KEYS) ? nullptr : found;
        }

        bool starts_ignoring_case(std::string_view text, std::string_view prefix)
        {
            return text.size() >= prefix.size() && equals_ignoring_case(text.substr(0, prefix.size()), prefix);
        }

        // The single code point `text` encodes, or nothing for anything else, malformed UTF-8
        // included.
        std::optional<uint32_t> single_code_point(std::string_view text)
        {
            if (text.empty())
            {
                return std::nullopt;
            }
            const auto lead = static_cast<unsigned char>(text[0]);
            size_t size = 0;
            uint32_t cp = 0;
            uint32_t least = 0;
            if (lead < 0x80)
            {
                size = 1;
                cp = lead;
            }
            else if ((lead & 0xE0U) == 0xC0)
            {
                size = 2;
                cp = lead & 0x1FU;
                least = 0x80;
            }
            else if ((lead & 0xF0U) == 0xE0)
            {
                size = 3;
                cp = lead & 0x0FU;
                least = 0x800;
            }
            else if ((lead & 0xF8U) == 0xF0)
            {
                size = 4;
                cp = lead & 0x07U;
                least = 0x10000;
            }
            if (size == 0 || text.size() != size)
            {
                return std::nullopt;
            }
            for (size_t i = 1; i < size; ++i)
            {
                const auto continuation = static_cast<unsigned char>(text[i]);
                if ((continuation & 0xC0U) != 0x80)
                {
                    return std::nullopt;
                }
                cp = (cp << 6U) | (continuation & 0x3FU);
            }
            // Overlong forms; surrogates and values past U+10FFFF fail the text check later.
            if (cp < least)
            {
                return std::nullopt;
            }
            return cp;
        }

        void append_utf8(std::string &out, uint32_t cp)
        {
            if (cp < 0x80)
            {
                out += static_cast<char>(cp);
                return;
            }
            if (cp < 0x800)
            {
                out += static_cast<char>(0xC0U | (cp >> 6U));
            }
            else
            {
                if (cp < 0x10000)
                {
                    out += static_cast<char>(0xE0U | (cp >> 12U));
                }
                else
                {
                    out += static_cast<char>(0xF0U | (cp >> 18U));
                    out += static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU));
                }
                out += static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU));
            }
            out += static_cast<char>(0x80U | (cp & 0x3FU));
        }

        constexpr bool is_lower_letter(uint32_t code)
        {
            return code >= 'a' && code <= 'z';
        }

        std::string in_quotes(std::string_view text)
        {
            return "\"" + std::string(text) + "\"";
        }

        bool fits(const Binding &binding, ActionKind kind)
        {
            if (std::holds_alternative<Key>(binding))
            {
                return kind == ActionKind::Trigger || kind == ActionKind::Held;
            }
            switch (std::get<MouseGesture>(binding))
            {
            case MouseGesture::LeftDrag:
            case MouseGesture::MiddleDrag:
            case MouseGesture::RightDrag:
                return kind == ActionKind::Drag;
            case MouseGesture::Wheel:
            case MouseGesture::HorizontalWheel:
                return kind == ActionKind::Wheel;
            case MouseGesture::DoubleClick:
                return kind == ActionKind::Point;
            }
            return false;
        }

        bool holds_key(const Binding &binding, Key key)
        {
            const Key *held = std::get_if<Key>(&binding);
            return held != nullptr && *held == key;
        }
    } // namespace

    platform::Expected<std::optional<Key>, std::string> parse_key_spec(std::string_view spec)
    {
        using platform::Unexpected;
        static constexpr std::string_view CTRL = "ctrl+";
        static constexpr std::string_view SHIFT = "shift+";

        Key key;
        std::string_view rest = spec;
        // A prefix needs a key after it, so `ctrl++` is Ctrl and `+`.
        while (true)
        {
            if (!key.ctrl && rest.size() > CTRL.size() && starts_ignoring_case(rest, CTRL))
            {
                key.ctrl = true;
                rest.remove_prefix(CTRL.size());
            }
            else if (!key.shift && rest.size() > SHIFT.size() && starts_ignoring_case(rest, SHIFT))
            {
                key.shift = true;
                rest.remove_prefix(SHIFT.size());
            }
            else
            {
                break;
            }
        }

        if (rest.empty())
        {
            return Unexpected{ in_quotes(spec) + ": no key (none unbinds the action)" };
        }
        if (equals_ignoring_case(rest, "none"))
        {
            if (key.ctrl || key.shift)
            {
                return Unexpected{ in_quotes(spec) + ": none takes no prefix" };
            }
            return std::optional<Key>{};
        }

        if (const NamedKey *named = named_key(rest))
        {
            key.code = named->code;
        }
        else
        {
            const std::optional<uint32_t> cp = single_code_point(rest);
            if (!cp || !terminal::detail::is_text_code_point(*cp))
            {
                return Unexpected{ in_quotes(spec) + ": not a key name or a single character" };
            }
            key.code = *cp;
            if (key.code >= 'A' && key.code <= 'Z')
            {
                key.code += 'a' - 'A';
                key.shift = true;
            }
        }

        // Shift on another character makes the terminal report a different character, and
        // legacy terminals send Shift+Space as a plain space.
        if (key.shift && key.code <= terminal::detail::MAX_CODE_POINT && !is_lower_letter(key.code))
        {
            return Unexpected{ in_quotes(spec) + ": shift applies only to letters and named keys other than space" };
        }
        if (key.ctrl && !key.shift && (key.code == 'c' || key.code == 'z'))
        {
            return Unexpected{ in_quotes(spec) + ": ctrl+c and ctrl+z are reserved for quitting and suspending" };
        }
        return std::optional<Key>{ key };
    }

    std::string describe(const Binding &binding)
    {
        if (const MouseGesture *gesture = std::get_if<MouseGesture>(&binding))
        {
            switch (*gesture)
            {
            case MouseGesture::LeftDrag:
                return "Left drag";
            case MouseGesture::MiddleDrag:
                return "Middle drag";
            case MouseGesture::RightDrag:
                return "Right drag";
            case MouseGesture::Wheel:
                return "Scroll";
            case MouseGesture::HorizontalWheel:
                return "Horizontal scroll";
            case MouseGesture::DoubleClick:
                return "Double-click";
            }
            return {};
        }

        const Key key = std::get<Key>(binding);
        std::string out;
        if (key.ctrl)
        {
            out += "Ctrl+";
        }
        if (key.shift)
        {
            out += "Shift+";
        }
        if (const NamedKey *named = named_key(key.code))
        {
            out += named->label;
        }
        else if (is_lower_letter(key.code))
        {
            out += static_cast<char>(key.code - ('a' - 'A'));
        }
        else
        {
            append_utf8(out, key.code);
        }
        return out;
    }

    ActionId Bindings::add(std::string_view name, ActionKind kind, Layer layer)
    {
        assert(!find(name));
        Action action{ std::string(name), kind, layer, {} };
        for (const DefaultBinding &entry : DEFAULT_BINDINGS)
        {
            if (entry.action != name)
            {
                continue;
            }
            // The table and the registered kind disagreeing is a mistake in the app or the table.
            const bool binding_fits = fits(entry.binding, kind);
            assert(binding_fits);
            if (binding_fits)
            {
                action.bindings.push_back(entry.binding);
            }
        }
        const auto id = static_cast<ActionId>(m_actions.size());
        m_actions.push_back(std::move(action));
        return id;
    }

    std::optional<std::string> Bindings::apply(std::span<const ConfigLine> lines)
    {
        struct Bound
        {
            Key key;
            Layer layer;
            const ConfigLine *line;
        };

        std::vector<Action> actions = m_actions;
        std::vector<bool> replaced(actions.size(), false);
        std::vector<Bound> bound;
        for (const ConfigLine &line : lines)
        {
            const std::string where = line.file + ":" + std::to_string(line.line) + ": ";
            const std::optional<ActionId> id = find(line.action);
            if (!id)
            {
                return where + "unknown action " + in_quotes(line.action);
            }
            Action &action = actions[*id];
            if (action.kind != ActionKind::Trigger && action.kind != ActionKind::Held)
            {
                return where + line.action + " is a mouse action and takes no key";
            }
            const auto spec = parse_key_spec(line.key);
            if (!spec)
            {
                return where + spec.error();
            }
            if (!replaced[*id])
            {
                action.bindings.clear();
                replaced[*id] = true;
            }
            if (!*spec)
            {
                continue;
            }
            const Key key = **spec;
            const auto earlier =
                std::ranges::find_if(bound, [&](const Bound &b) { return b.key == key && b.layer == action.layer; });
            if (earlier != bound.end())
            {
                return where + in_quotes(line.key) + " is already bound at " + earlier->line->file + ":" +
                       std::to_string(earlier->line->line);
            }
            bound.push_back({ key, action.layer, &line });
            action.bindings.emplace_back(key);
        }

        for (const Bound &config : bound)
        {
            for (size_t i = 0; i < actions.size(); ++i)
            {
                if (!replaced[i] && actions[i].layer == config.layer)
                {
                    std::erase_if(actions[i].bindings, [&](const Binding &b) { return holds_key(b, config.key); });
                }
            }
        }
        m_actions = std::move(actions);
        return std::nullopt;
    }

    std::optional<ActionId> Bindings::find(std::string_view name) const
    {
        for (size_t i = 0; i < m_actions.size(); ++i)
        {
            if (m_actions[i].name == name)
            {
                return static_cast<ActionId>(i);
            }
        }
        return std::nullopt;
    }

    std::optional<ActionId> Bindings::find(Key key, Layer layer) const
    {
        for (size_t i = 0; i < m_actions.size(); ++i)
        {
            const Action &action = m_actions[i];
            if (action.layer == layer &&
                std::ranges::any_of(action.bindings, [&](const Binding &b) { return holds_key(b, key); }))
            {
                return static_cast<ActionId>(i);
            }
        }
        return std::nullopt;
    }

    std::optional<ActionId> Bindings::find(MouseGesture gesture) const
    {
        for (size_t i = 0; i < m_actions.size(); ++i)
        {
            const std::vector<Binding> &list = m_actions[i].bindings;
            if (std::ranges::find(list, Binding{ gesture }) != list.end())
            {
                return static_cast<ActionId>(i);
            }
        }
        return std::nullopt;
    }
} // namespace input
