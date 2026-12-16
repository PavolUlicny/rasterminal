#pragma once

// Key and mouse bindings by action id. The app registers each action by name; input knows the
// default bindings for the names in its table and applies the config's `key.<action> = <key>`
// lines, but knows nothing of what an action does.

#include "src/platform/expected.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace input
{
    // Dense from 0 in registration order, stable for the run.
    using ActionId = uint32_t;

    // What the mapper reports for an action, mirroring the viewer's payloads.
    enum class ActionKind : uint8_t
    {
        Trigger, // fires on press and repeat
        Held,    // start and stop, or steps without release events
        Drag,
        Wheel,
        Point,
    };

    // The orbit layer is active in both modes; first-person mode adds its layer on top, and a key
    // bound there shadows the same key's orbit binding while the mode is on.
    enum class Layer : uint8_t
    {
        Orbit,
        FirstPerson,
    };

    // A key as bindings name it. `code` is a code point, lowercase for ASCII letters (Shift says
    // uppercase), or one of terminal::keys::. Space is the code point U+0020.
    struct Key
    {
        uint32_t code = 0;
        bool shift = false;
        bool ctrl = false;

        bool operator==(const Key &) const = default;
    };

    enum class MouseGesture : uint8_t
    {
        LeftDrag,
        MiddleDrag,
        RightDrag,
        Wheel,
        HorizontalWheel,
        DoubleClick,
    };

    using Binding = std::variant<Key, MouseGesture>;

    // The `key.<action> = <key>` syntax: a character, or tab, esc, space, up, down, left, right,
    // pageup, pagedown, home, end, insert, delete, enter, backspace or f1 to f12, after optional
    // `ctrl+` and `shift+` prefixes; names and prefixes ignore case. `none` gives no key, which
    // unbinds the action. Shift applies only to ASCII letters and the named keys other than
    // space: on other characters it changes the character the terminal reports instead.
    [[nodiscard]] platform::Expected<std::optional<Key>, std::string> parse_key_spec(std::string_view spec);

    // The spelling for --help and the help screen (`M`, `Shift+M`, `Ctrl+R`, `PgUp`, `Left drag`).
    // A letter prints uppercase, so the result is not always a valid key spec.
    [[nodiscard]] std::string describe(const Binding &binding);

    // One `key.<action> = <key>` line of a config file, copied from the viewer's config reader.
    struct ConfigLine
    {
        std::string action;
        std::string key;
        std::string file;
        int line = 0;
    };

    class Bindings
    {
      public:
        // Binds the defaults the table has for `name`, if any. A name registers once, and every
        // registration comes before apply.
        ActionId add(std::string_view name, ActionKind kind, Layer layer);

        // A config line replaces its action's defaults; several lines for one action give it
        // several keys, and a key a line binds leaves any default binding of the same layer.
        // Returns the error naming the file and line; on error nothing changes.
        [[nodiscard]] std::optional<std::string> apply(std::span<const ConfigLine> lines);

        [[nodiscard]] std::optional<ActionId> find(std::string_view name) const;
        [[nodiscard]] std::optional<ActionId> find(Key key, Layer layer) const;
        [[nodiscard]] std::optional<ActionId> find(MouseGesture gesture) const;

        [[nodiscard]] size_t size() const noexcept { return m_actions.size(); }
        [[nodiscard]] std::string_view name(ActionId id) const { return m_actions[id].name; }
        [[nodiscard]] ActionKind kind(ActionId id) const { return m_actions[id].kind; }
        [[nodiscard]] Layer layer(ActionId id) const { return m_actions[id].layer; }
        [[nodiscard]] std::span<const Binding> bindings(ActionId id) const { return m_actions[id].bindings; }

      private:
        struct Action
        {
            std::string name;
            ActionKind kind = ActionKind::Trigger;
            Layer layer = Layer::Orbit;
            std::vector<Binding> bindings;
        };

        std::vector<Action> m_actions;
    };
} // namespace input
