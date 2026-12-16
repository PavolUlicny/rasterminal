#pragma once

// Turns terminal input events into action events by id through a Bindings table.

#include "src/input/bindings.h"
#include "src/terminal/input.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

namespace input
{
    enum class Phase : uint8_t
    {
        Fire,  // trigger, drag, wheel and point actions
        Start, // a held action's press, with release events
        Stop,  // its release
        Step,  // a held action's press or repeat without release events: move one step
    };

    struct Result
    {
        enum class Type : uint8_t
        {
            Action,
            Quit,    // Ctrl+C
            Suspend, // Ctrl+Z
        };

        Type type = Type::Action;
        ActionId action = 0;
        Phase phase = Phase::Fire;
        // Drag: the motion since the previous drag event of the same button, or since its press.
        int32_t dx = 0;
        int32_t dy = 0;
        // Wheel: one step per event, positive up and right.
        int32_t steps = 0;
        // Mouse results: the event's position, in the units `pixels` names.
        uint32_t x = 0;
        uint32_t y = 0;
        bool pixels = false;
    };

    struct MapperOptions
    {
        // --no-input: only the `quit` action's binding, Ctrl+C and Ctrl+Z produce anything.
        // Without job control (platform::JOB_CONTROL) Ctrl+Z produces nothing in either mode.
        bool no_input = false;
    };

    inline constexpr auto DOUBLE_CLICK_TIME = std::chrono::milliseconds(400);
    inline constexpr uint32_t DOUBLE_CLICK_PIXELS = 4;

    class Mapper
    {
      public:
        // `bindings` must outlive the mapper and stay unchanged while it is used.
        Mapper(const Bindings &bindings, MapperOptions options);

        [[nodiscard]] std::optional<Result>
        feed(const terminal::InputEvent &event, std::chrono::steady_clock::time_point now);

        void set_first_person(bool on) noexcept { m_first_person = on; }
        // Forgets held keys and drags, as when the terminal stops reporting releases (suspend).
        void release_all() noexcept
        {
            m_held.clear();
            m_drag = {};
        }
        // Whether the mapper stopped trusting releases and dropped its held keys since the last
        // call; the caller ends their holds, since no Stop will come for them.
        [[nodiscard]] bool take_lost_holds() noexcept;

      private:
        struct HeldKey
        {
            uint32_t code;
            ActionId action;
        };

        struct DragAnchor
        {
            bool active = false;
            bool pixels = false;
            uint32_t x = 0;
            uint32_t y = 0;
        };

        struct Click
        {
            bool pending = false;
            bool pixels = false;
            uint32_t x = 0;
            uint32_t y = 0;
            std::chrono::steady_clock::time_point time;
        };

        std::optional<Result> feed_key(const terminal::KeyEvent &event);
        std::optional<Result> feed_mouse(const terminal::MouseEvent &event, std::chrono::steady_clock::time_point now);
        [[nodiscard]] std::optional<ActionId> resolve(const terminal::KeyEvent &event) const;
        [[nodiscard]] bool key_releases() const noexcept { return m_releases_reported && m_release_arrived; }
        void trust_releases(bool reported, bool arrived) noexcept;

        const Bindings *m_bindings;
        MapperOptions m_options;
        std::optional<ActionId> m_quit;
        bool m_first_person = false;
        // Held actions get start and stop instead of steps only while the flags reply asked for
        // releases and a release has arrived since the last plain key. Some terminals, such as
        // Neovim's, accept the flags and still send keys the legacy way, and a paste or an IME
        // commit arrives as plain text even where releases work.
        bool m_releases_reported = false;
        bool m_release_arrived = false;
        bool m_holds_lost = false;
        std::vector<HeldKey> m_held;
        // Left, middle and right.
        std::array<DragAnchor, 3> m_drag{};
        Click m_click;
    };
} // namespace input
