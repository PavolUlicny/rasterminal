#include "src/input/mapper.h"

#include "src/input/bindings.h"
#include "src/platform/control.h"
#include "src/terminal/input.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

namespace input
{
    namespace
    {
        using terminal::Modifier;
        using terminal::modifier_bit;
        using terminal::MouseButton;

        std::optional<size_t> drag_slot(MouseButton button)
        {
            switch (button)
            {
            case MouseButton::Left:
                return 0;
            case MouseButton::Middle:
                return 1;
            case MouseButton::Right:
                return 2;
            default:
                return std::nullopt;
            }
        }

        constexpr std::array<MouseGesture, 3> DRAG_GESTURES = {
            MouseGesture::LeftDrag,
            MouseGesture::MiddleDrag,
            MouseGesture::RightDrag,
        };

        Result action_result(ActionId id, Phase phase)
        {
            Result result;
            result.action = id;
            result.phase = phase;
            return result;
        }

        Result typed_result(Result::Type type)
        {
            Result result;
            result.type = type;
            return result;
        }
    } // namespace

    Mapper::Mapper(const Bindings &bindings, MapperOptions options)
        : m_bindings(&bindings), m_options(options), m_quit(bindings.find("quit"))
    {
    }

    std::optional<Result> Mapper::feed(const terminal::InputEvent &event, std::chrono::steady_clock::time_point now)
    {
        switch (event.type)
        {
        case terminal::InputEvent::Type::Key:
            return feed_key(event.key);
        case terminal::InputEvent::Type::Mouse:
            return feed_mouse(event.mouse, now);
        case terminal::InputEvent::Type::KeyboardFlags:
            // Releases need event types (2), and every key as an escape code (8) so that a plain
            // key shows the flags are not honored.
            trust_releases((static_cast<unsigned>(event.x) & 10U) == 10U, m_release_arrived);
            return std::nullopt;
        default:
            return std::nullopt;
        }
    }

    bool Mapper::take_lost_holds() noexcept
    {
        return std::exchange(m_holds_lost, false);
    }

    void Mapper::trust_releases(bool reported, bool arrived) noexcept
    {
        const bool trusted = key_releases();
        m_releases_reported = reported;
        m_release_arrived = arrived;
        if (trusted && !key_releases() && !m_held.empty())
        {
            m_held.clear();
            m_holds_lost = true;
        }
    }

    std::optional<Result> Mapper::feed_key(const terminal::KeyEvent &event)
    {
        if (event.plain || event.kind == terminal::KeyKind::Release)
        {
            trust_releases(m_releases_reported, !event.plain);
        }
        // Without the kitty keyboard flags the terminal sends these as signals, which --no-input
        // does not stop; as keys they act the same.
        if (terminal::is_interrupt(event))
        {
            return typed_result(Result::Type::Quit);
        }
        if (terminal::is_suspend(event))
        {
            if constexpr (platform::JOB_CONTROL)
            {
                return typed_result(Result::Type::Suspend);
            }
            else
            {
                return std::nullopt;
            }
        }
        if (m_options.no_input)
        {
            const std::optional<ActionId> id = event.kind == terminal::KeyKind::Release ? std::nullopt : resolve(event);
            if (id && id == m_quit)
            {
                return action_result(*id, Phase::Fire);
            }
            return std::nullopt;
        }

        // Held keys pair by key code, whatever the layer is now, and swallow their repeats so a
        // key that started a first-person move does not also fire its orbit binding.
        const auto held = std::ranges::find_if(m_held, [&](const HeldKey &h) { return h.code == event.key; });
        if (event.kind == terminal::KeyKind::Release)
        {
            if (held == m_held.end())
            {
                return std::nullopt;
            }
            const ActionId id = held->action;
            m_held.erase(held);
            return action_result(id, Phase::Stop);
        }
        if (held != m_held.end())
        {
            return std::nullopt;
        }

        const std::optional<ActionId> id = resolve(event);
        if (!id)
        {
            return std::nullopt;
        }
        switch (m_bindings->kind(*id))
        {
        case ActionKind::Trigger:
            return action_result(*id, Phase::Fire);
        case ActionKind::Held:
            if (!key_releases())
            {
                return action_result(*id, Phase::Step);
            }
            // A repeat starts the hold too: its press came before releases were trusted, or
            // before release_all.
            m_held.push_back({ event.key, *id });
            return action_result(*id, Phase::Start);
        default:
            return std::nullopt;
        }
    }

    std::optional<ActionId> Mapper::resolve(const terminal::KeyEvent &event) const
    {
        const unsigned mods = event.modifiers & ~static_cast<unsigned>(terminal::detail::LOCK_MODIFIERS);
        if ((mods & modifier_bit(Modifier::Super)) != 0)
        {
            return std::nullopt;
        }
        Key key;
        key.ctrl = (mods & modifier_bit(Modifier::Ctrl)) != 0;
        if (event.text != terminal::NO_CODE_POINT && !key.ctrl)
        {
            // The text already holds what Shift and Alt typed, so `?` matches on any layout.
            key.code = event.text;
        }
        else
        {
            if ((mods & modifier_bit(Modifier::Alt)) != 0)
            {
                return std::nullopt;
            }
            const bool non_ascii = event.key >= 0x80 && event.key <= terminal::detail::MAX_CODE_POINT;
            key.code = key.ctrl && non_ascii && event.base != terminal::NO_CODE_POINT ? event.base : event.key;
            key.shift = (mods & modifier_bit(Modifier::Shift)) != 0;
        }
        // An uppercase letter is the letter with Shift, whether Shift or Caps Lock typed it.
        if (key.code >= 'A' && key.code <= 'Z')
        {
            key.code += 'a' - 'A';
            key.shift = true;
        }

        const Layer first_person[] = { Layer::FirstPerson, Layer::Orbit };
        const std::span<const Layer> layers =
            m_first_person ? std::span<const Layer>(first_person) : std::span<const Layer>(first_person).subspan(1);
        for (const Layer layer : layers)
        {
            if (const std::optional<ActionId> id = m_bindings->find(key, layer))
            {
                return id;
            }
            // An uppercase letter without a binding of its own falls back to the lowercase one,
            // so Caps Lock leaves toggles working.
            if (key.shift && key.code >= 'a' && key.code <= 'z')
            {
                if (const std::optional<ActionId> id = m_bindings->find(Key{ key.code, false, key.ctrl }, layer))
                {
                    return id;
                }
            }
        }
        return std::nullopt;
    }

    std::optional<Result>
    Mapper::feed_mouse(const terminal::MouseEvent &event, std::chrono::steady_clock::time_point now)
    {
        if (m_options.no_input)
        {
            return std::nullopt;
        }

        const auto mouse_result = [&](MouseGesture gesture) -> std::optional<Result>
        {
            const std::optional<ActionId> id = m_bindings->find(gesture);
            if (!id)
            {
                return std::nullopt;
            }
            Result result = action_result(*id, Phase::Fire);
            result.x = event.x;
            result.y = event.y;
            result.pixels = event.pixels;
            return result;
        };

        const std::optional<size_t> slot = drag_slot(event.button);
        switch (event.kind)
        {
        case terminal::MouseKind::Wheel:
        {
            const bool vertical = event.button == MouseButton::WheelUp || event.button == MouseButton::WheelDown;
            std::optional<Result> result = mouse_result(vertical ? MouseGesture::Wheel : MouseGesture::HorizontalWheel);
            if (result)
            {
                result->steps =
                    event.button == MouseButton::WheelUp || event.button == MouseButton::WheelRight ? 1 : -1;
            }
            return result;
        }
        case terminal::MouseKind::Press:
        {
            if (!slot)
            {
                return std::nullopt;
            }
            m_drag[*slot] = { true, event.pixels, event.x, event.y };
            if (event.button != MouseButton::Left)
            {
                return std::nullopt;
            }
            bool close_enough = false;
            if (m_click.pending && m_click.pixels == event.pixels && now - m_click.time <= DOUBLE_CLICK_TIME)
            {
                const auto dx = static_cast<int64_t>(event.x) - m_click.x;
                const auto dy = static_cast<int64_t>(event.y) - m_click.y;
                const int64_t radius = event.pixels ? DOUBLE_CLICK_PIXELS : 0;
                close_enough = (dx * dx) + (dy * dy) <= radius * radius;
            }
            if (close_enough)
            {
                // A third press starts a new pair.
                m_click.pending = false;
                return mouse_result(MouseGesture::DoubleClick);
            }
            m_click = { true, event.pixels, event.x, event.y, now };
            return std::nullopt;
        }
        case terminal::MouseKind::Drag:
        {
            if (!slot)
            {
                return std::nullopt;
            }
            DragAnchor &anchor = m_drag[*slot];
            const DragAnchor previous = anchor;
            anchor = { true, event.pixels, event.x, event.y };
            // Without a press to measure from, this event becomes the start.
            if (!previous.active || previous.pixels != event.pixels)
            {
                return std::nullopt;
            }
            const auto dx = static_cast<int32_t>(event.x) - static_cast<int32_t>(previous.x);
            const auto dy = static_cast<int32_t>(event.y) - static_cast<int32_t>(previous.y);
            if (dx == 0 && dy == 0)
            {
                return std::nullopt;
            }
            std::optional<Result> result = mouse_result(DRAG_GESTURES[*slot]);
            if (result)
            {
                result->dx = dx;
                result->dy = dy;
            }
            return result;
        }
        case terminal::MouseKind::Release:
            // A release that names no button ends every drag.
            if (slot)
            {
                m_drag[*slot].active = false;
            }
            else
            {
                for (DragAnchor &anchor : m_drag)
                {
                    anchor.active = false;
                }
            }
            return std::nullopt;
        }
        return std::nullopt;
    }
} // namespace input
