#pragma once

// The default bindings of CONTROLS.md, keyed by the viewer's action names. An action with
// several bindings has several entries. Ctrl+C and Ctrl+Z are not bindings: the mapper reports
// them as quit and suspend whatever the table says.

#include "src/input/bindings.h"
#include "src/terminal/input.h"

#include <array>
#include <string_view>

namespace input
{
    struct DefaultBinding
    {
        std::string_view action;
        Binding binding;
    };

    namespace detail
    {
        constexpr DefaultBinding plain_key(std::string_view action, uint32_t code)
        {
            return { action, Key{ code } };
        }

        constexpr DefaultBinding shift_key(std::string_view action, uint32_t code)
        {
            return { action, Key{ code, true } };
        }

        constexpr DefaultBinding ctrl_key(std::string_view action, uint32_t code)
        {
            return { action, Key{ code, false, true } };
        }

        constexpr DefaultBinding mouse_binding(std::string_view action, MouseGesture gesture)
        {
            return { action, gesture };
        }
    } // namespace detail

    inline constexpr std::array DEFAULT_BINDINGS = {
        // Camera
        detail::plain_key("orbit-left", terminal::keys::LEFT),
        detail::plain_key("orbit-right", terminal::keys::RIGHT),
        detail::plain_key("orbit-up", terminal::keys::UP),
        detail::plain_key("orbit-down", terminal::keys::DOWN),
        detail::shift_key("pan-left", terminal::keys::LEFT),
        detail::shift_key("pan-right", terminal::keys::RIGHT),
        detail::shift_key("pan-up", terminal::keys::UP),
        detail::shift_key("pan-down", terminal::keys::DOWN),
        detail::plain_key("zoom-in", '+'),
        detail::plain_key("zoom-in", '='),
        detail::plain_key("zoom-out", '-'),
        detail::mouse_binding("drag-orbit", MouseGesture::LeftDrag),
        detail::mouse_binding("drag-pan", MouseGesture::RightDrag),
        detail::mouse_binding("drag-pan", MouseGesture::MiddleDrag),
        detail::mouse_binding("wheel-zoom", MouseGesture::Wheel),
        detail::mouse_binding("wheel-turn", MouseGesture::HorizontalWheel),
        detail::mouse_binding("set-pivot", MouseGesture::DoubleClick),
        detail::plain_key("frame", 'f'),
        detail::plain_key("reset", 'r'),
        detail::plain_key("view-front", '1'),
        detail::plain_key("view-right", '3'),
        detail::plain_key("view-top", '7'),
        detail::plain_key("view-opposite", '9'),
        detail::plain_key("toggle-projection", '5'),
        detail::plain_key("next-camera", 'c'),
        detail::shift_key("previous-camera", 'c'),
        detail::plain_key("toggle-spin", 'o'),
        detail::plain_key("cycle-up", 'u'),
        detail::plain_key("toggle-first-person", terminal::keys::TAB),
        // First-person layer
        detail::plain_key("move-forward", 'w'),
        detail::plain_key("move-left", 'a'),
        detail::plain_key("move-back", 's'),
        detail::plain_key("move-right", 'd'),
        detail::plain_key("move-up", 'e'),
        detail::plain_key("move-down", 'v'),
        // Look
        detail::plain_key("next-style", 'm'),
        detail::shift_key("previous-style", 'm'),
        detail::plain_key("next-inspection", 'i'),
        detail::shift_key("previous-inspection", 'i'),
        detail::plain_key("toggle-edges", 'e'),
        detail::plain_key("toggle-flat-shading", 'n'),
        detail::plain_key("cycle-back-faces", 'k'),
        detail::plain_key("toggle-textures", 't'),
        detail::plain_key("next-variant", 'v'),
        detail::shift_key("previous-variant", 'v'),
        detail::plain_key("next-background", 'b'),
        detail::shift_key("previous-background", 'b'),
        // Lighting
        detail::plain_key("toggle-shadows", 's'),
        detail::plain_key("toggle-ground", 'g'),
        detail::plain_key("toggle-ao", 'a'),
        detail::plain_key("toggle-headlight", 'l'),
        // Animation
        detail::plain_key("toggle-play", ' '),
        detail::plain_key("step-back", ','),
        detail::plain_key("step-forward", '.'),
        detail::plain_key("previous-animation", '{'),
        detail::plain_key("next-animation", '}'),
        detail::plain_key("slower", '<'),
        detail::plain_key("faster", '>'),
        // Files and output
        detail::plain_key("previous-file", '['),
        detail::plain_key("previous-file", terminal::keys::PAGE_UP),
        detail::plain_key("next-file", ']'),
        detail::plain_key("next-file", terminal::keys::PAGE_DOWN),
        detail::ctrl_key("reload", 'r'),
        detail::ctrl_key("screenshot", 'p'),
        // Interface
        detail::plain_key("help", '?'),
        detail::plain_key("toggle-hud", 'h'),
        detail::plain_key("toggle-fps", 'p'),
        detail::plain_key("quit", 'q'),
    };
} // namespace input
