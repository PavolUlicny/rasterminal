#pragma once

// The HUD bar's fields from viewer state: which show, their spellings, priorities and roles.
// The ui module decides which of them fit.

#include "src/frame/look.h"
#include "src/ui/hud.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace viewer
{
    enum class MessageKind : uint8_t
    {
        Info,
        Warning,
        Error,
    };

    // A transient message: a backend fallback reason, a saved file, a load warning.
    struct HudMessage
    {
        std::string text;
        MessageKind kind = MessageKind::Info;
    };

    struct HudAnimation
    {
        std::string name; // empty when the file gives none
        size_t index = 0;
        bool playing = false;
        double time = 0.0;     // seconds
        double duration = 0.0; // seconds
        double speed = 1.0;    // factor; negative plays backward
    };

    // What the bar shows, filled by the app from viewer state each time it changes.
    struct HudState
    {
        std::optional<HudMessage> message;
        std::optional<std::string> loading;       // a file loading in the background, and how far it is
        std::optional<double> first_person_speed; // set while first-person mode is on
        std::optional<HudAnimation> animation;    // set while an animation, or all, is shown
        std::optional<size_t> unshown_animations; // the file's animations, set while none is shown
        std::optional<std::string> scene_camera;  // name of the active scene camera, if one is
        std::optional<std::string> variant;       // set when the file has variants
        frame::Look look;
        bool headlight = false;
        bool headlight_automatic = false; // on because nothing else lights the scene
        bool orthographic = false;
        std::optional<double> fps;         // set while the fps field is shown
        std::optional<int> motion_quality; // percent, set while moving frames are below the best
        // The keys the hints name, as bound; an empty one drops its hint, as with --no-input.
        std::string help_key = "?";
        std::string play_key = "Space";
    };

    // In bar order. Text from the file and messages are sanitized; numbers do not follow the
    // C locale.
    [[nodiscard]] std::vector<ui::Field> hud_fields(const HudState &state);
} // namespace viewer
