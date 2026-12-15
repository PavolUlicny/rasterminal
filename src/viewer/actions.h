#pragma once

// Everything a user can do while viewing (CONTROLS.md), as names with help text. The viewer
// knows no keys: the app registers each name with the input module, which resolves the default
// and configured bindings (`key.<name> = <key>` in the config file) and reports events by id.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace viewer
{
    enum class Action : uint8_t
    {
        // Camera
        OrbitLeft,
        OrbitRight,
        OrbitUp,
        OrbitDown,
        PanLeft,
        PanRight,
        PanUp,
        PanDown,
        ZoomIn,
        ZoomOut,
        DragOrbit,
        DragPan,
        WheelZoom,
        WheelTurn,
        SetPivot,
        Frame,
        Reset,
        ViewFront,
        ViewRight,
        ViewTop,
        ViewOpposite,
        ToggleProjection,
        NextCamera,
        PreviousCamera,
        ToggleSpin,
        CycleUp,
        ToggleFirstPerson,
        MoveForward,
        MoveLeft,
        MoveBack,
        MoveRight,
        MoveUp,
        MoveDown,
        // Look
        NextStyle,
        PreviousStyle,
        NextInspection,
        PreviousInspection,
        ToggleEdges,
        ToggleFlatShading,
        CycleBackFaces,
        ToggleTextures,
        NextVariant,
        PreviousVariant,
        NextBackground,
        PreviousBackground,
        // Lighting
        ToggleShadows,
        ToggleGround,
        ToggleAo,
        ToggleHeadlight,
        // Animation
        TogglePlay,
        StepBack,
        StepForward,
        PreviousAnimation,
        NextAnimation,
        Slower,
        Faster,
        // Files and output
        PreviousFile,
        NextFile,
        Reload,
        Screenshot,
        // Interface
        Help,
        ToggleHud,
        ToggleFps,
        Quit,
    };

    enum class Section : uint8_t
    {
        Camera,
        FirstPerson,
        Look,
        Lighting,
        Animation,
        Files,
        Interface,
    };

    // What an event carries besides its action. The app fills it from the input event.
    enum class Payload : uint8_t
    {
        None,
        Held,  // press and release: first-person movement moves while held
        Drag,  // motion in fractions of the viewport height (viewer::Pointer)
        Wheel, // signed steps and the cursor position, as viewer::Pointer gives them
        Point, // the cursor position and depth_at there
    };

    struct ActionInfo
    {
        Action action;
        std::string_view name; // kebab-case, as in the config file
        Section section;
        Payload payload;
        std::string_view help;
    };

    inline constexpr std::array ACTIONS = {
        ActionInfo{ Action::OrbitLeft, "orbit-left", Section::Camera, Payload::None,
                    "Orbit left (first-person: look left)" },
        ActionInfo{ Action::OrbitRight, "orbit-right", Section::Camera, Payload::None,
                    "Orbit right (first-person: look right)" },
        ActionInfo{ Action::OrbitUp, "orbit-up", Section::Camera, Payload::None, "Orbit up (first-person: look up)" },
        ActionInfo{ Action::OrbitDown, "orbit-down", Section::Camera, Payload::None,
                    "Orbit down (first-person: look down)" },
        ActionInfo{ Action::PanLeft, "pan-left", Section::Camera, Payload::None, "Pan left" },
        ActionInfo{ Action::PanRight, "pan-right", Section::Camera, Payload::None, "Pan right" },
        ActionInfo{ Action::PanUp, "pan-up", Section::Camera, Payload::None, "Pan up" },
        ActionInfo{ Action::PanDown, "pan-down", Section::Camera, Payload::None, "Pan down" },
        ActionInfo{ Action::ZoomIn, "zoom-in", Section::Camera, Payload::None, "Zoom in (first-person: faster)" },
        ActionInfo{ Action::ZoomOut, "zoom-out", Section::Camera, Payload::None, "Zoom out (first-person: slower)" },
        ActionInfo{ Action::DragOrbit, "drag-orbit", Section::Camera, Payload::Drag,
                    "Orbit around the pivot (first-person: look)" },
        ActionInfo{ Action::DragPan, "drag-pan", Section::Camera, Payload::Drag, "Pan (first-person: look)" },
        ActionInfo{ Action::WheelZoom, "wheel-zoom", Section::Camera, Payload::Wheel,
                    "Zoom toward the cursor (first-person: movement speed)" },
        ActionInfo{ Action::WheelTurn, "wheel-turn", Section::Camera, Payload::Wheel,
                    "Orbit around the up axis (first-person: turn)" },
        ActionInfo{ Action::SetPivot, "set-pivot", Section::Camera, Payload::Point,
                    "Move the pivot to the surface under the cursor" },
        ActionInfo{ Action::Frame, "frame", Section::Camera, Payload::None, "Frame the whole scene" },
        ActionInfo{ Action::Reset, "reset", Section::Camera, Payload::None, "Reset the camera to the launch state" },
        ActionInfo{ Action::ViewFront, "view-front", Section::Camera, Payload::None, "Front view" },
        ActionInfo{ Action::ViewRight, "view-right", Section::Camera, Payload::None, "Right view" },
        ActionInfo{ Action::ViewTop, "view-top", Section::Camera, Payload::None, "Top view" },
        ActionInfo{ Action::ViewOpposite, "view-opposite", Section::Camera, Payload::None,
                    "Flip to the opposite view" },
        ActionInfo{ Action::ToggleProjection, "toggle-projection", Section::Camera, Payload::None,
                    "Toggle perspective and orthographic" },
        ActionInfo{ Action::NextCamera, "next-camera", Section::Camera, Payload::None,
                    "Next camera: the free camera, then each scene camera" },
        ActionInfo{ Action::PreviousCamera, "previous-camera", Section::Camera, Payload::None, "Previous camera" },
        ActionInfo{ Action::ToggleSpin, "toggle-spin", Section::Camera, Payload::None, "Toggle spin (turntable)" },
        ActionInfo{ Action::CycleUp, "cycle-up", Section::Camera, Payload::None,
                    "Switch the up axis between +y and +z" },
        ActionInfo{ Action::ToggleFirstPerson, "toggle-first-person", Section::Camera, Payload::None,
                    "Toggle first-person mode" },
        ActionInfo{ Action::MoveForward, "move-forward", Section::FirstPerson, Payload::Held, "Move forward" },
        ActionInfo{ Action::MoveLeft, "move-left", Section::FirstPerson, Payload::Held, "Move left" },
        ActionInfo{ Action::MoveBack, "move-back", Section::FirstPerson, Payload::Held, "Move back" },
        ActionInfo{ Action::MoveRight, "move-right", Section::FirstPerson, Payload::Held, "Move right" },
        ActionInfo{ Action::MoveUp, "move-up", Section::FirstPerson, Payload::Held, "Move up" },
        ActionInfo{ Action::MoveDown, "move-down", Section::FirstPerson, Payload::Held, "Move down" },
        ActionInfo{ Action::NextStyle, "next-style", Section::Look, Payload::None,
                    "Next style: PBR, Solid, Unlit, Wireframe" },
        ActionInfo{ Action::PreviousStyle, "previous-style", Section::Look, Payload::None, "Previous style" },
        ActionInfo{ Action::NextInspection, "next-inspection", Section::Look, Payload::None,
                    "Next inspection view: none, base color, normals, UV checker" },
        ActionInfo{ Action::PreviousInspection, "previous-inspection", Section::Look, Payload::None,
                    "Previous inspection view" },
        ActionInfo{ Action::ToggleEdges, "toggle-edges", Section::Look, Payload::None, "Toggle edges" },
        ActionInfo{ Action::ToggleFlatShading, "toggle-flat-shading", Section::Look, Payload::None,
                    "Toggle flat shading" },
        ActionInfo{ Action::CycleBackFaces, "cycle-back-faces", Section::Look, Payload::None,
                    "Back faces: culled, shown, highlighted" },
        ActionInfo{ Action::ToggleTextures, "toggle-textures", Section::Look, Payload::None, "Toggle textures" },
        ActionInfo{ Action::NextVariant, "next-variant", Section::Look, Payload::None, "Next material variant" },
        ActionInfo{ Action::PreviousVariant, "previous-variant", Section::Look, Payload::None,
                    "Previous material variant" },
        ActionInfo{ Action::NextBackground, "next-background", Section::Look, Payload::None,
                    "Next background: gradient, color, environment" },
        ActionInfo{ Action::PreviousBackground, "previous-background", Section::Look, Payload::None,
                    "Previous background" },
        ActionInfo{ Action::ToggleShadows, "toggle-shadows", Section::Lighting, Payload::None, "Toggle shadows" },
        ActionInfo{ Action::ToggleGround, "toggle-ground", Section::Lighting, Payload::None,
                    "Toggle the ground shadow catcher" },
        ActionInfo{ Action::ToggleAo, "toggle-ao", Section::Lighting, Payload::None, "Toggle ambient occlusion" },
        ActionInfo{ Action::ToggleHeadlight, "toggle-headlight", Section::Lighting, Payload::None,
                    "Toggle the headlight" },
        ActionInfo{ Action::TogglePlay, "toggle-play", Section::Animation, Payload::None,
                    "Play or pause; with no animation shown, plays the first" },
        ActionInfo{ Action::StepBack, "step-back", Section::Animation, Payload::None, "Step one frame back (pauses)" },
        ActionInfo{ Action::StepForward, "step-forward", Section::Animation, Payload::None,
                    "Step one frame forward (pauses)" },
        ActionInfo{ Action::PreviousAnimation, "previous-animation", Section::Animation, Payload::None,
                    "Previous animation" },
        ActionInfo{ Action::NextAnimation, "next-animation", Section::Animation, Payload::None,
                    "Next animation: each one, then all at once when they move different parts, then none" },
        ActionInfo{ Action::Slower, "slower", Section::Animation, Payload::None, "Play slower" },
        ActionInfo{ Action::Faster, "faster", Section::Animation, Payload::None, "Play faster" },
        ActionInfo{ Action::PreviousFile, "previous-file", Section::Files, Payload::None, "Previous file" },
        ActionInfo{ Action::NextFile, "next-file", Section::Files, Payload::None, "Next file" },
        ActionInfo{ Action::Reload, "reload", Section::Files, Payload::None, "Reload the file now" },
        ActionInfo{ Action::Screenshot, "screenshot", Section::Files, Payload::None,
                    "Save a screenshot at --screenshot-size, without the HUD" },
        ActionInfo{ Action::Help, "help", Section::Interface, Payload::None, "Show or close this help" },
        ActionInfo{ Action::ToggleHud, "toggle-hud", Section::Interface, Payload::None, "Hide or show the HUD" },
        ActionInfo{ Action::ToggleFps, "toggle-fps", Section::Interface, Payload::None, "Show or hide fps" },
        ActionInfo{ Action::Quit, "quit", Section::Interface, Payload::None, "Quit" },
    };

    constexpr bool actions_in_order()
    {
        for (size_t i = 0; i < ACTIONS.size(); ++i)
        {
            if (static_cast<size_t>(ACTIONS[i].action) != i)
            {
                return false;
            }
        }
        return static_cast<size_t>(Action::Quit) + 1 == ACTIONS.size();
    }
    static_assert(actions_in_order(), "ACTIONS must list every Action in order");

    [[nodiscard]] constexpr const ActionInfo &info(Action action) noexcept
    {
        return ACTIONS[static_cast<size_t>(action)];
    }
} // namespace viewer
