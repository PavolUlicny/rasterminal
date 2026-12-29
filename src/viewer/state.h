#pragma once

// The viewer state that actions change: the camera, HUD and help visibility, transient
// messages, and the frame input the next frame is drawn from. Knows no keys, escape codes or
// pixels; the app maps input to actions and draws what this state says.

#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/math/dlinalg.h"
#include "src/scene/scene.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace viewer
{
    // How long a transient message stays in the bar.
    inline constexpr std::chrono::seconds MESSAGE_TIME{ 3 };

    // What a change needs redrawn. A render implies redrawing the HUD with it.
    struct Changes
    {
        bool render = false;   // the image, at the current viewport
        bool viewport = false; // the image area changed size (the HUD was shown or hidden)
        bool hud = false;      // the HUD row alone
        bool help = false;     // the help screen opened or closed
        // The up axis changed, which moves the scene's bounds: the app frames a new launch camera
        // for them (State::relaunch).
        bool reframe = false;
        // Requests the app carries out: open the file `file_step` places along the list, load the
        // file again, or save a screenshot.
        int32_t file_step = 0;
        bool reload = false;
        bool screenshot = false;
        bool quit = false;
    };

    // Mouse input in fractions of the image viewport's height, so one unit is the same distance
    // on both axes, with +y down. The app converts from cells or pixels.
    struct Pointer
    {
        double dx = 0.0; // drag motion
        double dy = 0.0;
        double x = 0.0; // the cursor, relative to the viewport center
        double y = 0.0;
        int32_t steps = 0; // wheel steps, positive up and right
        // The surface under the cursor in the last frame (surface_point), for `set-pivot`.
        std::optional<dvec3> surface;
    };

    // The world point `depth` (Backend::depth_at) along the view ray through the cursor at x, y
    // (Pointer's units) in the frame `view` describes; nothing when depth is not finite.
    [[nodiscard]] std::optional<dvec3> surface_point(const frame::View &view, double x, double y, float depth);

    // The active scene camera in the frame on screen, which the frame module evaluates: it follows
    // its node and any animation. World space.
    struct ScenePose
    {
        dvec3 eye;
        dvec3 back; // the camera's +Z
        dvec3 up;   // the camera's +Y
        scene::Projection projection = scene::Projection::Perspective;
        double yfov = 0.0; // perspective
        double ymag = 0.0; // orthographic
    };

    class State
    {
      public:
        using Clock = std::chrono::steady_clock;

        // `input` is the launch frame input (viewer::launch_input) for `camera`, whose camera
        // this state replaces with its own; a headlight on there but not in `settings` is the
        // automatic one. The state copies the cameras and animations of `scene` it needs.
        // `backgrounds` are the presenter's, for the colors of the background `B` switches to.
        State(
            const Settings &settings,
            const frame::FrameInput &input,
            const LaunchCamera &camera,
            const scene::Scene &scene,
            const BackgroundDefaults &backgrounds
        );

        // One press of an action's binding, with the mouse input of drag and wheel actions. While
        // the help screen is open only `help` and `quit` act. With a scene camera active, a camera action other than
        // `reset` first switches to a free orbit at that camera's pose.
        Changes apply(Action action, Clock::time_point now, const Pointer &pointer = {});

        // Called once at the start of each frame: turns the spin, moves a first-person walk and
        // advances a playing animation by the time since the previous frame started.
        void start_frame(Clock::time_point now);
        // The time until the next frame start neither turns the spin, walks nor plays; the app
        // calls this when it suspends.
        void pause_clock() noexcept { m_clock_from.reset(); }

        // While held, an animation stands where it is, though the bar shows it playing. A spin and a walk go on.
        void hold_animation(bool held);
        [[nodiscard]] bool animation_held() const noexcept { return m_animation_held; }
        // A speed of 0 holds the pose, so it needs no frames.
        [[nodiscard]] bool playing() const noexcept
        {
            return m_playing && !m_animation_held && m_speed != 0.0 && span() > 0.0;
        }

        // The active scene camera's pose in the frame just drawn, which the app passes after
        // each update while one is active.
        void set_scene_pose(const ScenePose &pose) noexcept { m_scene_pose = pose; }

        // A held first-person movement key went down or up (kitty release events). While any is
        // down in first-person mode, frames follow each other and start_frame moves the camera.
        void hold(Action action, bool down);
        // Lets go of every held key, as when the terminal stops reporting them (suspend).
        void release_all() noexcept { m_held = 0; }

        // Another file, or the same one again, replaced the scene. `camera` and `input` are its
        // launch camera and frame input (viewer::launch_input with this state's look); the look,
        // the HUD and the clocks' settings stay. A new file starts from them. A reload keeps the
        // camera, the up axis, the held keys, a headlight `L` set and the animation, variant and scene camera chosen,
        // where the scene still has them.
        void replace_scene(
            const scene::Scene &scene, const LaunchCamera &camera, const frame::FrameInput &input, bool reload
        );

        // Replaces the launch camera, and the camera now, after the up axis changed. The active
        // scene camera and first-person mode stay.
        void relaunch(const LaunchCamera &camera);

        // Esc closes the help screen; it has no action of its own, since it closes nothing else.
        Changes close_help();

        // Shows `message` after the ones already waiting, each for MESSAGE_TIME.
        void queue_message(HudMessage message, Clock::time_point now);
        // Drops the first message, shown or waiting, that says `text`.
        void drop_message(std::string_view text, Clock::time_point now);
        // Shows `message` now, dropping the shown and waiting ones.
        void show_message(HudMessage message, Clock::time_point now);
        // Drops the shown message once its time is up; true when the bar changed.
        bool expire_messages(Clock::time_point now);
        // When the shown message expires, if one is shown.
        [[nodiscard]] std::optional<Clock::time_point> message_deadline() const;

        // What the bar says about a file loading in the background; nothing when none is.
        void set_loading(std::optional<std::string> text) { m_loading = std::move(text); }
        // The keys bound to help and play, for the bar's hints; empty when unbound.
        void set_hint_keys(std::string help, std::string play)
        {
            m_help_key = std::move(help);
            m_play_key = std::move(play);
        }

        [[nodiscard]] bool hud_visible() const noexcept { return m_hud; }
        [[nodiscard]] bool fps_shown() const noexcept { return m_fps; }
        [[nodiscard]] bool help_open() const noexcept { return m_help; }
        [[nodiscard]] bool first_person() const noexcept { return m_camera.first_person; }

        // Whether frames follow each other without input: a playing animation, a spinning camera or
        // a first-person walk, paced by --max-fps. A spin at speed 0 holds the view, as a paused
        // animation does.
        [[nodiscard]] bool continuous() const noexcept
        {
            return (m_spin && m_spin_rate != 0.0) || playing() || walking();
        }

        // The output size in pixels for the next frame.
        void set_output_size(uint32_t width, uint32_t height) noexcept;
        [[nodiscard]] const frame::FrameInput &frame_input() const noexcept { return m_input; }

        // The bar's content; `fps` is the counter's value, shown only while the fps field is on.
        [[nodiscard]] HudState hud(std::optional<double> fps) const;

      private:
        // The camera actions' effect on m_camera, after leaving any scene camera.
        void move_camera(Action action, const Pointer &pointer);
        // Their effect in first-person mode, where turns look around the eye and zooming sets the
        // movement speed; false for an action that works as in orbit mode.
        bool move_first_person(Action action, const Pointer &pointer);
        // Moves the first-person eye by `seconds` of the movement actions in `held` (bits by
        // MoveForward's offset).
        void walk(uint32_t held, double seconds);
        // Steps the scene cameras `step` places along C's order: the free camera, then each one.
        void cycle_camera(int step);
        // Steps the variants `step` places along V's order: each one, then the file's default.
        void cycle_variant(int step);
        // The cameras, animations and variants of `scene` that the state keeps.
        void take_scene(const scene::Scene &scene);
        [[nodiscard]] bool walking() const noexcept { return m_camera.first_person && m_held != 0; }
        // Makes scene camera `index`, or the free camera for NONE, the active one.
        void select_scene_camera(uint32_t index);
        void leave_scene_camera();
        // For the clock, which turns or walks from the scene camera's pose once a frame has
        // brought it; false until then.
        [[nodiscard]] bool take_over_scene_camera();
        // Puts m_camera into the frame input; true when the frame changes.
        bool commit_camera();
        [[nodiscard]] double aspect() const noexcept;
        // Steps the background mode `step` places along B's order, with the colors of the new mode.
        void cycle_background(int step);
        // The animation keys' effect; false when the file has no animations to act on.
        bool animate(Action action);
        // Steps the animations `step` places along the order of `{` and `}`: each one, then all
        // at once where m_all_offered, then none.
        void cycle_animation(int step);
        // Nothing plays in the file's own pose, so an animation chosen from there starts paused.
        void pause_at_rest() noexcept;
        // The selected animation's playback range length in seconds, 0 for none.
        [[nodiscard]] double span() const noexcept;
        // A clock that started or stopped counts from the next frame; one that kept running keeps
        // its count.
        void restart_clock(bool was_running);
        // Whether the clock drives frames: spin, playback or walking, while the help screen is closed.
        [[nodiscard]] bool clock_running() const noexcept { return (m_spin || playing() || walking()) && !m_help; }

        frame::FrameInput m_input;
        // The camera now, in the launch camera's terms; `reset` copies m_launch over it.
        LaunchCamera m_camera;
        LaunchCamera m_launch;
        std::vector<std::string> m_scene_camera_names;
        std::vector<std::string> m_variant_names;
        std::optional<ScenePose> m_scene_pose; // of m_camera.scene_camera
        // The scene camera a spin or walk started from, where C goes on; NONE when the free
        // camera came another way.
        uint32_t m_cycle_from = scene::NONE;
        std::optional<BackgroundColor> m_background_color; // --background-color
        BackgroundDefaults m_backgrounds;

        bool m_spin;
        double m_spin_rate; // radians per second; positive turns the near side left
        // The previous frame's start while the clock runs; unset when the next frame starts the
        // count.
        std::optional<Clock::time_point> m_clock_from;

        std::vector<std::string> m_animation_names; // by index
        std::vector<double> m_animation_spans;      // playback range lengths, by index
        double m_all_span = 0.0;                    // ALL_ANIMATIONS'
        bool m_all_offered = false;                 // the keys stop at ALL_ANIMATIONS
        bool m_playing;
        bool m_play_on_open; // --play, which a new file starts from
        bool m_animation_held = false;
        double m_speed; // factor; negative plays backward

        double m_walk_speed; // first-person movement, a factor of WALK_RATE
        uint32_t m_held = 0; // held movement actions, one bit each from MoveForward

        // The headlight is on because nothing else lights the scene (viewer::automatic_headlight),
        // until `L` turns it off.
        bool m_headlight_automatic;
        bool m_headlight_option;          // --headlight
        bool m_headlight_toggled = false; // `L` chose it, which a reload keeps
        bool m_hud;
        bool m_fps;
        bool m_help = false;
        bool m_input_enabled; // --input: the keys, and so the hints, act
        std::string m_help_key = "?";
        std::string m_play_key = "Space";
        std::deque<HudMessage> m_messages; // the front one is shown
        std::optional<std::string> m_loading;
        Clock::time_point m_message_end;
    };
} // namespace viewer
