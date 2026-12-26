#include "src/viewer/state.h"

#include "src/frame/animation.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/math/camera.h"
#include "src/math/dlinalg.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace viewer
{
    namespace
    {
        // The order B steps through.
        constexpr std::array BACKGROUNDS = { frame::Background::Gradient, frame::Background::Color,
                                             frame::Background::Environment };
        // The orders M, I and K step through.
        constexpr std::array STYLES = { frame::Style::Pbr, frame::Style::Solid, frame::Style::Unlit,
                                        frame::Style::Wireframe };
        constexpr std::array INSPECTIONS = { frame::Inspect::None, frame::Inspect::BaseColor, frame::Inspect::Normals,
                                             frame::Inspect::UvChecker };
        constexpr std::array BACK_FACES = { frame::BackFaces::Culled, frame::BackFaces::Shown,
                                            frame::BackFaces::Highlighted };
        constexpr double PI = std::numbers::pi;
        constexpr double DEGREE = PI / 180.0;
        constexpr double ARROW_TURN = 15.0 * DEGREE;
        constexpr double WHEEL_TURN = 5.0 * DEGREE;
        // A drag across the viewport's height turns half a circle.
        constexpr double DRAG_TURN = PI;
        // Shift+arrows pan as a drag of this fraction of the viewport height.
        constexpr double ARROW_PAN = 0.1;
        constexpr double KEY_ZOOM = 1.25;
        constexpr double WHEEL_ZOOM = 1.1;
        // First-person movement in scene radii per second at speed factor 1: the scene's width in
        // about four seconds.
        constexpr double WALK_RATE = 0.5;
        // A movement key without release events moves this long per press or repeat, about one
        // repeat interval.
        constexpr double WALK_STEP_SECONDS = 1.0 / 30.0;
        constexpr double SLOWEST_WALK = 1.0 / 1024.0;
        constexpr double FASTEST_WALK = 1024.0;

        // The movement actions' bit in State::m_held, or 0 for any other action.
        uint32_t move_bit(Action action)
        {
            const auto first = static_cast<uint32_t>(Action::MoveForward);
            const auto index = static_cast<uint32_t>(action);
            return index >= first && index <= static_cast<uint32_t>(Action::MoveDown) ? 1U << (index - first) : 0U;
        }

        // Turns the first-person view around the eye, which stays put.
        void look_around(Orbit &o, double dyaw, double dpitch)
        {
            FirstPerson f = to_first_person(o);
            look(f, dyaw, dpitch);
            o = to_orbit(f, o.distance);
        }

        std::string_view axis_name(scene::Axis axis)
        {
            return axis == scene::Axis::PosZ ? "+z" : "+y";
        }

        // `,` and `.` step the animation by one frame at this rate.
        constexpr double STEP_SECONDS = 1.0 / 30.0;
        // `<` and `>` halve and double the speed within these magnitudes.
        constexpr double SLOWEST = 1.0 / 64.0;
        constexpr double FASTEST = 64.0;

        // `time` within [0, span), as the animation plays it.
        double wrapped(double time, double span)
        {
            if (!(span > 0.0) || !std::isfinite(time))
            {
                return 0.0;
            }
            double offset = std::fmod(time, span);
            if (offset < 0.0)
            {
                offset += span;
            }
            // A time one rounding short of a whole number of loops, or a tiny negative remainder
            // plus the span, is the loop's start.
            return span - offset > span * 1e-9 ? offset : 0.0;
        }

        // The entry `step` places after `current` in `order`, wrapping around; the first entry when
        // `current` is not in it.
        template <class T, size_t N> T cycled(const std::array<T, N> &order, T current, int step)
        {
            const std::span<const T> entries(order);
            const auto found = std::ranges::find(entries, current);
            const auto count = static_cast<ptrdiff_t>(N);
            const ptrdiff_t index = found == entries.end() ? 0 : found - entries.begin();
            return entries[static_cast<size_t>((index + step + count) % count)];
        }

        bool is_camera_action(Action action)
        {
            switch (action)
            {
            case Action::OrbitLeft:
            case Action::OrbitRight:
            case Action::OrbitUp:
            case Action::OrbitDown:
            case Action::PanLeft:
            case Action::PanRight:
            case Action::PanUp:
            case Action::PanDown:
            case Action::ZoomIn:
            case Action::ZoomOut:
            case Action::DragOrbit:
            case Action::DragPan:
            case Action::WheelZoom:
            case Action::WheelTurn:
            case Action::Frame:
            case Action::Reset:
            case Action::ViewFront:
            case Action::ViewRight:
            case Action::ViewTop:
            case Action::ViewOpposite:
            case Action::ToggleProjection:
                return true;
            default:
                return false;
            }
        }

        // Turns the scene so its near side moves `right` and `down` on screen, in radians, as a
        // drag that way would. The camera goes the other way around the pivot.
        void turn(Orbit &o, double right, double down)
        {
            orbit(o, -right, -down);
        }

        std::string_view background_name(frame::Background background)
        {
            switch (background)
            {
            case frame::Background::Color:
                return "color";
            case frame::Background::Gradient:
                return "gradient";
            case frame::Background::Environment:
                break;
            }
            return "environment";
        }

        bool same_camera(const frame::FreeCamera &a, const frame::FreeCamera &b)
        {
            const auto same = [](const dvec3 &u, const dvec3 &v) { return u.x == v.x && u.y == v.y && u.z == v.z; };
            const dquat &p = a.orientation;
            const dquat &q = b.orientation;
            return same(a.position, b.position) && p.x == q.x && p.y == q.y && p.z == q.z && p.w == q.w &&
                   a.projection == b.projection && a.yfov == b.yfov && a.ymag == b.ymag && a.znear == b.znear;
        }
    } // namespace

    std::optional<dvec3> surface_point(const frame::View &view, double x, double y, float depth)
    {
        if (!std::isfinite(depth))
        {
            return std::nullopt;
        }
        // inverse_view's columns are the camera's axes in world space.
        const auto axis = [&view](size_t column)
        {
            const auto at = [&](size_t row) { return static_cast<double>(view.inverse_view.m[column][row]); };
            return dvec3{ at(0), at(1), at(2) };
        };
        const dvec3 right = axis(0);
        const dvec3 up = axis(1);
        const dvec3 forward = -axis(2);
        // The projection's [1][1] is 1 / tan(yfov / 2) or 1 / ymag: one unit of y on screen, a
        // half viewport height, covers its inverse in camera space at unit depth or in all.
        const double half = 1.0 / static_cast<double>(view.projection.m[1][1]);
        const dvec3 across = (right * (2.0 * x * half)) - (up * (2.0 * y * half));
        if (view.projection_kind == scene::Projection::Orthographic)
        {
            return view.eye + across + (forward * static_cast<double>(depth));
        }
        return view.eye + (normalize(forward + across) * static_cast<double>(depth));
    }

    State::State(
        const Settings &settings,
        const frame::FrameInput &input,
        const LaunchCamera &camera,
        const scene::Scene &scene,
        const BackgroundDefaults &backgrounds
    )
        : m_input(input), m_camera(camera), m_launch(camera), m_background_color(settings.background_color),
          m_backgrounds(backgrounds), m_spin(settings.spin),
          m_spin_rate((settings.spin_direction == SpinDirection::Left ? 1.0 : -1.0) * settings.spin_speed * DEGREE),
          m_playing(settings.play), m_play_on_open(settings.play), m_speed(settings.animation_speed),
          m_walk_speed(settings.first_person_speed), m_headlight_automatic(input.headlight && !settings.headlight),
          m_headlight_option(settings.headlight), m_hud(settings.hud), m_fps(settings.show_fps),
          m_input_enabled(settings.input)
    {
        take_scene(scene);
        pause_at_rest();
        commit_camera();
    }

    void State::take_scene(const scene::Scene &scene)
    {
        m_scene_cameras = scene.cameras;
        m_variant_names = scene.variants;
        m_animation_names.clear();
        m_animation_spans.clear();
        for (size_t i = 0; i < scene.animations.size(); ++i)
        {
            const frame::PlaybackRange range = frame::playback_range(scene, static_cast<uint32_t>(i));
            m_animation_names.push_back(scene.animations[i].name);
            m_animation_spans.push_back(range.end - range.start);
        }
        const frame::PlaybackRange all = frame::playback_range(scene, frame::ALL_ANIMATIONS);
        m_all_span = all.end - all.start;
        // Where two animations move the same thing, all at once shows only the later one there.
        m_all_offered = scene.animations.size() > 1 && frame::animations_independent(scene);
    }

    void State::replace_scene(
        const scene::Scene &scene, const LaunchCamera &camera, const frame::FrameInput &input, bool reload
    )
    {
        take_scene(scene);
        m_scene_pose.reset();
        m_cycle_from = scene::NONE;
        m_clock_from.reset();
        m_launch = camera;
        // An index into this scene's environments.
        m_input.look.environment = input.look.environment;
        const auto valid = [](uint32_t index, size_t count) { return index == scene::NONE || index < count; };
        if (reload)
        {
            m_camera.scene_center = camera.scene_center;
            m_camera.scene_radius = camera.scene_radius;
            if (!valid(m_camera.scene_camera, m_scene_cameras.size()))
            {
                m_camera.scene_camera = scene::NONE;
            }
            const bool all = m_input.animation == frame::ALL_ANIMATIONS;
            if (!all && !valid(m_input.animation, m_animation_names.size()))
            {
                m_input.animation = input.animation;
            }
            if (!valid(m_input.variant, m_variant_names.size()))
            {
                m_input.variant = input.variant;
            }
        }
        else
        {
            m_camera = camera;
            m_held = 0;
            m_input.up = input.up;
            m_input.animation = input.animation;
            m_input.time = input.time;
            m_playing = m_play_on_open;
            m_input.variant = input.variant;
            m_headlight_toggled = false;
        }
        if (!m_headlight_toggled)
        {
            // The file's own lights decide the automatic one.
            m_input.headlight = input.headlight;
            m_headlight_automatic = input.headlight && !m_headlight_option;
        }
        pause_at_rest();
        commit_camera();
    }

    void State::cycle_variant(int step)
    {
        // The file's default sits after the last variant in the ring.
        const auto count = static_cast<int64_t>(m_variant_names.size());
        const int64_t current = m_input.variant == scene::NONE ? count : m_input.variant;
        const int64_t next = (current + step + count + 1) % (count + 1);
        m_input.variant = next == count ? scene::NONE : static_cast<uint32_t>(next);
    }

    Changes State::apply(Action action, Clock::time_point now, const Pointer &pointer)
    {
        Changes changes;
        if (action == Action::Quit)
        {
            changes.quit = true;
            return changes;
        }
        if (action == Action::Help)
        {
            m_help = !m_help;
            m_clock_from.reset();
            changes.help = true;
            return changes;
        }
        if (m_help)
        {
            return changes;
        }
        switch (action)
        {
        case Action::ToggleHud:
            m_hud = !m_hud;
            changes.render = true;
            changes.viewport = true;
            return changes;
        case Action::ToggleFps:
            m_fps = !m_fps;
            changes.hud = true;
            return changes;
        case Action::ToggleSpin:
        {
            // The loop renders while continuous() holds, so turning it on needs no render here.
            const bool running = clock_running();
            m_spin = !m_spin;
            restart_clock(running);
            return changes;
        }
        case Action::ToggleShadows:
            m_input.look.shadows = !m_input.look.shadows;
            changes.render = true;
            return changes;
        case Action::ToggleGround:
            m_input.look.ground = !m_input.look.ground;
            changes.render = true;
            return changes;
        case Action::ToggleAo:
            m_input.look.ao = !m_input.look.ao;
            changes.render = true;
            return changes;
        case Action::ToggleHeadlight:
            m_input.headlight = !m_input.headlight;
            m_headlight_automatic = false;
            m_headlight_toggled = true;
            changes.render = true;
            return changes;
        case Action::NextStyle:
        case Action::PreviousStyle:
            m_input.look.style = cycled(STYLES, m_input.look.style, action == Action::NextStyle ? 1 : -1);
            changes.render = true;
            return changes;
        case Action::NextInspection:
        case Action::PreviousInspection:
            m_input.look.inspect = cycled(INSPECTIONS, m_input.look.inspect, action == Action::NextInspection ? 1 : -1);
            changes.render = true;
            return changes;
        case Action::ToggleEdges:
            m_input.look.edges = !m_input.look.edges;
            changes.render = true;
            return changes;
        case Action::ToggleFlatShading:
            m_input.look.flat_shading = !m_input.look.flat_shading;
            changes.render = true;
            return changes;
        case Action::CycleBackFaces:
            m_input.look.back_faces = cycled(BACK_FACES, m_input.look.back_faces, 1);
            changes.render = true;
            return changes;
        case Action::ToggleTextures:
            m_input.look.textures = !m_input.look.textures;
            changes.render = true;
            return changes;
        case Action::NextBackground:
        case Action::PreviousBackground:
        {
            cycle_background(action == Action::NextBackground ? 1 : -1);
            // A transparent background hides the mode, so the bar names it.
            std::string text = "Background: " + std::string(background_name(m_input.look.background));
            if (m_input.look.transparent_background)
            {
                text += " (output transparent)";
            }
            show_message({ std::move(text), MessageKind::Info }, now);
            changes.render = true;
            return changes;
        }
        case Action::ToggleFirstPerson:
            leave_scene_camera();
            m_camera.first_person = !m_camera.first_person;
            m_held = 0;
            changes.render = commit_camera();
            changes.hud = true;
            return changes;
        case Action::NextCamera:
        case Action::PreviousCamera:
            if (m_scene_cameras.empty())
            {
                show_message({ "This file has no cameras", MessageKind::Info }, now);
                changes.hud = true;
                return changes;
            }
            cycle_camera(action == Action::NextCamera ? 1 : -1);
            changes.render = commit_camera();
            return changes;
        case Action::NextVariant:
        case Action::PreviousVariant:
            if (m_variant_names.empty())
            {
                show_message({ "This file has no material variants", MessageKind::Info }, now);
                changes.hud = true;
                return changes;
            }
            cycle_variant(action == Action::NextVariant ? 1 : -1);
            changes.render = true;
            return changes;
        case Action::CycleUp:
            m_input.up = m_input.up == scene::Axis::PosY ? scene::Axis::PosZ : scene::Axis::PosY;
            show_message({ "Up axis: " + std::string(axis_name(m_input.up)), MessageKind::Info }, now);
            changes.render = true;
            changes.reframe = true;
            return changes;
        case Action::SetPivot:
            if (m_camera.first_person)
            {
                return changes;
            }
            if (!pointer.surface)
            {
                show_message({ "No surface under the cursor", MessageKind::Info }, now);
                changes.hud = true;
                return changes;
            }
            {
                leave_scene_camera();
                const Pose p = pose(m_camera.orbit);
                m_camera.orbit = exact_camera(p.position, *pointer.surface, rotate(p.orientation, { 0.0, 1.0, 0.0 }));
            }
            changes.render = commit_camera();
            return changes;
        case Action::NextFile:
        case Action::PreviousFile:
            changes.file_step = action == Action::NextFile ? 1 : -1;
            return changes;
        case Action::Reload:
            changes.reload = true;
            return changes;
        case Action::Screenshot:
            changes.screenshot = true;
            return changes;
        default:
            break;
        }
        if (move_bit(action) != 0)
        {
            // A press or repeat without release events; held keys come through hold().
            if (m_camera.first_person)
            {
                leave_scene_camera();
                walk(move_bit(action), WALK_STEP_SECONDS);
                changes.render = commit_camera();
            }
            return changes;
        }
        if (is_camera_action(action))
        {
            if (action == Action::Reset)
            {
                select_scene_camera(m_launch.scene_camera);
                m_camera = m_launch;
                m_held = 0;
            }
            else
            {
                leave_scene_camera();
                const double speed = m_walk_speed;
                if (!m_camera.first_person || !move_first_person(action, pointer))
                {
                    move_camera(action, pointer);
                }
                changes.hud = speed != m_walk_speed;
            }
            changes.render = commit_camera();
            return changes;
        }
        if (info(action).section == Section::Animation)
        {
            const bool running = clock_running();
            if (!animate(action))
            {
                show_message({ "This file has no animations", MessageKind::Info }, now);
                changes.hud = true;
                return changes;
            }
            restart_clock(running);
            changes.render = true;
            return changes;
        }
        return changes;
    }

    void State::hold(Action action, bool down)
    {
        const uint32_t bit = move_bit(action);
        const bool running = clock_running();
        m_held = down ? (m_held | bit) : (m_held & ~bit);
        restart_clock(running);
    }

    void State::restart_clock(bool was_running)
    {
        if (was_running != clock_running())
        {
            m_clock_from.reset();
        }
    }

    void State::relaunch(const LaunchCamera &camera)
    {
        // Taken about the old up axis.
        m_scene_pose.reset();
        m_launch = camera;
        const bool in_first_person = m_camera.first_person;
        const uint32_t scene_camera = m_camera.scene_camera;
        m_camera = camera;
        m_camera.first_person = in_first_person;
        m_camera.scene_camera = scene_camera;
        commit_camera();
    }

    void State::cycle_camera(int step)
    {
        // The free camera sits after the last scene camera in the ring.
        const auto count = static_cast<int64_t>(m_scene_cameras.size());
        const uint32_t shown = m_camera.scene_camera != scene::NONE ? m_camera.scene_camera : m_cycle_from;
        const int64_t current = shown == scene::NONE ? count : shown;
        int64_t next = (current + step + count + 1) % (count + 1);
        if (next == count && m_camera.scene_camera == scene::NONE && count != 0)
        {
            // The free camera a spin or walk took over is on screen already.
            next = step > 0 ? 0 : count - 1;
        }
        select_scene_camera(next == count ? scene::NONE : static_cast<uint32_t>(next));
    }

    void State::select_scene_camera(uint32_t index)
    {
        m_cycle_from = scene::NONE;
        if (index != m_camera.scene_camera)
        {
            // The pose belongs to the camera shown before; the next frame brings the new one's.
            m_scene_pose.reset();
        }
        m_camera.scene_camera = index;
    }

    bool State::move_first_person(Action action, const Pointer &pointer)
    {
        Orbit &o = m_camera.orbit;
        switch (action)
        {
        case Action::OrbitLeft:
            look_around(o, ARROW_TURN, 0.0);
            return true;
        case Action::OrbitRight:
            look_around(o, -ARROW_TURN, 0.0);
            return true;
        case Action::OrbitUp:
            look_around(o, 0.0, ARROW_TURN);
            return true;
        case Action::OrbitDown:
            look_around(o, 0.0, -ARROW_TURN);
            return true;
        case Action::DragOrbit:
        case Action::DragPan:
            look_around(o, -pointer.dx * DRAG_TURN, -pointer.dy * DRAG_TURN);
            return true;
        case Action::WheelTurn:
            look_around(o, -pointer.steps * WHEEL_TURN, 0.0);
            return true;
        case Action::ZoomIn:
        case Action::ZoomOut:
        case Action::WheelZoom:
        {
            double factor = action == Action::ZoomIn ? KEY_ZOOM : 1.0 / KEY_ZOOM;
            if (action == Action::WheelZoom)
            {
                factor = std::pow(WHEEL_ZOOM, pointer.steps);
            }
            m_walk_speed = std::clamp(m_walk_speed * factor, SLOWEST_WALK, FASTEST_WALK);
            return true;
        }
        default:
            return false;
        }
    }

    void State::walk(uint32_t held, double seconds)
    {
        const auto has = [held](Action action) { return (held & move_bit(action)) != 0 ? 1.0 : 0.0; };
        const dvec3 direction{ has(Action::MoveRight) - has(Action::MoveLeft),
                               has(Action::MoveUp) - has(Action::MoveDown),
                               has(Action::MoveForward) - has(Action::MoveBack) };
        const double distance = WALK_RATE * m_camera.scene_radius * m_walk_speed * seconds;
        FirstPerson f = to_first_person(m_camera.orbit);
        move(f, direction * distance);
        m_camera.orbit = to_orbit(f, m_camera.orbit.distance);
    }

    bool State::animate(Action action)
    {
        const auto count = static_cast<uint32_t>(m_animation_names.size());
        if (count == 0)
        {
            return false;
        }
        uint32_t &selected = m_input.animation;
        switch (action)
        {
        case Action::TogglePlay:
            if (selected == scene::NONE)
            {
                selected = 0;
                m_input.time = 0.0;
                m_playing = true;
            }
            else
            {
                m_playing = !m_playing;
            }
            break;
        case Action::StepBack:
        case Action::StepForward:
            if (selected == scene::NONE)
            {
                selected = 0;
                m_input.time = 0.0;
            }
            m_playing = false;
            m_input.time =
                wrapped(m_input.time + (action == Action::StepForward ? STEP_SECONDS : -STEP_SECONDS), span());
            break;
        case Action::PreviousAnimation:
        case Action::NextAnimation:
            cycle_animation(action == Action::NextAnimation ? 1 : -1);
            break;
        case Action::Slower:
        case Action::Faster:
        {
            // --animation-speed 0 holds the pose: slower keeps it, faster starts at the slowest speed.
            if (m_speed == 0.0)
            {
                m_speed = action == Action::Faster ? SLOWEST : 0.0;
                break;
            }
            const double magnitude =
                std::clamp(std::abs(m_speed) * (action == Action::Faster ? 2.0 : 0.5), SLOWEST, FASTEST);
            m_speed = std::copysign(magnitude, m_speed);
            break;
        }
        default:
            break;
        }
        return true;
    }

    void State::cycle_animation(int step)
    {
        // --animation all can choose all at once where the keys skip it; it then stands at none's stop.
        const auto count = static_cast<int64_t>(m_animation_names.size());
        const int64_t all = m_all_offered ? count : -1;
        const int64_t stops = count + (m_all_offered ? 2 : 1);
        int64_t current = count + (m_all_offered ? 1 : 0); // none
        if (m_input.animation == frame::ALL_ANIMATIONS)
        {
            current = count;
        }
        else if (m_input.animation < m_animation_names.size())
        {
            current = m_input.animation;
        }
        const int64_t next = (current + step + stops) % stops;
        if (next < count)
        {
            m_input.animation = static_cast<uint32_t>(next);
        }
        else
        {
            m_input.animation = next == all ? frame::ALL_ANIMATIONS : scene::NONE;
        }
        m_input.time = 0.0;
        pause_at_rest();
    }

    void State::pause_at_rest() noexcept
    {
        if (m_input.animation == scene::NONE)
        {
            m_playing = false;
        }
    }

    double State::span() const noexcept
    {
        const uint32_t selected = m_input.animation;
        if (selected == frame::ALL_ANIMATIONS)
        {
            return m_animation_names.empty() ? 0.0 : m_all_span;
        }
        return selected < m_animation_spans.size() ? m_animation_spans[selected] : 0.0;
    }

    Changes State::close_help()
    {
        Changes changes;
        if (m_help)
        {
            m_help = false;
            m_clock_from.reset();
            changes.help = true;
        }
        return changes;
    }

    void State::start_frame(Clock::time_point now)
    {
        if (!clock_running())
        {
            m_clock_from.reset();
            return;
        }
        if (m_clock_from && now > *m_clock_from)
        {
            const double seconds = std::chrono::duration<double>(now - *m_clock_from).count();
            if (m_spin && m_spin_rate != 0.0 && take_over_scene_camera())
            {
                Orbit &o = m_camera.orbit;
                spin(o, m_spin_rate * seconds);
                // Hours of spin would otherwise grow the yaw until the step loses precision.
                o.yaw = std::remainder(o.yaw, 2.0 * PI);
                commit_camera();
            }
            if (walking() && take_over_scene_camera())
            {
                walk(m_held, seconds);
                commit_camera();
            }
            if (playing())
            {
                // Wrapped for the same reason; the frame module loops the time the same way.
                m_input.time = wrapped(m_input.time + (m_speed * seconds), span());
            }
        }
        m_clock_from = now;
    }

    bool State::take_over_scene_camera()
    {
        const uint32_t index = m_camera.scene_camera;
        if (index != scene::NONE)
        {
            if (!m_scene_pose)
            {
                return false;
            }
            leave_scene_camera();
            m_cycle_from = index;
        }
        return true;
    }

    void State::leave_scene_camera()
    {
        m_cycle_from = scene::NONE;
        const uint32_t index = m_camera.scene_camera;
        if (index == scene::NONE)
        {
            return;
        }
        m_camera.scene_camera = scene::NONE;
        if (!m_scene_pose || index >= m_scene_cameras.size())
        {
            return;
        }
        const scene::Camera &camera = m_scene_cameras[index];
        const dvec3 back = normalize(m_scene_pose->back);
        const dvec3 &eye = m_scene_pose->eye;
        // The pivot goes where the view axis passes the scene's center, so orbiting keeps the
        // scene in view.
        double depth = dot(m_camera.scene_center - eye, -back);
        if (!(depth > 0.0))
        {
            depth = m_camera.scene_radius;
        }
        m_camera.orbit = exact_camera(eye, eye - (back * depth), m_scene_pose->up);
        m_camera.projection = camera.projection;
        if (camera.projection == scene::Projection::Orthographic)
        {
            m_camera.ymag = camera.ymag;
        }
        else
        {
            m_camera.yfov = camera.yfov;
        }
    }

    void State::move_camera(Action action, const Pointer &pointer)
    {
        Orbit &o = m_camera.orbit;
        const bool orthographic = m_camera.projection == scene::Projection::Orthographic;
        const double height = view_height_world(o, orthographic, m_camera.yfov, m_camera.ymag);
        const auto zoom_at_pivot = [&](double factor)
        {
            if (orthographic)
            {
                m_camera.ymag /= factor;
            }
            else
            {
                o.distance /= factor;
            }
        };
        switch (action)
        {
        case Action::OrbitLeft:
            turn(o, -ARROW_TURN, 0.0);
            break;
        case Action::OrbitRight:
            turn(o, ARROW_TURN, 0.0);
            break;
        case Action::OrbitUp:
            turn(o, 0.0, -ARROW_TURN);
            break;
        case Action::OrbitDown:
            turn(o, 0.0, ARROW_TURN);
            break;
        case Action::PanLeft:
            pan(o, -ARROW_PAN, 0.0, height);
            break;
        case Action::PanRight:
            pan(o, ARROW_PAN, 0.0, height);
            break;
        case Action::PanUp:
            pan(o, 0.0, -ARROW_PAN, height);
            break;
        case Action::PanDown:
            pan(o, 0.0, ARROW_PAN, height);
            break;
        case Action::ZoomIn:
            zoom_at_pivot(KEY_ZOOM);
            break;
        case Action::ZoomOut:
            zoom_at_pivot(1.0 / KEY_ZOOM);
            break;
        case Action::DragOrbit:
            turn(o, pointer.dx * DRAG_TURN, pointer.dy * DRAG_TURN);
            break;
        case Action::DragPan:
            pan(o, pointer.dx, pointer.dy, height);
            break;
        case Action::WheelZoom:
        {
            // Over the HUD row or past the image's edge, the nearest point of the image.
            const double half_width = aspect() / 2.0;
            const double x = std::clamp(pointer.x, -half_width, half_width);
            const double y = std::clamp(pointer.y, -0.5, 0.5);
            const dvec3 point = pivot_plane_point(o, x, y, height);
            const double factor = std::pow(WHEEL_ZOOM, pointer.steps);
            if (orthographic)
            {
                o.pivot = point + ((o.pivot - point) / factor);
                m_camera.ymag /= factor;
            }
            else
            {
                zoom_toward(o, point, factor);
            }
            break;
        }
        case Action::WheelTurn:
            turn(o, pointer.steps * WHEEL_TURN, 0.0);
            break;
        case Action::Frame:
            o.pivot = m_camera.scene_center;
            if (orthographic)
            {
                m_camera.ymag = frame_ymag(m_camera.scene_radius, aspect());
            }
            else
            {
                o.distance = frame_distance(m_camera.scene_radius, m_camera.yfov, aspect());
            }
            break;
        case Action::ViewFront:
            set_view(o, StandardView::Front);
            break;
        case Action::ViewRight:
            set_view(o, StandardView::Right);
            break;
        case Action::ViewTop:
            set_view(o, StandardView::Top);
            break;
        case Action::ViewOpposite:
            opposite_view(o);
            break;
        case Action::ToggleProjection:
        {
            // The pivot keeps its apparent size.
            const double half_height = std::tan(m_camera.yfov / 2.0);
            if (orthographic)
            {
                o.distance = m_camera.ymag / half_height;
                m_camera.projection = scene::Projection::Perspective;
            }
            else
            {
                m_camera.ymag = o.distance * half_height;
                m_camera.projection = scene::Projection::Orthographic;
            }
            break;
        }
        default:
            break;
        }
        o.yaw = std::remainder(o.yaw, 2.0 * PI);
    }

    bool State::commit_camera()
    {
        frame::FreeCamera camera = free_camera(m_camera);
        if (m_camera.projection == scene::Projection::Orthographic && !m_camera.first_person)
        {
            // Zooming changes ymag alone, so the eye backs off on its own to keep the scene in
            // front of the near plane.
            Orbit eye = m_camera.orbit;
            eye.distance = orthographic_eye_distance(eye, m_camera.scene_center, m_camera.scene_radius);
            camera.position = pose(eye).position;
            camera.znear = orbit_near(eye.distance, m_camera.scene_radius);
        }
        const bool changed = m_input.scene_camera != m_camera.scene_camera || !same_camera(m_input.camera, camera);
        m_input.scene_camera = m_camera.scene_camera;
        m_input.camera = camera;
        return changed;
    }

    void State::cycle_background(int step)
    {
        const frame::Background next = cycled(BACKGROUNDS, m_input.look.background, step);
        m_input.look.background = next;
        m_input.look.background_colors = background_colors(m_background_color, next, m_backgrounds);
    }

    double State::aspect() const noexcept
    {
        if (m_input.output_width == 0 || m_input.output_height == 0)
        {
            return 1.0;
        }
        return static_cast<double>(m_input.output_width) / static_cast<double>(m_input.output_height);
    }

    void State::queue_message(HudMessage message, Clock::time_point now)
    {
        if (m_messages.empty())
        {
            m_message_end = now + MESSAGE_TIME;
        }
        m_messages.push_back(std::move(message));
    }

    void State::show_message(HudMessage message, Clock::time_point now)
    {
        m_messages.clear();
        queue_message(std::move(message), now);
    }

    bool State::expire_messages(Clock::time_point now)
    {
        if (m_messages.empty() || now < m_message_end)
        {
            return false;
        }
        m_messages.pop_front();
        // The next one gets its full time from when it shows.
        m_message_end = now + MESSAGE_TIME;
        return true;
    }

    std::optional<State::Clock::time_point> State::message_deadline() const
    {
        if (m_messages.empty())
        {
            return std::nullopt;
        }
        return m_message_end;
    }

    void State::set_output_size(uint32_t width, uint32_t height) noexcept
    {
        m_input.output_width = width;
        m_input.output_height = height;
    }

    HudState State::hud(std::optional<double> fps) const
    {
        HudState state;
        if (!m_messages.empty())
        {
            state.message = m_messages.front();
        }
        state.look = m_input.look;
        state.headlight = m_input.headlight;
        state.headlight_automatic = m_headlight_automatic;
        if (m_input.scene_camera < m_scene_cameras.size())
        {
            const std::string &name = m_scene_cameras[m_input.scene_camera].name;
            // Unnamed cameras are told apart by index, as unnamed animations are.
            state.scene_camera = name.empty() ? '#' + std::to_string(m_input.scene_camera) : name;
        }
        const bool all = m_input.animation == frame::ALL_ANIMATIONS && !m_animation_names.empty();
        if (all || m_input.animation < m_animation_names.size())
        {
            HudAnimation animation;
            animation.name = all ? "all" : m_animation_names[m_input.animation];
            animation.index = all ? 0 : m_input.animation;
            // At speed 0 the bar still says the animation plays, as Space left it.
            animation.playing = m_playing && span() > 0.0;
            animation.duration = span();
            animation.time = wrapped(m_input.time, animation.duration);
            animation.speed = m_speed;
            state.animation = std::move(animation);
        }
        else if (!m_animation_names.empty())
        {
            state.unshown_animations = m_animation_names.size();
        }
        if (m_camera.first_person)
        {
            state.first_person_speed = m_walk_speed;
        }
        state.loading = m_loading;
        if (!m_variant_names.empty())
        {
            state.variant = m_input.variant < m_variant_names.size() ? m_variant_names[m_input.variant] : "default";
        }
        state.orthographic =
            m_input.scene_camera == scene::NONE && m_input.camera.projection == scene::Projection::Orthographic;
        if (m_fps)
        {
            state.fps = fps;
        }
        if (m_input_enabled)
        {
            state.help_key = m_help_key;
            state.play_key = m_play_key;
        }
        else
        {
            state.help_key.clear();
            state.play_key.clear();
        }
        return state;
    }
} // namespace viewer
